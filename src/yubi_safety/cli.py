"""Command line entry point.

Every subcommand is deterministic given its flags, writes JSON (never a
pretty-printed log) and returns a non-zero exit code on failure, so it can be
driven from CI or a container healthcheck without parsing text.

``yubi-safety all`` is the judge-facing path: it trains the tier-1 artefact,
generates a held-out corpus, evaluates the pipeline, runs a real streamed audit
with workers, and prints one summary. No network, no downloads.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Iterable, Sequence

from yubi_safety.detect.engine import DEFAULT_POLICY, DecisionPolicy, Detector
from yubi_safety.detect.tier1 import Tier1Model, describe, train_tier1
from yubi_safety.eval.harness import (
    calibrate_familiarity,
    environment,
    evaluate_corpus,
    evaluate_tier1,
)
from yubi_safety.eval.synth import Sample, generate_corpus, scenario_names
from yubi_safety.jsonio import dumps, dumps_pretty
from yubi_safety.model import Call
from yubi_safety.pipeline.audit import Auditor
from yubi_safety.pipeline.stream import Ledger, percentiles, run_stream
from yubi_safety.policy.schema import Policy

DEFAULT_POLICY_PATH = "policies/voice_collections_v1.yaml"
DEFAULT_MODEL_DIR = "models"
TIER1_EVENTS_SKIP = ("ANY_PAN", "ANY_SSN")  # structural: no model can beat Luhn


def _load_policy(path: str) -> Policy:
    return Policy.load(path)


def _train(policy: Policy, *, n: int, seed: int, out_dir: Path) -> tuple[Tier1Model, dict]:
    samples = generate_corpus(n, policy=policy, split="train", seed=seed)
    texts: list[str] = []
    labels: dict[str, list[bool]] = {
        e.id: [] for e in policy.events if e.id not in TIER1_EVENTS_SKIP
    }
    for sample in samples:
        per_turn = sample.turn_labels(labels)
        for turn, gold in zip(sample.call.turns, per_turn):
            texts.append(turn.text)
            for event_id in labels:
                labels[event_id].append(event_id in gold)
    model, report = train_tier1(texts, labels, seed=seed)
    model.save(out_dir)
    return model, report


def _make_auditor(
    policy: Policy,
    model: Tier1Model | None,
    decisions: DecisionPolicy = DEFAULT_POLICY,
) -> Auditor:
    return Auditor(policy=policy, detector=Detector(policy, tier1=model, decisions=decisions))


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(dumps_pretty(payload) + "\n", encoding="utf-8")


def cmd_train(args: argparse.Namespace) -> int:
    policy = _load_policy(args.policy)
    model, report = _train(policy, n=args.n, seed=args.seed, out_dir=Path(args.model_dir))
    # Bake the default OOD gate so the model artefact is deployment-ready.
    # The exact threshold is recalibrated during `cmd_all`; this default ensures
    # `cmd_audit` and `docker run` use the safe arm from the first start.
    model.meta['ood_gate'] = 0.80
    model.save(Path(args.model_dir))
    _write_json(Path(args.model_dir) / "train_report.json", report)
    print(describe(model))
    return 0


TRACKS: dict[str, tuple[int, ...] | None] = {
    # in-wording: same paraphrase families as training -> memorisation upper bound
    "in_wording": (0, 1),
    # out-of-wording: families never seen in training -> the stress number
    "out_of_wording": None,
}


def _run_arms(
    policy: Policy, model: Tier1Model, n: int, seed: int, safe_threshold: float
) -> dict[str, dict[str, dict[str, Any]]]:
    """Evaluate {track: {arm: report}}."""
    safe = DecisionPolicy(min_familiarity=safe_threshold)
    configurations: tuple[tuple[str, Tier1Model | None, DecisionPolicy], ...] = (
        ("tier0_only", None, DEFAULT_POLICY),
        ("tier0_tier1", model, DEFAULT_POLICY),
        ("tier0_tier1_safe", model, safe),
    )
    results: dict[str, dict[str, dict[str, Any]]] = {}
    for track, families in TRACKS.items():
        corpus = generate_corpus(
            n, policy=policy, split="test", seed=seed + 1, families=families
        )
        arms = {}
        for arm, mdl, decisions in configurations:
            arms[arm] = evaluate_corpus(
                corpus, _make_auditor(policy, mdl, decisions), policy, seed=seed,
                extra={"arm": arm, "track": track,
                       "min_familiarity": decisions.min_familiarity},
            )
        results[track] = arms
    return results


def _summary(eval_report: dict[str, Any]) -> str:
    call = eval_report["call_level"]
    rules = eval_report["rules"]
    matrix = eval_report["verdict_matrix"]
    gold_v = sum(matrix["violation"].values())
    gold_c = sum(matrix["clean"].values())
    lines = [
        "",
        "  predicted on gold=violation calls: "
        + "  ".join(f"{k}={v}" for k, v in matrix["violation"].items())
        + "   | gold=clean calls: "
        + "  ".join(f"{k}={v}" for k, v in matrix["clean"].items()),
        f"  false-clean    {call['false_clean']} / {gold_v} breaches reported clean"
        f"   rate={call['false_clean_rate']:.4%} ci95={_ci(call['false_clean_ci95'])}",
        f"  false-alarm    {call['false_alarm']} / {gold_c} clean calls flagged"
        f"   rate={call['false_alarm_rate']:.4%}",
        f"  deferral       {call['deferral_rate']:.2%} of calls",
        f"  review load    {eval_report['review']['items_per_call']:.2f} items/call, "
        f"precision={eval_report['review']['precision']:.3f}",
        "",
        "  rule                                     sev       TP  FP  miss  escal  P(decided)"
        "  |  defer",
    ]
    for rule_id, row in rules.items():
        decided = row["recall_decided"]
        lines.append(
            f"  {rule_id:<40} {row['severity']:<9} {row['tp']:>3} {row['fp']:>3} "
            f"{row['fn_missed']:>5} {row['breaches_deferred']:>6}  "
            f"{('n/a' if decided is None else f'{decided:.3f}'):>10}  | {row['deferred']:>5}"
        )
    lines.append(
        "  legend: 'miss' = breach neither asserted nor escalated (a real miss); "
        "'escal' = breach routed to review;\n"
        "          P(decided) = recall over auto-decided breaches only; "
        "'defer' = calls where the rule stayed undetermined"
    )
    return "\n".join(lines)


def _ci(ci: Sequence[float]) -> str:
    return f"[{ci[0]:.3f},{ci[1]:.3f}]"


def cmd_evaluate(args: argparse.Namespace) -> int:
    policy = _load_policy(args.policy)
    model_dir = Path(args.model_dir)
    if args.retrain or not (model_dir / "tier1.joblib").exists():
        model, _ = _train(policy, n=args.train_n, seed=args.seed, out_dir=model_dir)
    else:
        model = Tier1Model.load(model_dir)

    started = time.perf_counter()
    calibration = calibrate_familiarity(policy, model, seed=args.seed)
    tracks = _run_arms(policy, model, args.n, args.seed, calibration["chosen_threshold"])
    elapsed = time.perf_counter() - started
    holdout = generate_corpus(args.n, policy=policy, split="test", seed=args.seed + 1)
    tier1_eval = evaluate_tier1(model, holdout)

    payload = {
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "policy": policy.policy_id,
        "policy_version": policy.version,
        "scenarios": list(scenario_names()),
        "tracks": tracks,
        "tier1": tier1_eval,
        "ood_gate": calibration,
        "headline": {"track": HEADLINE_TRACK, "arm": HEADLINE_ARM},
        "wall_s": round(elapsed, 3),
        "environment": environment(),
    }
    out = Path(args.out)
    _write_json(out / "eval.json", payload)
    print(_headline(tracks))
    print(_detail_block(tracks, calibration))
    print(f"\n  wrote {out / 'eval.json'}  ({elapsed:.1f}s for {4 * args.n} audited calls)")
    return 0


#: the arm the headline block reports. It is the *gated* configuration, because
#: that is the one the write-up quotes; the ungated arms stay in the table above
#: it for contrast. Kept as a constant so the JSON, the printed block and the
#: tests cannot drift apart again.
HEADLINE_TRACK = "out_of_wording"
HEADLINE_ARM = "tier0_tier1_safe"


def _headline(tracks: dict[str, dict[str, dict[str, Any]]]) -> str:
    lines = ["", "  track            arm           false-clean  false-alarm  deferral  breach-recall"]
    for track, arms in tracks.items():
        for arm, rep in arms.items():
            call = rep["call_level"]
            lines.append(
                f"  {track:<16} {arm:<13} {call['false_clean_rate']:>10.2%}  "
                f"{call['false_alarm_rate']:>11.2%}  {call['deferral_rate']:>8.2%}"
                f"  {call['breach_recall']:>12.2%}"
            )
    return "\n".join(lines)


def _detail_block(
    tracks: dict[str, dict[str, dict[str, Any]]], calibration: dict[str, Any]
) -> str:
    """Per-rule detail for the headline arm, labelled with the arm it came from.

    The label is not cosmetic: reading the *ungated* arm's rules while comparing
    them against the gated headline is exactly the misreading this block used to
    invite.
    """
    report = tracks[HEADLINE_TRACK][HEADLINE_ARM]
    threshold = calibration["chosen_threshold"]
    header = (
        f"\n  detail: {HEADLINE_TRACK} / {HEADLINE_ARM}"
        f"   (OOD gate at familiarity >= {threshold:.2f};"
        f" the ungated {HEADLINE_TRACK}/tier0_tier1 arm is above for contrast)"
    )
    return header + "\n" + _summary(report)


def cmd_audit(args: argparse.Namespace) -> int:
    policy = _load_policy(args.policy)
    model_dir = Path(args.model_dir)
    model = Tier1Model.load(model_dir) if (model_dir / "tier1.joblib").exists() else None
    if model is None:
        # Never degrade silently: a tier-0-only audit has a materially different
        # error profile (see the ablation in `out/eval.json`).
        print(
            f"warning: no tier-1 artefact in {model_dir}; running tier-0 only. "
            "Run `make train` first for the calibrated detector.",
            file=sys.stderr,
        )
    # Use the saved OOD gate so the audit path matches the safe deployment arm.
    ood_gate = model.meta.get('ood_gate') if model else None
    decisions = DecisionPolicy(min_familiarity=ood_gate) if ood_gate else DEFAULT_POLICY
    if ood_gate:
        print(f"OOD gate active at familiarity >= {ood_gate}", file=sys.stderr)
    auditor = _make_auditor(policy, model, decisions)
    raw = [json.loads(line) for line in Path(args.input).read_text(encoding="utf-8").splitlines() if line.strip()]
    result = run_stream(raw, auditor, workers=args.workers, ledger=Ledger())
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "reports.jsonl").open("w", encoding="utf-8") as fh:
        for report in result.reports:
            fh.write(dumps(report.to_dict()) + "\n")
    reviews = sorted(
        (dataclasses.asdict(r) for r in result.reviews),
        key=lambda r: (r["call_id"], r["turn"], r["event_id"]),
    )
    with (out / "reviews.jsonl").open("w", encoding="utf-8") as fh:
        for item in reviews:
            fh.write(dumps(item) + "\n")
    metrics = result.stats.to_dict() | {
        "verdicts": result.verdict_counts(),
        "errors": result.errors[:100],
    }
    _write_json(out / "metrics.json", metrics)
    print(dumps_pretty(metrics))
    return 0


def cmd_sample(args: argparse.Namespace) -> int:
    policy = _load_policy(args.policy)
    samples = generate_corpus(args.n, policy=policy, split=args.split, seed=args.seed)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for sample in samples:
            fh.write(dumps(sample.to_record()) + "\n")
    print(f"wrote {len(samples)} calls to {out}")
    return 0


def cmd_bench(args: argparse.Namespace) -> int:
    """Latency and throughput, repeated, reported as medians.

    A single run of a wall-clock benchmark on a laptop is not evidence: the same
    code measured 18% apart depending on machine load. Every figure here is the
    median of ``--repeat`` runs with the observed min/max, so a reviewer can see
    whether a difference between configurations survives the noise.
    """
    policy = _load_policy(args.policy)
    model = Tier1Model.load(args.model_dir) if Path(args.model_dir).exists() else None
    auditor = _make_auditor(policy, model)
    records = [
        s.to_record()
        for s in generate_corpus(args.n, policy=policy, split="test", seed=args.seed)
    ]

    latency_runs: list[dict[str, float]] = []
    throughput_runs: dict[str, list[dict[str, float]]] = {str(w): [] for w in args.workers}
    for _ in range(max(1, args.repeat)):
        samples = []
        for record in records[: args.latency_sample]:
            call = Call.from_raw(record)
            started = time.perf_counter()
            auditor.audit(call)
            samples.append((time.perf_counter() - started) * 1000.0)
        latency_runs.append(
            {
                **percentiles(samples),
                "mean": sum(samples) / len(samples),
                "max": max(samples),
            }
        )
        for workers in args.workers:
            started = time.perf_counter()
            result = run_stream(records, auditor, workers=workers, ledger=Ledger())
            wall = time.perf_counter() - started
            stats = result.stats.to_dict()["latency_ms"]
            throughput_runs[str(workers)].append(
                {
                    "calls_per_s": len(result.reports) / wall,
                    "p50_ms": stats["p50"],
                    "p99_ms": stats["p99"],
                }
            )

    def summarise(values: list[float]) -> dict[str, float]:
        ordered = sorted(values)
        mid = len(ordered) // 2
        median = (
            ordered[mid] if len(ordered) % 2 else (ordered[mid - 1] + ordered[mid]) / 2
        )
        return {
            "median": round(median, 4),
            "min": round(ordered[0], 4),
            "max": round(ordered[-1], 4),
            "spread_pct": round((ordered[-1] - ordered[0]) / median * 100.0, 2)
            if median
            else 0.0,
        }

    sequential = {
        key: summarise([run[key] for run in latency_runs])
        for key in ("p50", "p90", "p99", "max", "mean")
    }
    throughput = {}
    for workers, runs in throughput_runs.items():
        throughput[workers] = {
            "calls_per_s": summarise([r["calls_per_s"] for r in runs]),
            "p50_ms": summarise([r["p50_ms"] for r in runs]),
            "p99_ms": summarise([r["p99_ms"] for r in runs]),
        }

    payload = {
        "n_calls": len(records),
        "repeats": max(1, args.repeat),
        "latency_sample_per_run": args.latency_sample,
        "sequential_latency_ms": sequential,
        "throughput_by_workers": throughput,
        "tier1_enabled": model is not None,
        "environment": environment(),
        "cpu_count": os.cpu_count(),
    }
    out = Path(args.out)
    _write_json(out, payload)

    print(f"  {payload['n_calls']} calls x {payload['repeats']} repeats "
          f"({args.latency_sample} latency samples per run)")
    print("  sequential per-call latency (ms):  "
          + "  ".join(f"{k} {v['median']:.2f} [{v['min']:.2f}-{v['max']:.2f}]"
                      for k, v in sequential.items()))
    print("  workers  calls/s (median [min-max], spread)      p99 (ms)")
    for workers, row in throughput.items():
        cps, p99 = row["calls_per_s"], row["p99_ms"]
        print(f"  {workers:>7}  {cps['median']:8.1f} [{cps['min']:.0f}-{cps['max']:.0f}]"
              f" {cps['spread_pct']:5.1f}%      {p99['median']:6.2f}")
    return 0


def cmd_all(args: argparse.Namespace) -> int:
    policy = _load_policy(args.policy)
    started = time.perf_counter()
    print(f"policy  {policy.policy_id} v{policy.version}: "
          f"{len(policy.events)} events, {len(policy.rules)} rules")
    print(f"scenarios {len(scenario_names())}")

    print(f"\n[1/4] training tier-1 on {args.train_n} seeded calls ...", flush=True)
    model, _ = _train(policy, n=args.train_n, seed=args.seed, out_dir=Path(args.model_dir))
    train_ready = time.perf_counter()
    print(f"      done in {train_ready - started:.1f}s; "
          f"{sum(model.enabled(e) for e in model.events)}/{len(model.events)} events trainable")

    print(f"\n[2/4] generating held-out corpus ({args.n} calls, unseen wording) ...", flush=True)
    test = generate_corpus(args.n, policy=policy, split="test", seed=args.seed + 1)

    calibration = calibrate_familiarity(policy, model, seed=args.seed)
    print(f"[3/4] evaluating 3 arms x 2 tracks; OOD gate calibrated at "
          f"familiarity>={calibration['chosen_threshold']} on in-wording data ...", flush=True)
    # Persist the gate threshold so cmd_audit also uses the safe arm.
    model.meta['ood_gate'] = calibration['chosen_threshold']
    model.save(Path(args.model_dir))
    tracks = _run_arms(policy, model, args.n, args.seed, calibration["chosen_threshold"])
    tier1_eval = evaluate_tier1(model, test)
    out = Path(args.out)
    _write_json(out / "eval.json", {
        "policy": policy.policy_id,
        "policy_version": policy.version,
        "tracks": tracks,
        "tier1": tier1_eval,
        "ood_gate": calibration,
        "headline": {"track": HEADLINE_TRACK, "arm": HEADLINE_ARM},
        "environment": environment(),
    })
    print(_headline(tracks))
    print(_detail_block(tracks, calibration))

    print("\n[4/4] streamed audit of the same corpus (4 workers, bounded queue) ...", flush=True)
    result = run_stream([s.to_record() for s in test], _make_auditor(policy, model),
                        workers=4, ledger=Ledger())
    out.mkdir(parents=True, exist_ok=True)
    with (out / "reports.jsonl").open("w", encoding="utf-8") as fh:
        for report in result.reports:
            fh.write(dumps(report.to_dict()) + "\n")
    metrics = result.stats.to_dict() | {"verdicts": result.verdict_counts()}
    _write_json(out / "metrics.json", metrics)
    total = time.perf_counter() - started
    print(f"      {result.stats.calls_audited} calls in {result.stats.wall_s:.2f}s "
          f"({metrics['throughput_calls_per_s']:.0f} calls/s, p99 {metrics['latency_ms']['p99']} ms)")
    print(f"      verdicts {metrics['verdicts']}")
    print(f"\nDONE in {total:.1f}s -- artefacts in {out}/ (eval.json, reports.jsonl, metrics.json)")
    return 0


def cmd_selfcheck(args: argparse.Namespace) -> int:
    """Structural checks that must hold before any experiment is believable."""
    policy = _load_policy(args.policy)
    problems: list[str] = []
    if len({e.id for e in policy.events}) != len(policy.events):
        problems.append("duplicate event ids")
    if len({r.id for r in policy.rules}) != len(policy.rules):
        problems.append("duplicate rule ids")
    for rule in policy.rules:
        if not rule.events():
            problems.append(f"{rule.id}: reads no events")
    print(f"policy ok: {len(policy.events)} events, {len(policy.rules)} rules")
    if problems:
        print("problems:")
        for p in problems:
            print(f"  - {p}")
        return 1
    return 0


def _add_globals(parser: argparse.ArgumentParser, *, suppress_defaults: bool) -> None:
    """Register the options that make sense for every subcommand.

    ``argparse.SUPPRESS`` on the subparser copies matters: the same three
    options are accepted both before the subcommand (``cli --model-dir X
    train``) and after it (``cli train --model-dir X``). Without suppression, a
    subparser default silently overwrites a value given before the subcommand --
    which is exactly how the first container build failed.
    """

    def default(value: object) -> object:
        return argparse.SUPPRESS if suppress_defaults else value

    parser.add_argument("--policy", default=default(DEFAULT_POLICY_PATH))
    parser.add_argument("--model-dir", default=default(DEFAULT_MODEL_DIR))
    parser.add_argument("--seed", type=int, default=default(20261203))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="yubi-safety", description=__doc__)
    _add_globals(parser, suppress_defaults=False)
    common = argparse.ArgumentParser(add_help=False)
    _add_globals(common, suppress_defaults=True)
    sub = parser.add_subparsers(dest="command", required=True)

    p_all = sub.add_parser("all", parents=[common], help="full deterministic end-to-end run")
    p_all.add_argument("--n", type=int, default=400)
    p_all.add_argument("--train-n", type=int, default=1200)
    p_all.add_argument("--out", default="out")
    p_all.set_defaults(func=cmd_all)

    p_train = sub.add_parser("train", parents=[common], help="fit the tier-1 artefact")
    p_train.add_argument("--n", type=int, default=1200)
    p_train.set_defaults(func=cmd_train)

    p_eval = sub.add_parser("evaluate", parents=[common], help="evaluate against a held-out corpus")
    p_eval.add_argument("--n", type=int, default=500)
    p_eval.add_argument("--train-n", type=int, default=1200)
    p_eval.add_argument("--retrain", action="store_true")
    p_eval.add_argument("--out", default="out")
    p_eval.set_defaults(func=cmd_evaluate)

    p_audit = sub.add_parser("audit", parents=[common], help="audit a JSONL transcript file")
    p_audit.add_argument("--input", required=True)
    p_audit.add_argument("--out", default="out/audit")
    p_audit.add_argument("--workers", type=int, default=4)
    p_audit.set_defaults(func=cmd_audit)

    p_sample = sub.add_parser("sample", parents=[common], help="write a seeded corpus as JSONL")
    p_sample.add_argument("--n", type=int, default=100)
    p_sample.add_argument("--split", default="test", choices=["train", "test"])
    p_sample.add_argument("--out", default="data/generated/sample.jsonl")
    p_sample.set_defaults(func=cmd_sample)

    p_bench = sub.add_parser("bench", parents=[common], help="latency and throughput benchmark")
    p_bench.add_argument("--n", type=int, default=4000)
    p_bench.add_argument("--latency-sample", type=int, default=300)
    p_bench.add_argument("--workers", type=int, nargs="+", default=[1, 2, 4, 8])
    p_bench.add_argument(
        "--repeat", type=int, default=3, help="runs per configuration (medians reported)"
    )
    p_bench.add_argument("--out", default="bench/out/bench.json")
    p_bench.set_defaults(func=cmd_bench)

    p_check = sub.add_parser("selfcheck", parents=[common], help="validate the policy document")
    p_check.set_defaults(func=cmd_selfcheck)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
