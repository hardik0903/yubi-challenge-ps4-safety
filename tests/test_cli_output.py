"""The printed report must agree with the machine-readable artefact.

Two failure modes this file exists to prevent, both of which happened during
development and both of which are invisible to unit tests:

1. the detail block printed the *ungated* arm while the table above it showed
   the gated one, so a reader comparing them saw a contradiction;
2. a per-rule "recall" that counted escalated breaches as missed, so escalation
   (the system working as designed) read as silent failure.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def run_output(tmp_path_factory) -> tuple[str, dict, Path]:
    out_dir = tmp_path_factory.mktemp("cli-out")
    proc = subprocess.run(
        [
            sys.executable, "-m", "yubi_safety.cli", "all",
            "--n", "40", "--train-n", "150", "--out", str(out_dir),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        env={"PYTHONPATH": "src", "PATH": "/usr/bin:/bin", "OMP_NUM_THREADS": "1"},
        timeout=600,
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    return proc.stdout, json.loads((out_dir / "eval.json").read_text()), out_dir


def test_detail_block_reports_the_headline_arm(run_output):
    stdout, payload, _ = run_output
    headline = payload["headline"]
    assert headline["arm"] == "tier0_tier1_safe", (
        "the detail block must show the gated arm; the ungated one is in the table"
    )
    assert f"{headline['track']} / {headline['arm']}" in stdout

    arm = payload["tracks"][headline["track"]][headline["arm"]]["call_level"]
    expected_rate = f"{arm['false_clean_rate']:.4%}"
    detail = stdout.split("detail:", 1)[1]
    assert f"rate={expected_rate}" in detail, (
        f"detail block does not match the headline arm ({expected_rate})"
    )


def test_escalation_is_never_counted_as_a_miss(run_output):
    _, payload, _ = run_output
    for arm_name, report in payload["tracks"]["out_of_wording"].items():
        if arm_name == "tier0_only":
            continue  # no abstention band, so every breach is decided
        for rule_id, row in report["rules"].items():
            assert row["fn"] == row["fn_missed"] + row["breaches_deferred"], rule_id
            assert row["fn_missed"] <= row["fn"]
            if row["decided_support"] == 0:
                assert row["recall_decided"] is None
            else:
                assert row["recall_decided"] == pytest.approx(
                    row["tp"] / row["decided_support"], abs=1e-6
                )


def test_table_covers_every_track_arm_combination(run_output):
    stdout, payload, _ = run_output
    expected = {
        (track, arm) for track, arms in payload["tracks"].items() for arm in arms
    }
    printed = {
        (fields[0], fields[1])
        for line in stdout.splitlines()
        if line.startswith(("  in_wording", "  out_of_wording"))
        for fields in [line.split()]
    }
    assert printed == expected, f"table rows {sorted(printed)} != arms {sorted(expected)}"


def test_all_three_artefacts_are_written(run_output):
    _, _, out_dir = run_output
    for name in ("eval.json", "reports.jsonl", "metrics.json"):
        assert (out_dir / name).is_file(), f"missing {name}"


def test_reports_are_deterministic_across_processes(run_output):
    """Same seed, same corpus, different process: identical report bytes."""
    _, _, out_dir = run_output
    first = (out_dir / "reports.jsonl").read_text()

    second_dir = out_dir.parent / "rerun"
    proc = subprocess.run(
        [
            sys.executable, "-m", "yubi_safety.cli", "all",
            "--n", "40", "--train-n", "150", "--out", str(second_dir),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        env={"PYTHONPATH": "src", "PATH": "/usr/bin:/bin", "OMP_NUM_THREADS": "1"},
        timeout=600,
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert (second_dir / "reports.jsonl").read_text() == first
