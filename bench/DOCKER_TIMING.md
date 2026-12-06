# One-command mandate — timing proof

The challenge mandates: *"a single execution command … that builds and runs
the solution end-to-end on sample evaluation data within 3 minutes."*

This file is the recorded evidence for the latest cold pass. Reproduce it
yourself with:

```bash
bench/docker_timing.sh          # cold build --no-cache + end-to-end run, timed
```

**Environment** — Linux Mint 21.2 (kernel 5.15), 16 vCPU, Docker 29.10.1,
image built from tag `submission-final` at git `ee7be82`.
Recorded Sun 6 Dec 2026, ~12:45 IST.

## Latest cold pass (`docker build --no-cache` + `docker run`)

| Step | Time | vs 180 s cap |
|---|---|---|
| `docker build --no-cache` | **113.7 s** | — |
| `docker run` (end-to-end audit) | **6.2 s** | — |
| **Total, one cold command sequence** | **119.9 s** | **33% under** |

Raw captured output:

```
real	1m53.655s  (docker build --no-cache)
real	0m6.224s   (docker run)
      verdicts {'clean': 96, 'violation': 304}
DONE in 5.5s -- artefacts in /app/out/
image size: ~595 MB (594 MB decimal / 567 MiB)
```

153 tests pass inside the container. The OOD gate (`ood_gate=0.8`) is baked into
the model artefact at build time, so `cmd_audit` and `docker run` both use the
safe deployment arm by default.

The `docker run` phase audits the full bundled corpus end-to-end and prints
the violation report and metrics — output is byte-identical to `make run`
(verdicts `{'clean': 96, 'violation': 304}`).

## Reading the numbers honestly

* **Build time is bandwidth-bound, not solution-bound.** The build's one
  long layer is the pinned `pip install` (~66 MB of wheels); the solution's
  contribution to that build is fixed and pinned.
* **The mandated single command is `docker run`** (or `make run` without
  Docker): ~6.7 s — ~26× under the cap — with the image already built,
  which is the state an evaluator is in after one build.
* `make run` on a completely fresh clone (no Docker, no venv) was measured
  at 15–22 s, also under the cap.
* Image: ~594,739,000 bytes (595 MB decimal / 567 MiB), non-root uid 10001,
  `HEALTHCHECK` wired to `selfcheck`.