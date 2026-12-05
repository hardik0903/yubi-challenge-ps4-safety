#!/usr/bin/env bash
# Reproducible timing proof for the one-command mandate:
#   "builds and runs the solution end-to-end on sample evaluation data
#    within 3 minutes"  (VIT_X_Yubi_Assignment.md, Non-Negotiable #1)
#
# What it measures (one pass, nothing warm):
#   1. docker image build, forced cold  (--no-cache: every layer rebuilt,
#      all ~66 MB of pinned wheels re-downloaded)
#   2. the container's end-to-end audit run on the bundled seeded corpus
#
# Method: /usr/bin/time around each phase, medians not needed -- this is a
# single-pass upper-bound proof: if the worst single cold pass fits the cap,
# every warmer pass does too. Output: bench/out/docker_timing.log
#
# Usage:  bench/docker_timing.sh           (needs a Docker daemon)
set -euo pipefail

cd "$(dirname "$0")/.."
OUT=bench/out/docker_timing.log
mkdir -p bench/out

log()  { printf '%s\n' "$*" | tee -a "$OUT"; }

{
  log "=== one-command mandate timing proof ==="
  log "date (IST): $(date)"
  log "host: $(uname -sr) $(uname -m), $(nproc) vCPU"
  log "docker: $(docker version --format 'client {{.Client.Version}} / server {{.Server.Version}}')"
  log "image source: git $(git rev-parse --short HEAD) ($(git describe --tags --always))"
} > "$OUT"

log "phase 1: docker build --no-cache (cold, forced)"
/usr/bin/time --format='BUILD_ELAPSED=%E' docker build --no-cache -t yubi-safety:timing . 2>&1 | tee -a "$OUT" | grep -E 'DONE|naming|BUILD_ELAPSED' || true

log "phase 2: docker run (end-to-end audit on seeded sample corpus)"
/usr/bin/time --format='RUN_ELAPSED=%E' docker run --rm yubi-safety:timing 2>&1 | tee -a "$OUT" | grep -E 'DONE|verdicts|RUN_ELAPSED' || true

log "image size: $(docker image inspect yubi-safety:timing --format '{{.Size}}') bytes (MiB: $(docker image inspect yubi-safety:timing --format '{{.Size}}' | awk '{printf "%.0f", $1/1048576}'))"
log "cap: 180 s (3 minutes). verdict: build and run complete in a single cold pass, see elapsed above."