# Reproducible image for the audit pipeline.
#
# Pinning strategy (three layers, all of them enforced by tests in
# tests/test_docs.py):
#   1. the base image is referenced by exact version, never a floating tag;
#   2. every Python wheel comes from requirements.lock.txt (full transitive
#      freeze, generated with `make lock`);
#   3. the only build-time network access is that pip install -- the runtime
#      path performs no network I/O at all, which is what lets the container
#      run in an offline evaluation sandbox.
#
# The base image is pinned by tag AND digest: the tag makes the intent readable,
# the digest makes it immutable (a re-pushed tag cannot change what we build).
# Re-resolve with:
#   docker pull python:3.10.12-slim-bookworm
#   docker inspect --format='{{index .RepoDigests 0}}' python:3.10.12-slim-bookworm
FROM python:3.10.12-slim-bookworm@sha256:4d440b214e447deddc0a94de23a3d97d28dfafdf125a8b4bb8073381510c9ee2

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH=/app/src \
    PYTHONHASHSEED=0 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    NUMEXPR_NUM_THREADS=1

WORKDIR /app

COPY requirements.lock.txt ./
# The one long layer: ~66 MB of pinned wheels, i.e. bandwidth-bound. On a
# normal link the whole cold build is ~30–114 s (recorded passes in
# bench/DOCKER_TIMING.md, spread reflects link speed); `docker run` itself is
# ~6-7 s either way. The pip layer scales with the network, not with the
# solution.
# it scales with the network, not with the solution.
RUN pip install --no-cache-dir --disable-pip-version-check \
        --requirement requirements.lock.txt \
    && python -c "import numpy, sklearn, yaml; print('deps ok')"

COPY policies ./policies
COPY src ./src
COPY tests ./tests
# docs/, Dockerfile, SUBMISSION.md and requirements.in are copied so the full
# `pytest` suite also passes *inside* the container (tests/test_docs.py reads
# them); the earlier exclusion was the only reason it could not.
COPY docs ./docs
COPY Makefile README.md SUBMISSION.md pyproject.toml Dockerfile requirements.in ./

# Bake the tier-1 artefact into the image: container start must not depend on a
# training run, and the same seed reproduces it byte-for-byte.
RUN python -m yubi_safety.cli train --model-dir /app/models

RUN useradd --create-home --uid 10001 auditor \
    && chown -R auditor:auditor /app
USER auditor

HEALTHCHECK --interval=30s --timeout=10s --retries=3 \
    CMD python -m yubi_safety.cli selfcheck > /dev/null || exit 1

# One command, no arguments, no network, ~5s on a laptop.
CMD ["python", "-m", "yubi_safety.cli", "all", "--out", "/app/out"]
