"""Submission hygiene, checked by script rather than by eye.

These are the mandate checks that have objective answers: word limit, required
sections, repository schema, dependency pinning, no floating base image. They are
tests, not a checklist, because a checklist gets skipped at 2 a.m.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

WORD_LIMIT = 800


@pytest.fixture(scope="module")
def root_dir() -> Path:
    return Path(__file__).resolve().parents[1]


def test_repository_schema_matches_the_brief(root_dir: Path):
    for name in ("README.md", "SUBMISSION.md", "Dockerfile"):
        assert (root_dir / name).is_file(), f"missing {name}"
    assert (root_dir / "src" / "yubi_safety" / "__init__.py").is_file()
    assert (root_dir / "tests").is_dir()


def test_submission_word_limit(root_dir: Path):
    words = len((root_dir / "SUBMISSION.md").read_text(encoding="utf-8").split())
    assert words <= WORD_LIMIT, f"SUBMISSION.md is {words} words, limit {WORD_LIMIT}"


def test_submission_has_every_required_section(root_dir: Path):
    text = (root_dir / "SUBMISSION.md").read_text(encoding="utf-8")
    for heading in (
        "Problem Definition",
        "Solution Approach",
        "User Interface Design",
        "System Architecture",
        "Invariants, Concurrency",
        "Empirical Benchmarks",
        "Trade-Off Analysis",
        "AI Assistance Audit Log",
    ):
        assert heading in text, f"missing section: {heading}"
    for field in (
        "Candidate Name",
        "Institution & Roll Identifier",
        "GitHub Repository Link",
        "Target Commit Hash",
    ):
        assert field in text, f"missing header field: {field}"
    assert "23BAI11153" in text
    assert "VIT Bhopal" in text


def test_readme_documents_a_single_command(root_dir: Path):
    text = (root_dir / "README.md").read_text(encoding="utf-8")
    assert "make run" in text
    assert "docker run" in text


def test_every_runtime_dependency_is_pinned(root_dir: Path):
    lock = (root_dir / "requirements.lock.txt").read_text(encoding="utf-8")
    unpinned = [
        line.strip()
        for line in lock.splitlines()
        if line.strip() and not line.startswith("#") and "==" not in line
    ]
    assert unpinned == [], f"unpinned requirements: {unpinned}"

    declared = (root_dir / "requirements.in").read_text(encoding="utf-8")
    for line in declared.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        assert "==" in stripped, f"requirement.in entry not pinned: {stripped}"
        assert stripped in lock, f"{stripped} missing from the lock file"


def test_dockerfile_avoids_floating_tags(root_dir: Path):
    text = (root_dir / "Dockerfile").read_text(encoding="utf-8")
    froms = [line for line in text.splitlines() if line.strip().upper().startswith("FROM ")]
    assert froms, "Dockerfile has no FROM line"
    for line in froms:
        assert ":latest" not in line, f"floating tag: {line}"
        image = line.split()[1]
        assert ":" in image or "@sha256:" in image, f"unpinned base image: {line}"
    assert "requirements.lock.txt" in text
    assert "USER " in text, "container should not run as root"


def test_ci_configuration_pins_the_interpreter(root_dir: Path):
    pyproject = (root_dir / "pyproject.toml").read_text(encoding="utf-8")
    assert 'requires-python = ">=3.10,<3.13"' in pyproject
    # every direct runtime dependency must appear in pyproject too
    for dep in ("numpy==", "scikit-learn==", "PyYAML=="):
        assert re.search(dep, pyproject), f"{dep} missing from pyproject"


def test_required_engineering_docs_exist(root_dir: Path):
    for name in (
        "DECISIONS.md",
        "AI_AUDIT.md",
        "INTERVIEW_PREP.md",
        "EXPLAIN.md",
        "WEAK_SPOTS.md",
    ):
        path = root_dir / "docs" / name
        assert path.is_file(), f"missing docs/{name}"
        assert len(path.read_text(encoding="utf-8")) > 500, f"docs/{name} looks like a stub"


def test_policy_and_pipeline_are_wired(root_dir: Path):
    import subprocess
    import sys

    out = subprocess.run(
        [sys.executable, "-m", "yubi_safety.cli", "selfcheck"],
        cwd=root_dir,
        capture_output=True,
        text=True,
        env={"PYTHONPATH": "src", "PATH": "/usr/bin:/bin"},
    )
    assert out.returncode == 0, out.stderr
    assert "policy ok" in out.stdout


def test_ai_audit_log_has_real_incidents(root_dir: Path):
    text = (root_dir / "docs" / "AI_AUDIT.md").read_text(encoding="utf-8")
    rows = [line for line in text.splitlines() if line.startswith("| ") and "|" in line[2:]]
    assert len(rows) >= 10, "expected at least nine logged incidents plus the header"
    assert "Diagnosed" in text or "diagnosed" in text


def test_cli_accepts_global_options_before_and_after_the_subcommand(root_dir: Path, tmp_path: Path):
    """Regression: the container build failed because `--model-dir` only worked
    before the subcommand. Both spellings must be accepted, and the value given
    must win over the subparser's default."""
    import subprocess
    import sys

    for order in ("before", "after"):
        target = tmp_path / order
        argv = (
            [sys.executable, "-m", "yubi_safety.cli", "--model-dir", str(target), "train", "--n", "30"]
            if order == "before"
            else [sys.executable, "-m", "yubi_safety.cli", "train", "--n", "30", "--model-dir", str(target)]
        )
        out = subprocess.run(
            argv,
            cwd=root_dir,
            capture_output=True,
            text=True,
            env={"PYTHONPATH": "src", "PATH": "/usr/bin:/bin", "OMP_NUM_THREADS": "1"},
        )
        assert out.returncode == 0, f"{order}: {out.stderr[-800:]}"
        assert (target / "tier1.json").is_file(), f"{order}: artefact not written to {target}"
