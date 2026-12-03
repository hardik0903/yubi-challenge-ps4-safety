from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from yubi_safety.policy.schema import Policy  # noqa: E402

POLICY_PATH = ROOT / "policies" / "voice_collections_v1.yaml"


@pytest.fixture(scope="session")
def policy() -> Policy:
    return Policy.load(POLICY_PATH)


@pytest.fixture(scope="session")
def root() -> Path:
    return ROOT
