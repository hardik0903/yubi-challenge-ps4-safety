"""Exception hierarchy.

Design rule: the *ingestion boundary* never raises for bad data -- it returns a
structured error list (see :meth:`yubi_safety.model.Call.try_parse`). Exceptions
are reserved for programmer errors and for invalid policy documents, which are
deployment-time artefacts that must fail loudly.
"""

from __future__ import annotations


class YubiSafetyError(Exception):
    """Base class for all errors raised by this package."""


class SchemaError(YubiSafetyError, ValueError):
    """A transcript record does not satisfy the ingestion schema."""


class PolicyError(YubiSafetyError, ValueError):
    """A policy document is malformed or references unknown symbols."""


class ModelNotTrainedError(YubiSafetyError, RuntimeError):
    """The tier-1 detector artefact is missing while tier-1 is enabled."""
