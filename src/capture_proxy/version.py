"""Single-source software version resolution for the capture-proxy carrier.

Mirrors the authority-side resolver: the version comes from the installed
distribution metadata of ``sia-hu`` (the one project this package ships in),
and the fallback literal applies ONLY when that metadata is absent, with
``fallback`` recording which path produced the value. This module duplicates
the resolver rather than importing it from ``model_headroom`` because the
carrier must stay dependency-free of the authority (off-mode purity); the
shared consistency test is what keeps the two resolvers and the pyproject
version in agreement. Stdlib only.
"""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _dist_version
from typing import NamedTuple

DISTRIBUTION_NAME = "sia-hu"
FALLBACK_VERSION = "0.7.04"


class SoftwareVersion(NamedTuple):
    """Resolved version plus honest provenance of which path produced it."""

    version: str
    fallback: bool


def resolve_software_version() -> SoftwareVersion:
    """Resolve the release version from ``sia-hu`` distribution metadata.

    Returns:
        SoftwareVersion: Metadata-backed version with ``fallback=False``, or
        ``FALLBACK_VERSION`` with ``fallback=True`` when metadata is absent.
    """
    try:
        return SoftwareVersion(_dist_version(DISTRIBUTION_NAME), False)
    except PackageNotFoundError:
        return SoftwareVersion(FALLBACK_VERSION, True)
