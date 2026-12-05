"""Single-source software version resolution for the model_headroom authority.

Resolves the release version from the installed distribution metadata of the
``sia-hu`` distribution (the one project this package ships in; measured at
``pyproject.toml`` ``[project].name``). The fallback literal is used ONLY when
that metadata is absent, and :class:`SoftwareVersion.fallback` records which
path produced the value, so a fallback stamp is never mistaken for version
identity read from metadata.

A version resolved from a stale or missing distribution (the previous
``'model_headroom'`` lookup always raised ``PackageNotFoundError``) made the
fallback literal the active producer of every stamped ``software_version``.
Stdlib only: importable without the ``[headroom]`` extra.
"""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _dist_version
from typing import NamedTuple

DISTRIBUTION_NAME = "sia-hu"
FALLBACK_VERSION = "0.7.04"


class SoftwareVersion(NamedTuple):
    """Resolved version plus honest provenance of which path produced it.

    Attributes:
        version: The version string to stamp.
        fallback: True when distribution metadata was absent and
            ``FALLBACK_VERSION`` was used; False when the value came from
            installed distribution metadata.
    """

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
