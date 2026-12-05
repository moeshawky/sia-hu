"""Version identity consistency: every site agrees with pyproject, parsed.

The release previously carried five copies of the version string; the evidence
store's copy queried a distribution name that does not exist, making its
fallback literal the active producer of version identity. Single-source
resolvers now exist per package; this test is the unifier: it parses the
pyproject version and asserts every resolver fallback, every resolved value,
and the absence of stray string literals in the source tree.
"""

from __future__ import annotations

import ast
import tomllib
from pathlib import Path

import capture_proxy.version as carrier_version
import model_headroom.version as authority_version
from capture_proxy.version import resolve_software_version as carrier_resolve
from model_headroom.version import (
    resolve_software_version as authority_resolve,
)

_REPO_ROOT = Path(__file__).resolve().parents[1]

_ALLOWED_LITERAL_FILES = {
    _REPO_ROOT / "src" / "model_headroom" / "version.py",
    _REPO_ROOT / "src" / "capture_proxy" / "version.py",
}


def _pyproject_version() -> str:
    with (_REPO_ROOT / "pyproject.toml").open("rb") as handle:
        data = tomllib.load(handle)
    version = data["project"]["version"]
    assert isinstance(version, str)
    return version


def _string_literals(path: Path) -> set[str]:
    tree = ast.parse(path.read_text())
    return {
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
    }


def test_fallback_literals_match_pyproject() -> None:
    expected = _pyproject_version()
    assert expected == authority_version.FALLBACK_VERSION
    assert expected == carrier_version.FALLBACK_VERSION


def test_resolved_versions_match_pyproject() -> None:
    expected = _pyproject_version()
    assert expected == authority_resolve().version
    assert expected == carrier_resolve().version


def test_sia_version_matches_pyproject() -> None:
    from sia.cli import __version__

    assert __version__ == _pyproject_version()


def test_no_stray_version_literals_in_src() -> None:
    """Only the two resolvers may carry the release version as a literal."""
    expected = _pyproject_version()
    offenders: list[str] = []
    for path in (_REPO_ROOT / "src").rglob("*.py"):
        if path in _ALLOWED_LITERAL_FILES:
            continue
        if expected in _string_literals(path):
            offenders.append(str(path.relative_to(_REPO_ROOT)))
    assert offenders == []


def test_fallback_provenance_is_recorded_in_store_index(tmp_path: Path) -> None:
    from model_headroom.analysis.evidence_store import EvidenceStore

    store = EvidenceStore(tmp_path / "ev")
    artifact = store.store("t", {"k": 1})
    resolved = authority_resolve()
    assert artifact.software_version == resolved.version
    assert artifact.software_version_fallback is resolved.fallback
    entry = store.list_artifacts()[0]
    assert entry["software_version_fallback"] is resolved.fallback
