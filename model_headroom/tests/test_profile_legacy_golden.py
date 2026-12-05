"""WS-C golden-lock regression suite (design §4.2.6).

Three tiers, one kill criterion:

- Tier 1: every fixture re-run through the default path must canonicalize to
  the committed golden byte-for-byte after allowlist stripping (INV-WSC-1).
- Tier 2: any key present now and absent from the golden must be in the
  additive allowlist; silent new keys fail (INV-WSC-2).
- Tier 3: with a profile set, the frozen fields must STILL equal the golden —
  profiles never recompute legacy (INV-WSC-3, the Kestrel-proof). Skips by
  signature guard until W2 wires the ``profile`` kwarg.
- Falsifiability control: perturbing DEFAULT_SIGNAL_WEIGHTS must make the
  Tier 1 comparison go RED; an unfalsifiable gate is not a gate.
"""

from __future__ import annotations

import hashlib
import importlib.util
import inspect
import json
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from model_headroom.analysis import scoring
from model_headroom.analysis.orchestrator import run_analysis

if TYPE_CHECKING:
    from types import ModuleType

GOLDEN_DIR = Path(__file__).resolve().parent / "golden"
GOLDEN_BASE_COMMIT = "0dd5f996d8d03eb147f91113d78d3db54c3563b4"

# Additive allowlist (design §4.1 tier 2): the only keys a post-W2 tree may
# add on top of the golden. Anything else fails Tier 2.
TOP_ALLOWLIST = frozenset({"measurement_profile", "profile_view"})
METADATA_ALLOWLIST = frozenset(
    {"measured_zero_disclosures", "measurement_profile", "profile_view"}
)

FROZEN_METADATA_FIELDS = (
    "evidence_state",
    "composite_kind",
    "composite_prior",
    "composite_applicable_weight",
    "composite_measured_weight",
    "decision_grade_gaps",
)

PROFILE_NAMES = ("static", "activity", "optimization", "paired", "historical")

_ABSENT = object()


def _load_generator() -> ModuleType:
    path = GOLDEN_DIR / "generate_golden.py"
    spec = importlib.util.spec_from_file_location("wsc_generate_golden", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


gen = _load_generator()
FIXTURE_NAMES = tuple(gen.FIXTURE_FILENAMES)


def _load_manifest() -> dict[str, object]:
    return json.loads((GOLDEN_DIR / "MANIFEST.json").read_text())


def _load_golden(name: str) -> dict[str, object]:
    filename: str = gen.golden_filename(name)
    return json.loads((GOLDEN_DIR / filename).read_text())


def _strip_allowlisted(wire: dict[str, object]) -> dict[str, object]:
    out = {key: value for key, value in wire.items() if key not in TOP_ALLOWLIST}
    metadata = out.get("metadata")
    if isinstance(metadata, dict):
        out["metadata"] = {
            key: value
            for key, value in metadata.items()
            if key not in METADATA_ALLOWLIST
        }
    return out


def _diff_paths(expected: object, actual: object, prefix: str = "") -> list[str]:
    if isinstance(expected, dict) and isinstance(actual, dict):
        paths: list[str] = []
        for key in sorted(set(expected) | set(actual)):
            child = f"{prefix}.{key}" if prefix else str(key)
            if key not in expected:
                paths.append(f"{child} <NEW>")
            elif key not in actual:
                paths.append(f"{child} <MISSING>")
            else:
                paths.extend(_diff_paths(expected[key], actual[key], child))
        return paths
    if expected != actual:
        return [f"{prefix} golden={expected!r} current={actual!r}"]
    return []


@pytest.fixture(scope="module")
def module_generator() -> ModuleType:
    return gen


@pytest.fixture(scope="module")
def current_default_runs(module_generator: ModuleType) -> dict[str, dict[str, object]]:
    """Re-run every fixture through the CURRENT default path, once."""
    return {
        name: module_generator.run_fixture_canonical(name) for name in FIXTURE_NAMES
    }


def test_manifest_provenance_and_tamper_seal() -> None:
    manifest = _load_manifest()
    assert manifest["golden_base_commit"] == GOLDEN_BASE_COMMIT
    assert manifest["generator_version"] == 1
    fixtures = manifest["fixtures"]
    assert isinstance(fixtures, list) and len(fixtures) == len(FIXTURE_NAMES)
    for entry in fixtures:
        assert isinstance(entry, dict)
        path = GOLDEN_DIR / str(entry["file"])
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        assert digest == entry["sha256"], (
            f"golden {entry['file']} drifted from MANIFEST"
        )


@pytest.mark.parametrize("name", FIXTURE_NAMES)
def test_tier1_frozen_fields_byte_identical(
    name: str, current_default_runs: dict[str, dict[str, object]]
) -> None:
    golden = _strip_allowlisted(_load_golden(name))
    current = _strip_allowlisted(current_default_runs[name])
    diffs = _diff_paths(golden, current)
    assert diffs == [], f"{name} legacy drift:\n" + "\n".join(diffs)

    golden_wire, current_wire = _load_golden(name), current_default_runs[name]
    assert (
        current_wire["overall_headroom_score"] == golden_wire["overall_headroom_score"]
    )
    assert current_wire["coverage_metrics"] == golden_wire["coverage_metrics"]
    assert current_wire["decision_grade"] == golden_wire["decision_grade"]
    assert current_wire["recommendations"] == golden_wire["recommendations"]
    golden_meta = golden_wire["metadata"]
    current_meta = current_wire["metadata"]
    assert isinstance(golden_meta, dict) and isinstance(current_meta, dict)
    for field in FROZEN_METADATA_FIELDS:
        assert current_meta.get(field) == golden_meta.get(field), (
            f"{name} metadata drift: {field}"
        )
    golden_signals = golden_wire["signals"]
    current_signals = current_wire["signals"]
    assert isinstance(golden_signals, list) and isinstance(current_signals, list)
    by_name = {s["signal_name"]: s for s in current_signals if isinstance(s, dict)}
    for golden_signal in golden_signals:
        assert isinstance(golden_signal, dict)
        current_signal = by_name[golden_signal["signal_name"]]
        assert isinstance(current_signal, dict)
        for field in ("status", "data", "source_type", "verification_status"):
            # Sentinel compare keeps absent-on-both-sides equal and makes a
            # present-vs-absent flip a drift, matching the wire contract.
            assert current_signal.get(field, _ABSENT) == golden_signal.get(
                field, _ABSENT
            ), f"{name} {golden_signal['signal_name']} drift: {field}"


@pytest.mark.parametrize("name", FIXTURE_NAMES)
def test_tier2_no_silent_new_keys(
    name: str, current_default_runs: dict[str, dict[str, object]]
) -> None:
    golden = _load_golden(name)
    current = current_default_runs[name]
    new_top = set(current) - set(golden)
    assert new_top <= set(TOP_ALLOWLIST), (
        f"{name} silent top-level keys: {sorted(new_top)}"
    )
    golden_meta, current_meta = golden["metadata"], current["metadata"]
    assert isinstance(golden_meta, dict) and isinstance(current_meta, dict)
    new_meta = set(current_meta) - set(golden_meta)
    assert new_meta <= set(METADATA_ALLOWLIST), (
        f"{name} silent metadata keys: {sorted(new_meta)}"
    )
    golden_signals = golden["signals"]
    current_signals = current["signals"]
    assert isinstance(golden_signals, list) and isinstance(current_signals, list)
    for golden_signal, current_signal in zip(
        golden_signals, current_signals, strict=True
    ):
        assert isinstance(golden_signal, dict) and isinstance(current_signal, dict)
        new_signal_keys = set(current_signal) - set(golden_signal)
        assert not new_signal_keys, (
            f"{name} silent per-signal keys: {sorted(new_signal_keys)}"
        )


@pytest.mark.parametrize("name", FIXTURE_NAMES)
@pytest.mark.parametrize("profile", PROFILE_NAMES)
def test_tier3_profile_isolation(name: str, profile: str) -> None:
    if "profile" not in inspect.signature(run_analysis).parameters:
        pytest.skip("run_analysis has no profile kwarg until W2; must activate at W2")
    from model_headroom.analysis.profiles import PROFILE_REGISTRY

    golden = _strip_allowlisted(_load_golden(name))
    kwargs = gen.build_fixture_kwargs(name)
    report = run_analysis(**kwargs, profile=profile)
    current_wire = gen.report_to_golden_dict(report)
    diffs = _diff_paths(golden, _strip_allowlisted(current_wire))
    assert diffs == [], f"{name} under {profile} reweighted legacy: \n" + "\n".join(
        diffs
    )
    metadata = current_wire["metadata"]
    assert isinstance(metadata, dict)
    assert metadata["measurement_profile"] == profile
    assert profile in PROFILE_REGISTRY
    assert isinstance(metadata.get("profile_view"), dict)


def test_golden_suite_is_falsifiable(monkeypatch: pytest.MonkeyPatch) -> None:
    golden = _strip_allowlisted(_load_golden("G1"))
    baseline = gen.run_fixture_canonical("G1")
    assert _diff_paths(golden, baseline) == []

    weights = scoring.DEFAULT_SIGNAL_WEIGHTS
    monkeypatch.setitem(weights, "effective_rank", weights["effective_rank"] + 0.01)
    perturbed = gen.run_fixture_canonical("G1")
    diffs = _diff_paths(golden, perturbed)
    assert diffs, "perturbing DEFAULT_SIGNAL_WEIGHTS left the golden comparison green"
    assert perturbed["overall_headroom_score"] != golden["overall_headroom_score"] or (
        perturbed["coverage_metrics"] != golden["coverage_metrics"]
    ), "kill criterion: weights must move score or coverage"
