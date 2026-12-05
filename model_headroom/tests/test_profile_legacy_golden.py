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

Environment seals (CI repair 2026-12-05, run 47501799942): byte identity is
host-keyed. The suite resolves the MANIFEST seal matching this host's
environment fingerprint; an unsealed host fails CLOSED with a gzip+base64
payload dump (never skipped, never tolerant), so every committed lock stays
byte-exact for exactly the environment class it was recorded from.

Family seals (convergence 2026-12-05, run 47520848407): the per-SKU chase
against the free-runner fleet ended where the evidence put it — payload
content-classes coincide with vendor families, so MANIFEST may additively
license family entries (cpu_vendor + os image + torch capability + torch
build, pointing at a canonical per-family seal directory). Exact-SKU seals
keep precedence. The fail-closed posture is unchanged: no match fails closed
with a dump, and a family-matched payload that is not byte-identical fails
closed with its own distinct GOLDEN SEAL FAMILY MISMATCH dump.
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


def _resolve_seal(
    manifest: dict[str, object],
) -> tuple[dict[str, object] | None, str | None]:
    """Seal entry valid on this host, plus how it matched ('exact'/'family').

    Exact-SKU seals take precedence over family seals, so every host that was
    green before this registry layer stays green on the same bytes. Family
    seals change WHICH committed bytes a host may be checked against, never
    how tightly: a family match with byte-different payload still fails
    closed (see _assert_golden_drift). No match at all returns (None, None)
    and the caller fails closed with a payload dump.
    """
    fingerprint = gen.environment_fingerprint()
    want = gen.seal_id(fingerprint)
    seals = manifest.get("seals")
    if isinstance(seals, list):
        for entry in seals:
            if isinstance(entry, dict) and entry.get("id") == want:
                return entry, "exact"
    want_family = gen.family_id(fingerprint)
    families = manifest.get("families")
    if isinstance(families, list):
        for entry in families:
            if isinstance(entry, dict) and entry.get("id") == want_family:
                return entry, "family"
    return None, None


def _fail_missing_seal(name: str, current_wire: dict[str, object]) -> None:
    """Fail closed, recording this environment's exact payload in the log.

    A host with no committed seal is a missing measurement, never a pass: the
    dump in the message is the byte-exact canonical fixture serialization
    (gzip+base64) so the seal can be committed and the next run locks it.
    This is the NO-MATCH taxonomy arm; a host that matches a family but whose
    payload is not byte-identical gets _fail_family_mismatch instead.
    """
    fingerprint = gen.environment_fingerprint()
    pytest.fail(
        "GOLDEN SEAL MISSING (fail-closed): no seal matches this environment; "
        "decode payload_gz_b64 and commit it as the seal for this fingerprint. "
        f"fingerprint={json.dumps(fingerprint, sort_keys=True)} "
        f"fixture={name} payload_gz_b64={gen.payload_dump(current_wire)}"
    )


def _fail_family_mismatch(name: str, current_wire: dict[str, object]) -> None:
    """Fail closed when a family seal matches but the payload is not it.

    The family rule licenses breadth of matching from the measured equality
    matrix, never tolerance for drift: this payload is a new content class
    (or a compute regression) and gets dumped byte-exactly, exactly like the
    no-match case, with a distinct message so CI readers can tell the two
    fail-closed arms apart.
    """
    fingerprint = gen.environment_fingerprint()
    pytest.fail(
        "GOLDEN SEAL FAMILY MISMATCH (fail-closed): a vendor-family seal "
        "matches this environment but this payload is not byte-identical to "
        "the family golden; if the compute class changed, decode "
        "payload_gz_b64 and commit the exact-SKU seal. "
        f"fingerprint={json.dumps(fingerprint, sort_keys=True)} "
        f"fixture={name} payload_gz_b64={gen.payload_dump(current_wire)}"
    )


def _assert_golden_drift(
    name: str, diffs: list[str], resolution: str, current_wire: dict[str, object]
) -> None:
    """Byte-identity gate with fail-closed taxonomy (never tolerant)."""
    if diffs and resolution == "family":
        _fail_family_mismatch(name, current_wire)
    assert diffs == [], f"{name} legacy drift:\n" + "\n".join(diffs)


def _load_golden(
    name: str, current_wire: dict[str, object]
) -> tuple[dict[str, object], str]:
    """Golden payload for one fixture from the seal valid on this host.

    Returns (golden_wire, resolution) with resolution 'exact' or 'family';
    callers that byte-compare must route their diff list through
    _assert_golden_drift so a family-matched host gets the distinct
    fail-closed message.
    """
    manifest = _load_manifest()
    seal, resolution = _resolve_seal(manifest)
    if seal is None or resolution is None:
        _fail_missing_seal(name, current_wire)
        raise AssertionError  # unreachable; pytest.fail raises
    fixtures = seal["fixtures"]
    assert isinstance(fixtures, list)
    for entry in fixtures:
        assert isinstance(entry, dict)
        if entry["name"] == name:
            path = GOLDEN_DIR / str(entry["file"])
            if not path.exists():
                pytest.fail(f"seal {seal['id']} names missing file {path}")
            return json.loads(path.read_text()), resolution
    pytest.fail(f"seal {seal['id']} has no fixture {name}")
    raise AssertionError  # unreachable; pytest.fail raises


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
    assert manifest["compute_pin"] == {
        "device": "cpu",
        "threads": 1,
        "deterministic_algorithms": True,
    }
    seals = manifest["seals"]
    assert isinstance(seals, list) and seals
    ids = [str(entry["id"]) for entry in seals if isinstance(entry, dict)]
    assert len(ids) == len(set(ids)), "duplicate seal ids"
    assert str(manifest["primary_seal"]) in ids
    for entry in seals:
        assert isinstance(entry, dict)
        for field in ("id", "environment", "sealed_at", "head", "reason"):
            assert entry.get(field), f"seal {entry.get('id')} lacks {field}"
        fixtures = entry["fixtures"]
        assert isinstance(fixtures, list) and len(fixtures) == len(FIXTURE_NAMES)
        for fixture in fixtures:
            assert isinstance(fixture, dict)
            path = GOLDEN_DIR / str(fixture["file"])
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            assert digest == fixture["sha256"], (
                f"golden {fixture['file']} drifted from MANIFEST"
            )
    events = manifest["regeneration_events"]
    assert isinstance(events, list) and events, (
        "MANIFEST must record at least the CI-repair regeneration event"
    )
    for event in events:
        assert isinstance(event, dict)
        for field in ("fixture", "seal", "old_sha256", "new_sha256"):
            assert field in event, f"regeneration event lacks {field}"


def test_family_registry_integrity() -> None:
    """Family entries are additive, tamper-checkable pointers at seal content.

    A family entry must carry the complete FAMILY_MATCH_FIELDS match, an id
    re-derivable from that match, an evidence line naming what licensed it,
    and fixture entries byte-identical to its canonical seal's own entries
    (same file, same sha256, verified against disk). Families own no golden
    bytes of their own — the byte-identity lock stays the canonical seal's.
    """
    manifest = _load_manifest()
    families = manifest.get("families", [])
    assert isinstance(families, list)
    seals = {str(e["id"]): e for e in manifest["seals"] if isinstance(e, dict)}
    ids = [str(entry["id"]) for entry in families]
    assert len(ids) == len(set(ids)), "duplicate family ids"
    assert not set(ids) & set(seals), "family ids namespace-separate from seal ids"
    for entry in families:
        assert isinstance(entry, dict)
        for field in (
            "id",
            "match",
            "canonical_seal",
            "sealed_at",
            "head",
            "reason",
            "evidence",
        ):
            assert entry.get(field), f"family {entry.get('id')} lacks {field}"
        match = entry["match"]
        assert isinstance(match, dict)
        assert set(match) == set(gen.FAMILY_MATCH_FIELDS), (
            f"family {entry['id']} match fields drift from the match rule"
        )
        assert entry["id"] == gen.family_id(match), (
            f"family {entry['id']} id does not re-derive from its match fields"
        )
        assert match["cpu_vendor"] in {"AMD", "INTEL"}, (
            "cpu_vendor OTHER matches no licensed family by construction; a "
            "'fam-' id over OTHER would be an unlicensed pointer"
        )
        canonical = seals[str(entry["canonical_seal"])]
        canon = {
            str(f["name"]): f for f in canonical["fixtures"] if isinstance(f, dict)
        }
        fixtures = entry["fixtures"]
        assert isinstance(fixtures, list) and len(fixtures) == len(FIXTURE_NAMES), (
            f"family {entry['id']} lacks complete fixture coverage"
        )
        for fixture in fixtures:
            assert isinstance(fixture, dict)
            assert str(fixture["name"]) in canon
            assert fixture["file"] == canon[str(fixture["name"])]["file"]
            assert fixture["sha256"] == canon[str(fixture["name"])]["sha256"]
            digest = hashlib.sha256(
                (GOLDEN_DIR / str(fixture["file"])).read_bytes()
            ).hexdigest()
            assert digest == fixture["sha256"], (
                f"family golden {fixture['file']} drifted from MANIFEST"
            )


@pytest.mark.parametrize("name", FIXTURE_NAMES)
def test_tier1_frozen_fields_byte_identical(
    name: str, current_default_runs: dict[str, dict[str, object]]
) -> None:
    current_wire = current_default_runs[name]
    golden_wire, resolution = _load_golden(name, current_wire)
    golden = _strip_allowlisted(golden_wire)
    current = _strip_allowlisted(current_wire)
    diffs = _diff_paths(golden, current)
    _assert_golden_drift(name, diffs, resolution, current_wire)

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
    current = current_default_runs[name]
    golden, _resolution = _load_golden(name, current)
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

    kwargs = gen.build_fixture_kwargs(name)
    kwargs["device"] = gen.COMPUTE_PIN_DEVICE
    with gen.cpu_determinism():
        report = run_analysis(**kwargs, profile=profile)
    current_wire = gen.report_to_golden_dict(report)
    golden_wire, resolution = _load_golden(name, current_wire)
    golden = _strip_allowlisted(golden_wire)
    diffs = _diff_paths(golden, _strip_allowlisted(current_wire))
    _assert_golden_drift(name, diffs, resolution, current_wire)
    metadata = current_wire["metadata"]
    assert isinstance(metadata, dict)
    assert metadata["measurement_profile"] == profile
    assert profile in PROFILE_REGISTRY
    assert isinstance(metadata.get("profile_view"), dict)


def test_golden_suite_is_falsifiable(monkeypatch: pytest.MonkeyPatch) -> None:
    baseline = gen.run_fixture_canonical("G1")
    golden_wire, _resolution = _load_golden("G1", baseline)
    golden = _strip_allowlisted(golden_wire)
    _assert_golden_drift("G1", _diff_paths(golden, baseline), _resolution, baseline)

    weights = scoring.DEFAULT_SIGNAL_WEIGHTS
    monkeypatch.setitem(weights, "effective_rank", weights["effective_rank"] + 0.01)
    perturbed = gen.run_fixture_canonical("G1")
    diffs = _diff_paths(golden, perturbed)
    assert diffs, "perturbing DEFAULT_SIGNAL_WEIGHTS left the golden comparison green"
    assert perturbed["overall_headroom_score"] != golden["overall_headroom_score"] or (
        perturbed["coverage_metrics"] != golden["coverage_metrics"]
    ), "kill criterion: weights must move score or coverage"
