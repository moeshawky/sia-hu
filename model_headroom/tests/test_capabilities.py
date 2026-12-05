"""WS-D capability registry: schema, structural invariants, CLI surface, and
the codified proof for the offline_evidence_import VERIFIED record.

The invariant tests make the mission's core lie structurally impossible: a
``VERIFIED`` record without an executed-proof pointer cannot be constructed,
and every ``VERIFIED`` record in the registry must point at a proof whose test
file exists in the repo.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from model_headroom.acquire.provenance import EvidenceBundle, EvidenceProvenance
from model_headroom.analysis.evidence_store import EvidenceStore
from model_headroom.capabilities import (
    CAPABILITIES,
    CAPABILITIES_SCHEMA_VERSION,
    CapabilityRecord,
    ProofPointer,
    capabilities_payload,
    render_capabilities_table,
)
from model_headroom.cli import main, parse_args

_REPO_ROOT = Path(__file__).resolve().parents[2]

_REQUIRED_IDS = {
    "static_weight_scan",
    "instrumented_forward",
    "instrumented_backward",
    "controlled_experiment",
    "offline_evidence_import",
    "published_loss_evidence",
}

_EXACT_STATUSES = {
    "VERIFIED",
    "AVAILABLE_BUT_UNTESTED",
    "UNSUPPORTED",
    "BLOCKED",
    "UNAVAILABLE",
}

_EXACT_EVIDENCE_CLASSES = {"A", "B", "C1", "C2", "C3", "C4"}

_EXACT_REQUIREMENTS = {"model_load", "gpu", "checkpoint_format", "network"}

_EXACT_TIERS = {"L0", "L1", "L2"}

_RECORD_KEYS = {
    "capability_id",
    "status",
    "evidence_class",
    "requires",
    "retention_tier",
    "limitation",
    "proof",
}

_TORCH_BLOCKER = """
import sys

class _BlockTorch:
    def find_spec(self, name, path=None, target=None):
        if name == "torch" or name.startswith("torch."):
            raise ImportError(f"torch is blocked in this probe: {name!r}")
        return None

sys.meta_path.insert(0, _BlockTorch())
"""

_CHILD_IMPORT = (
    _TORCH_BLOCKER
    + """
import json, sys
from model_headroom.analysis.evidence_store import EvidenceStore
from model_headroom.acquire.provenance import EvidenceBundle

store = EvidenceStore(sys.argv[1])
raw = store.retrieve(sys.argv[2])
assert raw is not None, "artifact not found in store"
recovered = EvidenceBundle.from_dict(raw)
assert "torch" not in sys.modules, "offline import path pulled torch"
carried = {
    "signal_name": recovered.signal_name,
    "provenance_class": recovered.provenance.provenance_class,
    "evidence_class": recovered.provenance.evidence_class,
    "mechanism": recovered.provenance.mechanism,
    "limitations": list(recovered.provenance.limitations),
    "applicability": recovered.provenance.applicability,
    "payload": recovered.payload,
}
print(json.dumps(carried))
print("OFFLINE-IMPORT-OK")
"""
)


def _record(**overrides: Any) -> CapabilityRecord:
    defaults: dict[str, Any] = {
        "capability_id": "probe-record",
        "status": "AVAILABLE_BUT_UNTESTED",
        "evidence_class": None,
        "requires": (),
        "retention_tier": "L0",
        "limitation": "test record",
    }
    defaults.update(overrides)
    return CapabilityRecord(**defaults)


class TestRegistrySchema:
    def test_payload_schema_version_is_literal_one(self) -> None:
        payload = capabilities_payload()
        assert payload["schema_version"] == "1"
        assert CAPABILITIES_SCHEMA_VERSION == "1"

    def test_payload_records_match_registry_in_order(self) -> None:
        payload = capabilities_payload()
        ids = [entry["capability_id"] for entry in payload["capabilities"]]
        assert ids == [record.capability_id for record in CAPABILITIES]

    def test_required_capabilities_present(self) -> None:
        ids = {record.capability_id for record in CAPABILITIES}
        assert ids >= _REQUIRED_IDS

    def test_capability_ids_unique(self) -> None:
        ids = [record.capability_id for record in CAPABILITIES]
        assert len(ids) == len(set(ids))

    def test_status_vocabulary_exact(self) -> None:
        for record in CAPABILITIES:
            assert record.status in _EXACT_STATUSES

    def test_evidence_classes_within_vocabulary(self) -> None:
        for record in CAPABILITIES:
            assert record.evidence_class is None or (
                record.evidence_class in _EXACT_EVIDENCE_CLASSES
            )

    def test_requirements_within_vocabulary(self) -> None:
        for record in CAPABILITIES:
            assert set(record.requires) <= _EXACT_REQUIREMENTS

    def test_retention_tiers_valid(self) -> None:
        for record in CAPABILITIES:
            assert record.retention_tier in _EXACT_TIERS

    def test_record_to_dict_keys_stable(self) -> None:
        for record in CAPABILITIES:
            assert set(record.to_dict()) == _RECORD_KEYS

    def test_payload_is_json_serializable(self) -> None:
        serialized = json.dumps(capabilities_payload())
        assert json.loads(serialized)["schema_version"] == "1"

    def test_render_table_names_every_record(self) -> None:
        table = render_capabilities_table()
        for record in CAPABILITIES:
            assert record.capability_id in table
        assert "VERIFIED" in table


class TestRecordInvariants:
    def test_verified_without_proof_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="VERIFIED"):
            _record(status="VERIFIED")

    def test_verified_with_proof_is_accepted(self) -> None:
        record = _record(
            status="VERIFIED", proof=ProofPointer(test="t::x", artifact="a")
        )
        assert record.status == "VERIFIED"
        assert record.proof is not None

    def test_empty_capability_id_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="capability_id"):
            _record(capability_id="")

    def test_status_outside_vocabulary_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="outside the declared vocabulary"):
            _record(status="LIKELY")

    def test_evidence_class_outside_vocabulary_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="outside the declared vocabulary"):
            _record(evidence_class="C9")

    def test_requirement_outside_vocabulary_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="outside the declared vocabulary"):
            _record(requires=("teleportation",))

    def test_retention_tier_outside_vocabulary_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="outside the declared vocabulary"):
            _record(retention_tier="L3")

    def test_every_verified_registry_record_has_a_proof(self) -> None:
        verified = [r for r in CAPABILITIES if r.status == "VERIFIED"]
        assert verified, "the registry must contain at least one VERIFIED record"
        for record in verified:
            assert record.proof is not None
            assert record.proof.test
            assert record.proof.artifact

    def test_verified_proof_points_at_an_existing_test_file(self) -> None:
        for record in CAPABILITIES:
            if record.status != "VERIFIED" or record.proof is None:
                continue
            test_path = record.proof.test.split("::", 1)[0]
            assert (_REPO_ROOT / test_path).is_file(), (
                f"{record.capability_id}: proof test file missing: {test_path}"
            )


class TestCliSurface:
    def test_capability_flags_default_false(self) -> None:
        args = parse_args(["--model-name", "x", "--model-path", "/tmp"])
        assert args.capabilities is False
        assert args.capabilities_json is False

    def test_parse_args_capabilities_flag(self) -> None:
        args = parse_args(["--capabilities"])
        assert args.capabilities is True

    def test_capabilities_table_exits_zero_without_model(self, capsys: Any) -> None:
        rc = main(["--capabilities"])
        assert rc == 0
        out = capsys.readouterr().out
        for record in CAPABILITIES:
            assert record.capability_id in out
        assert "VERIFIED" in out
        assert "schema" in out

    def test_capabilities_json_exits_zero(self, capsys: Any) -> None:
        rc = main(["--capabilities-json"])
        assert rc == 0
        payload = json.loads(capsys.readouterr().out)
        assert payload["schema_version"] == "1"
        assert [entry["capability_id"] for entry in payload["capabilities"]] == [
            record.capability_id for record in CAPABILITIES
        ]

    def test_json_takes_precedence_when_both_flags_given(self, capsys: Any) -> None:
        rc = main(["--capabilities", "--capabilities-json"])
        assert rc == 0
        payload = json.loads(capsys.readouterr().out)
        assert payload["schema_version"] == "1"


class TestOfflineImportProof:
    """Codified proof for the offline_evidence_import VERIFIED record.

    Persists a synthetic bundle through the EvidenceStore at 0dd5f99, then
    re-imports it via ``EvidenceBundle.from_dict`` in a fresh torch-blocked
    subprocess (the verify-env interpreter when the suite runs there), and
    asserts every carried field.
    """

    def test_persisted_bundle_reimports_in_fresh_process(self, tmp_path: Path) -> None:
        bundle = EvidenceBundle(
            signal_name="loss_saturation",
            provenance=EvidenceProvenance(
                provenance_class="published_context",
                acquisition_method="hub_metadata_tree",
                evidence_class="B",
                mechanism="existing_artifact",
                limitations=("training split only",),
                applicability="synthetic WS-D offline-import fixture",
            ),
            payload={"points": [[0, 2.0, False], [1, 1.5, False]]},
        )
        store = EvidenceStore(tmp_path / "evidence")
        artifact = store.store("evidence_bundle", bundle.to_dict())
        assert store.verify(artifact.artifact_id)["verified"] is True

        child = tmp_path / "child_import.py"
        child.write_text(_CHILD_IMPORT)
        proc = subprocess.run(
            [sys.executable, str(child), str(store.root), artifact.artifact_id],
            capture_output=True,
            text=True,
            cwd=str(tmp_path),
        )
        assert proc.returncode == 0, proc.stderr
        assert "OFFLINE-IMPORT-OK" in proc.stdout

        carried = json.loads(proc.stdout.splitlines()[0])
        assert carried["signal_name"] == bundle.signal_name
        assert carried["provenance_class"] == "published_context"
        assert carried["evidence_class"] == "B"
        assert carried["mechanism"] == "existing_artifact"
        assert carried["limitations"] == ["training split only"]
        assert carried["applicability"] == "synthetic WS-D offline-import fixture"
        assert carried["payload"] == bundle.payload
