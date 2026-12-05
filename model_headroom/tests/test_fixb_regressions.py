"""FIX-B regressions: evidence interop on existing contracts.

Covers the guardian proposals 1/2/3/6 claims on the authority side:
typed EvidenceBundle serialization, the repr-string rejection at the store
boundary, machine-readable evidence classes at every producer, the
exact_checkpoint provenance guard, decision parameters in the store index,
the refusal artifact reader's schema-version record-or-reject, and the
torch-free-process round trip executed in subprocesses.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import subprocess
import sys
from typing import TYPE_CHECKING, Any

import pytest

from model_headroom.acquire.probe_integration import (
    probe_evidence_to_metadata,
    probe_to_evidence_bundle,
)
from model_headroom.acquire.probes import ProbeBudget, ProbeResult, ProbeSpec, run_probe
from model_headroom.acquire.provenance import (
    BUNDLE_SCHEMA_VERSION,
    EvidenceBundle,
    EvidenceProvenance,
)
from model_headroom.acquire.published import extract_loss_trajectory
from model_headroom.analysis.evidence_store import (
    EvidenceStore,
    UnserializablePayloadError,
)
from model_headroom.analysis.intervention_record import InterventionRecord
from model_headroom.paired.cli import main as paired_main
from model_headroom.paired.decision import ABS_TOL, COVERAGE_THRESHOLD, REL_TOL
from model_headroom.refusal.artifact import ARTIFACT_SCHEMA_VERSION
from model_headroom.refusal.runtime import load_artifact
from model_headroom.version import resolve_software_version

if TYPE_CHECKING:
    from pathlib import Path

_TENSOR_REFUSAL_DIRECTION = "refusal_direction"


def _store(tmp_path: Path) -> EvidenceStore:
    return EvidenceStore(tmp_path / "evidence")


def _spec(**overrides: Any) -> ProbeSpec:
    defaults: dict[str, Any] = {
        "probe_id": "fixb1",
        "question": "q",
        "hypothesis": "h",
        "target_model": "m",
        "target_revision": None,
        "measurement": "m",
        "acquisition_mechanism": "pytorch_forward",
        "input_data": None,
        "input_provenance": None,
        "experimental_control": None,
        "intervention": None,
        "seed": 1,
        "budget": ProbeBudget(max_seconds=10.0, max_model_loads=1),
        "stopping_condition": "never",
        "expected_observations": None,
    }
    defaults.update(overrides)
    return ProbeSpec(**defaults)


def _probe_result(mechanism: str | None) -> ProbeResult:
    acquisition = f"probe:{mechanism}" if mechanism is not None else ""
    return ProbeResult(
        probe_id="fixb-direct",
        status="completed",
        observations={"obs": 1},
        provenance=EvidenceProvenance(
            provenance_class="locally_measured",
            acquisition_method=acquisition,
        ),
    )


class TestTypedSerialization:
    def test_bundle_round_trips_through_store(self, tmp_path: Path) -> None:
        store = _store(tmp_path)
        bundle = EvidenceBundle(
            signal_name="loss_saturation",
            provenance=EvidenceProvenance(
                provenance_class="published_context",
                acquisition_method="hub_metadata_tree",
                limitations=("training split only",),
                evidence_class="B",
            ),
            payload={"points": [[0, 2.0, False]]},
        )
        artifact = store.store("evidence_bundle", bundle.to_dict())
        recovered = EvidenceBundle.from_dict(store.retrieve(artifact.artifact_id))
        assert recovered == bundle
        assert recovered.provenance.limitations == ("training split only",)
        assert store.verify(artifact.artifact_id)["verified"] is True

    def test_from_dict_rejects_unknown_version_naming_both(self) -> None:
        bundle = EvidenceBundle("s", EvidenceProvenance("unavailable"), None)
        raw = bundle.to_dict()
        raw["bundle_schema_version"] = "999"
        with pytest.raises(ValueError) as exc_info:
            EvidenceBundle.from_dict(raw)
        message = str(exc_info.value)
        assert BUNDLE_SCHEMA_VERSION in message
        assert "999" in message

    def test_from_dict_rejects_missing_version(self) -> None:
        bundle = EvidenceBundle("s", EvidenceProvenance("unavailable"), None)
        raw = bundle.to_dict()
        del raw["bundle_schema_version"]
        with pytest.raises(ValueError, match="expected '1', got None"):
            EvidenceBundle.from_dict(raw)

    def test_store_rejects_raw_dataclass(self, tmp_path: Path) -> None:
        store = _store(tmp_path)
        bundle = EvidenceBundle("s", EvidenceProvenance("unavailable"), None)
        with pytest.raises(UnserializablePayloadError) as exc_info:
            store.store("evidence_bundle", bundle)
        message = str(exc_info.value)
        assert "evidence_bundle" in message
        assert "EvidenceBundle" in message
        listing = store.list_artifacts()
        assert listing == [] or all(
            "evidence_bundle" not in a["artifact_id"] for a in listing
        )

    def test_store_accepts_asdict_payloads(self, tmp_path: Path) -> None:
        store = _store(tmp_path)
        record = InterventionRecord(
            intervention_id="irec-1",
            intervention_type="continuous_parameters_frozen_codes",
            checkpoint_hash="c" * 16,
            architecture="bert-base",
            runtime_versions={},
            affected_parameters=[],
            baseline_measurements={"loss": 1.0},
            post_measurements={"loss": 0.7},
        )
        artifact = store.store(
            "intervention_record", dataclasses.asdict(record), parameters={}
        )
        assert store.verify(artifact.artifact_id)["verified"] is True

    def test_hash_unchanged_for_json_safe_payload(self, tmp_path: Path) -> None:
        store = _store(tmp_path)
        content = {"b": 2, "a": [1, 2.5, True, None], "nested": {"k": "v"}}
        artifact = store.store("t", content)
        expected = hashlib.sha256(
            json.dumps(content, sort_keys=True).encode()
        ).hexdigest()
        assert artifact.content_hash == expected


class TestEvidenceClasses:
    @pytest.mark.parametrize(
        ("mechanism", "expected"),
        [
            ("behavioral_inference", "C1"),
            ("pytorch_forward", "C2"),
            ("activation_streaming", "C2"),
            ("pytorch_backward", "C3"),
            ("pytorch_one_step", "C4"),
            ("existing_artifact", "B"),
        ],
    )
    def test_probe_mechanism_maps_to_class(self, mechanism: str, expected: str) -> None:
        bundle = probe_to_evidence_bundle(_probe_result(mechanism), "grad_weight_ratio")
        assert bundle.provenance.evidence_class == expected
        assert bundle.provenance.mechanism == mechanism

    def test_unknown_mechanism_stays_none(self) -> None:
        bundle = probe_to_evidence_bundle(_probe_result("teleportation"), "s")
        assert bundle.provenance.evidence_class is None
        assert bundle.provenance.mechanism is None

    def test_probe_id_prose_is_not_a_mechanism(self) -> None:
        result = ProbeResult(probe_id="int1", status="completed", observations={"o": 1})
        bundle = probe_to_evidence_bundle(result, "s")
        assert bundle.provenance.evidence_class is None
        assert bundle.provenance.mechanism is None

    def test_explicit_stamp_survives(self) -> None:
        result = _probe_result("pytorch_forward")
        result = dataclasses.replace(
            result,
            provenance=dataclasses.replace(
                result.provenance, evidence_class="C4", mechanism="pytorch_one_step"
            ),
        )
        bundle = probe_to_evidence_bundle(result, "s")
        assert bundle.provenance.evidence_class == "C4"
        assert bundle.provenance.mechanism == "pytorch_one_step"

    def test_run_probe_path_stamps_class(self) -> None:
        result = run_probe(
            _spec(acquisition_mechanism="pytorch_backward"), execute=lambda: {"x": 1}
        )
        bundle = probe_to_evidence_bundle(result, "grad_weight_ratio")
        assert bundle.provenance.evidence_class == "C3"
        assert bundle.provenance.mechanism == "pytorch_backward"

    def test_published_success_stamps_B(self) -> None:
        bundle = extract_loss_trajectory(
            {"losses": [2.0, 1.5, 1.2]}, repo_id="m/x", file_path="run_record.json"
        )
        assert bundle.provenance.provenance_class == "published_context"
        assert bundle.provenance.evidence_class == "B"

    def test_published_unavailable_keeps_class_none(self) -> None:
        bundle = extract_loss_trajectory(
            {"unrelated": 3}, repo_id="m/x", file_path="run_record.json"
        )
        assert bundle.provenance.provenance_class == "unavailable"
        assert bundle.provenance.evidence_class is None

    def test_metadata_carries_evidence_class(self) -> None:
        bundle = probe_to_evidence_bundle(
            _probe_result("pytorch_backward"), "grad_weight_ratio"
        )
        entry = probe_evidence_to_metadata([bundle])["probe_evidence:grad_weight_ratio"]
        assert entry["evidence_class"] == "C3"
        assert entry["mechanism"] == "pytorch_backward"
        assert entry["backend_version"] is None


class TestProvenanceGuard:
    def test_probe_with_exact_checkpoint_is_rejected(self) -> None:
        result = _probe_result("pytorch_forward")
        result = dataclasses.replace(
            result,
            provenance=dataclasses.replace(
                result.provenance, provenance_class="exact_checkpoint"
            ),
        )
        with pytest.raises(ValueError, match="exact_checkpoint"):
            probe_to_evidence_bundle(result, "s")

    def test_locally_measured_is_accepted(self) -> None:
        bundle = probe_to_evidence_bundle(_probe_result("pytorch_forward"), "s")
        assert bundle.provenance.provenance_class == "locally_measured"

    def test_guard_is_scoped_to_probe_origin(self) -> None:
        bundle = EvidenceBundle(
            signal_name="loss_saturation",
            provenance=EvidenceProvenance(
                provenance_class="published_context", evidence_class="B"
            ),
            payload=None,
        )
        assert bundle.provenance.evidence_class == "B"


class TestDecisionParameters:
    def _record_path(self, tmp_path: Path) -> Path:
        record = InterventionRecord(
            intervention_id="irec-fixb",
            intervention_type="continuous_parameters_frozen_codes",
            checkpoint_hash="c" * 16,
            architecture="bert-base",
            runtime_versions={},
            affected_parameters=["encoder.layer0.q_proj.weight"],
            baseline_measurements={"loss": 1.0, "kl": 0.5},
            post_measurements={"loss": 0.7, "kl": 0.4},
        )
        path = tmp_path / "irec.json"
        path.write_text(record.to_json())
        return path

    def test_index_entry_carries_parameters(self, tmp_path: Path, capsys: Any) -> None:
        record = self._record_path(tmp_path)
        store_dir = tmp_path / "ev"
        rc = paired_main(
            [
                "decide",
                "--baseline",
                str(record),
                "--held-out-keys",
                "loss",
                "--coverage",
                "0.9",
                "--store",
                str(store_dir),
                "--out",
                str(tmp_path / "dec.json"),
            ]
        )
        assert rc == 0
        capsys.readouterr()
        index = json.loads((store_dir / "index.json").read_text())
        entry = index[-1]
        parameters = entry["parameters"]
        assert parameters["held_out_keys"] == ["loss"]
        assert parameters["coverage"] == 0.9
        assert parameters["thresholds"] == {
            "coverage_threshold": COVERAGE_THRESHOLD,
            "abs_tol": ABS_TOL,
            "rel_tol": REL_TOL,
        }
        resolved = resolve_software_version()
        assert entry["software_version"] == resolved.version
        assert entry["software_version_fallback"] is resolved.fallback
        store = EvidenceStore(store_dir)
        assert store.verify(entry["artifact_id"])["verified"] is True


class TestOrchestratorProvenanceEcho:
    def test_gradient_status_reaches_report_metadata(self, tmp_path: Path) -> None:
        import torch

        from model_headroom.analysis.orchestrator import run_analysis
        from model_headroom.models.types import GradientProvenance, GradientWeightPair

        pair = GradientWeightPair(
            gradient=torch.tensor([1.0, 2.0]),
            weight=torch.tensor([3.0, 4.0]),
            layer_name="layer.0",
        )
        provenance = GradientProvenance(
            gradient_status="not_captured",
            gradient_status_raw="captur",
        )
        report = run_analysis(
            model_name="synthetic",
            model_path=str(tmp_path),
            weight_pairs=[pair],
            gradient_provenance=provenance,
        )
        echo = report.metadata["gradient_provenance"]
        assert echo["gradient_status"] == "not_captured"
        assert echo["gradient_status_raw"] == "captur"

    def test_absent_gradient_status_echoes_none(self, tmp_path: Path) -> None:
        import torch

        from model_headroom.analysis.orchestrator import run_analysis
        from model_headroom.models.types import GradientProvenance, GradientWeightPair

        pair = GradientWeightPair(
            gradient=torch.tensor([1.0, 2.0]),
            weight=torch.tensor([3.0, 4.0]),
            layer_name="layer.0",
        )
        report = run_analysis(
            model_name="synthetic",
            model_path=str(tmp_path),
            weight_pairs=[pair],
            gradient_provenance=GradientProvenance(),
        )
        echo = report.metadata["gradient_provenance"]
        assert echo["gradient_status"] is None
        assert echo["gradient_status_raw"] is None


class TestRefusalReaderSchema:
    def _write(self, tmp_path: Path, metadata: dict[str, str]) -> Path:
        import torch
        from safetensors.torch import save_file

        path = tmp_path / "artifact.safetensors"
        save_file(
            {_TENSOR_REFUSAL_DIRECTION: torch.tensor([1.0, 0.0, 0.0])},
            path,
            metadata=metadata,
        )
        return path

    def test_missing_schema_version_is_recorded(self, tmp_path: Path) -> None:
        path = self._write(tmp_path, {"source": "test"})
        artifact = load_artifact(str(path))
        assert artifact.metadata["schema_version_status"] == "missing"

    def test_current_schema_version_loads_cleanly(self, tmp_path: Path) -> None:
        path = self._write(
            tmp_path, {"schema_version": ARTIFACT_SCHEMA_VERSION, "source": "test"}
        )
        artifact = load_artifact(str(path))
        assert "schema_version_status" not in artifact.metadata

    def test_mismatched_schema_version_names_both(self, tmp_path: Path) -> None:
        path = self._write(tmp_path, {"schema_version": "999"})
        with pytest.raises(ValueError, match="expected '1', got '999'"):
            load_artifact(str(path))


_TORCH_BLOCKER = """
import sys

class _BlockTorch:
    def find_spec(self, name, path=None, target=None):
        if name == "torch" or name.startswith("torch."):
            raise ImportError(f"torch is blocked in this probe: {name!r}")
        return None

sys.meta_path.insert(0, _BlockTorch())
"""

_CHILD_STORE = (
    _TORCH_BLOCKER
    + """
import json, sys
from model_headroom.analysis.evidence_store import EvidenceStore
from model_headroom.acquire.provenance import EvidenceBundle, EvidenceProvenance

bundle = EvidenceBundle(
    signal_name="loss_saturation",
    provenance=EvidenceProvenance(
        provenance_class="published_context",
        acquisition_method="hub_metadata_tree",
        evidence_class="B",
        limitations=("training split only",),
    ),
    payload={"points": [[0, 2.0, False]]},
)
store = EvidenceStore(sys.argv[1])
artifact = store.store("evidence_bundle", bundle.to_dict())
assert "torch" not in sys.modules, "evidence_store pulled torch at import"
print(json.dumps({"artifact_id": artifact.artifact_id}))
"""
)

_CHILD_READ = (
    _TORCH_BLOCKER
    + """
import json, sys
from model_headroom.analysis.evidence_store import EvidenceStore
from model_headroom.acquire.provenance import EvidenceBundle, EvidenceProvenance

store = EvidenceStore(sys.argv[1])
raw = store.retrieve(sys.argv[2])
recovered = EvidenceBundle.from_dict(raw)
expected = EvidenceBundle(
    signal_name="loss_saturation",
    provenance=EvidenceProvenance(
        provenance_class="published_context",
        acquisition_method="hub_metadata_tree",
        evidence_class="B",
        limitations=("training split only",),
    ),
    payload={"points": [[0, 2.0, False]]},
)
assert recovered == expected, recovered
assert recovered.provenance.limitations == ("training split only",)
assert store.verify(sys.argv[2])["verified"] is True
assert "torch" not in sys.modules, "deserialization path pulled torch"
print("TORCH-FREE-READ-OK")
"""
)


class TestTorchFreeProcessRoundTrip:
    def test_store_then_new_process_rehydrates_without_torch(
        self, tmp_path: Path
    ) -> None:
        store_dir = tmp_path / "ev"
        env_cwd = tmp_path
        write_store = tmp_path / "child_store.py"
        write_store.write_text(_CHILD_STORE)
        write_read = tmp_path / "child_read.py"
        write_read.write_text(_CHILD_READ)

        store_proc = subprocess.run(
            [sys.executable, str(write_store), str(store_dir)],
            capture_output=True,
            text=True,
            cwd=str(env_cwd),
        )
        assert store_proc.returncode == 0, store_proc.stderr
        artifact_id = json.loads(store_proc.stdout)["artifact_id"]

        read_proc = subprocess.run(
            [sys.executable, str(write_read), str(store_dir), artifact_id],
            capture_output=True,
            text=True,
            cwd=str(env_cwd),
        )
        assert read_proc.returncode == 0, read_proc.stderr
        assert "TORCH-FREE-READ-OK" in read_proc.stdout
