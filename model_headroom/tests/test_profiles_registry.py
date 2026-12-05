"""WS-C W1 profile registry and view tests (design §10 row W1).

Fixtures come from the golden generator (single fixture source of truth);
the all-admit equivalence test pins the profile view against the legacy
composite so a second divergent scoring implementation cannot survive.
"""

from __future__ import annotations

import dataclasses
import importlib.util
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

from model_headroom.analysis.intervention_record import InterventionRecord
from model_headroom.analysis.orchestrator import run_analysis
from model_headroom.analysis.profiles import (
    PROFILE_REGISTRY,
    ProfileSpec,
    compute_profile_view,
    profile_gap_messages,
    resolve_profile,
)

if TYPE_CHECKING:
    from types import ModuleType

GOLDEN_DIR = Path(__file__).resolve().parent / "golden"


def _load_generator() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "wsc_generate_golden", GOLDEN_DIR / "generate_golden.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


gen = _load_generator()
FIXTURE_NAMES = tuple(gen.FIXTURE_FILENAMES)

ALL_SIGNALS = (
    "loss_saturation",
    "growth_factor",
    "effective_rank",
    "grad_weight_ratio",
    "dead_neurons",
    "load_balance",
    "specialization",
)

ALL_CLASSES = frozenset({"A", "B", "C1", "C2", "C3", "C4", "C-none"})


def _all_admit_spec() -> ProfileSpec:
    return ProfileSpec(
        name="static",
        ontology_class="Structure",
        admitted_signals=ALL_SIGNALS,
        admitted_evidence_classes=ALL_CLASSES,
        measured_zero_policy="neutral_disclosed",
        decision_grade_cap="full",
        scope_rationale="hand-built equivalence spec admitting every signal and class",
    )


def _run(name: str, **overrides: Any) -> Any:
    kwargs = gen.build_fixture_kwargs(name)
    kwargs.update(overrides)
    return run_analysis(**kwargs)


def _record(**overrides: Any) -> InterventionRecord:
    fields: dict[str, Any] = {
        "intervention_id": "wsc-test-1",
        "intervention_type": "lora",
        "checkpoint_hash": "sha256:test",
        "architecture": "moe",
        "runtime_versions": {},
        "affected_parameters": ["layers.0.mlp"],
        "baseline_measurements": {"grad_weight_ratio": 0.2},
        "post_measurements": {"grad_weight_ratio": 0.05},
    }
    fields.update(overrides)
    return InterventionRecord(**fields)


def test_registry_exact_five_entries_frozen_without_weights() -> None:
    assert set(PROFILE_REGISTRY) == {
        "static",
        "activity",
        "optimization",
        "paired",
        "historical",
    }
    for name, spec in PROFILE_REGISTRY.items():
        assert spec.name == name
        assert set(spec.admitted_signals) <= set(ALL_SIGNALS)
        assert spec.admitted_signals == tuple(
            s for s in ALL_SIGNALS if s in spec.admitted_signals
        )
        assert spec.admitted_evidence_classes <= ALL_CLASSES
        field_names = {f.name for f in dataclasses.fields(spec)}
        assert not any("weight" in f for f in field_names), (
            "INV-WSC-3: profiles must not own weights"
        )
    spec = PROFILE_REGISTRY["optimization"]
    with pytest.raises(dataclasses.FrozenInstanceError):
        spec.admitted_signals = ()  # type: ignore[misc]


def test_registry_matrix_fidelity() -> None:
    expected: dict[str, tuple[tuple[str, ...], frozenset[str], str, str]] = {
        "static": (
            ("effective_rank", "specialization"),
            frozenset({"C-none", "B"}),
            "neutral_disclosed",
            "full",
        ),
        "activity": (
            ("dead_neurons", "load_balance", "specialization"),
            frozenset({"C1", "C2", "B"}),
            "count",
            "full",
        ),
        "optimization": (
            ("loss_saturation", "growth_factor", "grad_weight_ratio"),
            frozenset({"B", "C3", "C4"}),
            "count",
            "full",
        ),
        "paired": (
            ("grad_weight_ratio",),
            frozenset({"B", "C4"}),
            "count",
            "full",
        ),
        "historical": (
            ("loss_saturation", "growth_factor"),
            frozenset({"A", "B"}),
            "neutral_disclosed",
            "diagnostic_only",
        ),
    }
    for name, (signals, classes, zero_policy, cap) in expected.items():
        spec = PROFILE_REGISTRY[name]
        assert spec.admitted_signals == signals, name
        assert spec.admitted_evidence_classes == classes, name
        assert spec.measured_zero_policy == zero_policy, name
        assert spec.decision_grade_cap == cap, name


def test_diagnostics_never_admitted() -> None:
    for spec in PROFILE_REGISTRY.values():
        assert "gradient_coherence" not in spec.admitted_signals
        assert "gradient_effective_rank" not in spec.admitted_signals


def test_resolve_profile() -> None:
    assert resolve_profile(None) is None
    for name in PROFILE_REGISTRY:
        assert resolve_profile(name) is PROFILE_REGISTRY[name]
    with pytest.raises(ValueError) as excinfo:
        resolve_profile("bogus")
    message = str(excinfo.value)
    assert "bogus" in message
    for name in PROFILE_REGISTRY:
        assert name in message


@pytest.mark.parametrize("name", FIXTURE_NAMES)
def test_all_admit_neutral_view_equals_legacy(name: str) -> None:
    report = _run(name)
    view = compute_profile_view(report, _all_admit_spec())
    assert view.composite == pytest.approx(report.overall_headroom_score, abs=1e-12)
    assert view.coverage == pytest.approx(report.coverage_metrics.coverage, abs=1e-12)
    assert view.measured_weight == pytest.approx(
        report.coverage_metrics.measured_weight, abs=1e-12
    )
    assert view.in_scope_signals == ALL_SIGNALS
    assert view.excluded_signals == ()


def test_measured_zero_counted_under_optimization() -> None:
    g3 = _run("G3")
    g4 = _run("G4")
    spec = PROFILE_REGISTRY["optimization"]
    v3 = compute_profile_view(g3, spec)
    v4 = compute_profile_view(g4, spec)
    assert v3.coverage > 0.0, "INV-WSC-4: counted measured_zero must produce coverage"
    assert v3.evidence_state not in ("insufficient_evidence", "no_applicable_signals")
    assert v3.measured_weight == pytest.approx(0.15, abs=1e-12)
    assert v4.measured_weight == pytest.approx(0.15, abs=1e-12), (
        "INV-WSC-4: all-zero and mixed-zero count as measurements identically "
        "(countability, not score value — the frozen mapping owns the value)"
    )
    assert v3.evidence_state == v4.evidence_state
    assert v3.measured_zero_disclosures, "F3: disclosure always emitted"


def test_measured_zero_neutral_disclosed_and_historical_gap() -> None:
    g3 = _run("G3")
    static_view = compute_profile_view(g3, PROFILE_REGISTRY["static"])
    assert static_view.measured_zero_disclosures
    joined = " ".join(static_view.measured_zero_disclosures)
    assert "NOT counted" in joined
    excluded_names = {name for name, _ in static_view.excluded_signals}
    assert "grad_weight_ratio" in excluded_names
    historical_view = compute_profile_view(g3, PROFILE_REGISTRY["historical"])
    mismatch = [gap for gap in historical_view.gaps if "class mismatch" in gap]
    assert mismatch, "INV-WSC-5: measured_zero under historical names the mismatch"


def test_historical_never_decision_grade_even_with_full_coverage() -> None:
    g1 = _run("G1")
    view = compute_profile_view(g1, PROFILE_REGISTRY["historical"])
    assert view.coverage == pytest.approx(1.0), "G1 loss+isoFLOP are measured"
    assert view.evidence_state == "full_coverage"
    assert view.decision_grade is False, "INV-WSC-8: historical caps at diagnostic-only"


def test_paired_without_record_refuses_and_caps_kind() -> None:
    g1 = _run("G1")
    view = compute_profile_view(g1, PROFILE_REGISTRY["paired"])
    assert any("requires an intervention record" in gap for gap in view.gaps)
    assert view.composite_kind == "prior_mixed_expectation"
    assert view.decision_grade is False


def test_paired_with_chain_complete_record() -> None:
    g1 = _run("G1")
    view = compute_profile_view(
        g1, PROFILE_REGISTRY["paired"], intervention_record=_record()
    )
    assert not any("requires an intervention record" in gap for gap in view.gaps)
    assert view.coverage == pytest.approx(1.0)
    assert view.decision_grade is True
    assert view.composite_kind == "measured"


def test_paired_incomplete_record_gaps() -> None:
    g1 = _run("G1")
    view = compute_profile_view(
        g1,
        PROFILE_REGISTRY["paired"],
        intervention_record=_record(post_measurements={"behavioral_pass": 1}),
    )
    assert any("chain-complete" in gap for gap in view.gaps)
    assert view.decision_grade is False


def test_out_of_profile_evidence_named_with_class_and_mechanism() -> None:
    g1 = _run("G1")
    g1.metadata["probe_evidence"] = {
        "probe_evidence:grad_weight_ratio": {
            "evidence_class": "C3",
            "mechanism": "pytorch_backward",
        }
    }
    view = compute_profile_view(g1, PROFILE_REGISTRY["static"])
    assert view.out_of_profile_evidence, "established C3 under static must be named"
    block = view.out_of_profile_evidence[0]
    assert block.startswith("out_of_profile: R-04 grad_weight_ratio")
    assert "C3" in block and "pytorch_backward" in block
    rendered = profile_gap_messages(view)
    joined = "\n".join(rendered)
    for triad in ("evidence:", "cause:", "action:"):
        assert triad in joined, f"INV-WSC-10: honest-refusal triad missing {triad}"
    assert "Exit:" not in joined, "INV-WSC-10: exit codes belong to the CLI adapter"


def test_class_not_established_is_advisory_not_veto() -> None:
    g2 = _run("G2")
    view = compute_profile_view(g2, PROFILE_REGISTRY["static"])
    assert "effective_rank" in view.in_scope_signals
    assert view.coverage > 0.0, "INV-WSC-5/OQ-1: missing class must not veto coverage"
    advisory = [gap for gap in view.gaps if "not_established" in gap]
    assert advisory, "advisory gap must name the missing class"


def test_view_to_dict_is_json_serializable_and_exact() -> None:
    g1 = _run("G1")
    view = compute_profile_view(g1, PROFILE_REGISTRY["static"])
    payload = view.to_dict()
    assert set(payload) == {f.name for f in dataclasses.fields(view)}
    json.dumps(payload)
