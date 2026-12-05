"""WS-C W2 orchestrator wiring tests: additive kwargs, legacy path byte-pure."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

from model_headroom.analysis.intervention_record import InterventionRecord
from model_headroom.analysis.orchestrator import run_analysis
from model_headroom.reporting.json_report import generate_json_report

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

VIEW_KEYS = {
    "profile",
    "in_scope_signals",
    "excluded_signals",
    "measured_weight",
    "total_in_scope_weight",
    "coverage",
    "measured_score",
    "lower_bound",
    "upper_bound",
    "composite",
    "composite_kind",
    "evidence_state",
    "decision_grade",
    "measured_zero_disclosures",
    "out_of_profile_evidence",
    "gaps",
    "diagnostics",
}

FROZEN_FIELDS = (
    "overall_headroom_score",
    "recommendations",
    "decision_grade",
    "coverage_metrics",
)


def _kwargs(name: str) -> dict[str, Any]:
    return gen.build_fixture_kwargs(name)


def _record() -> InterventionRecord:
    return InterventionRecord(
        intervention_id="wsc-w2",
        intervention_type="lora",
        checkpoint_hash="sha256:test",
        architecture="moe",
        runtime_versions={},
        affected_parameters=[],
        baseline_measurements={"grad_weight_ratio_mean": 0.2},
        post_measurements={"grad_weight_ratio_mean": 0.05},
    )


@pytest.mark.parametrize("name", tuple(gen.FIXTURE_FILENAMES))
def test_default_path_has_no_profile_stamps(name: str) -> None:
    report = run_analysis(**_kwargs(name))
    assert "measurement_profile" not in report.metadata
    assert "profile_view" not in report.metadata


def test_measured_zero_disclosure_on_default_path() -> None:
    g3 = run_analysis(**_kwargs("G3"))
    disclosures = g3.metadata.get("measured_zero_disclosures")
    assert isinstance(disclosures, list) and disclosures
    joined = "\n".join(disclosures)
    assert "R-04 grad_weight_ratio" in joined
    assert "neutral prior" in joined
    assert "--profile optimization" in joined
    g4 = run_analysis(**_kwargs("G4"))
    g4_lines = g4.metadata.get("measured_zero_disclosures")
    assert isinstance(g4_lines, list) and g4_lines
    assert "1 of 4" in g4_lines[0], "mixed case names the layer count"
    g6 = run_analysis(**_kwargs("G6"))
    assert "measured_zero_disclosures" not in g6.metadata
    g4_wire = generate_json_report(g4)
    assert "measured_zero_disclosures" in g4_wire


def test_unknown_profile_fails_fast() -> None:
    with pytest.raises(ValueError, match="unknown measurement profile"):
        run_analysis(**_kwargs("G1"), profile="quantum")  # type: ignore[arg-type]


@pytest.mark.parametrize("name", tuple(gen.FIXTURE_FILENAMES))
def test_profile_run_keeps_frozen_fields_identical(name: str) -> None:
    base = run_analysis(**_kwargs(name))
    for profile in ("static", "activity", "optimization", "paired", "historical"):
        viewed = run_analysis(**_kwargs(name), profile=profile)  # type: ignore[arg-type]
        for field in FROZEN_FIELDS:
            assert getattr(viewed, field) == getattr(base, field), (
                f"{name} under {profile} moved frozen field {field}"
            )
        assert viewed.metadata["measurement_profile"] == profile
        view = viewed.metadata["profile_view"]
        assert isinstance(view, dict)
        assert set(view) == VIEW_KEYS
        assert view["profile"] == profile


def test_paired_without_record_refusal_and_static_with_record_note() -> None:
    paired = run_analysis(**_kwargs("G1"), profile="paired")  # type: ignore[arg-type]
    view = paired.metadata["profile_view"]
    assert isinstance(view, dict)
    assert any("requires an intervention record" in gap for gap in view["gaps"])
    assert view["composite_kind"] == "prior_mixed_expectation"
    static_with_record = run_analysis(
        **_kwargs("G1"),
        profile="static",
        intervention_record=_record(),  # type: ignore[arg-type]
    )
    static_view = static_with_record.metadata["profile_view"]
    assert isinstance(static_view, dict)
    assert any("does not consume it" in gap for gap in static_view["gaps"])
    paired_with_record = run_analysis(
        **_kwargs("G1"),
        profile="paired",
        intervention_record=_record(),  # type: ignore[arg-type]
    )
    paired_view = paired_with_record.metadata["profile_view"]
    assert isinstance(paired_view, dict)
    assert not any("does not consume it" in gap for gap in paired_view["gaps"])
