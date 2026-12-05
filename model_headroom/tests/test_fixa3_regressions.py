"""FIX-A3 regression tests: paired-diagnostic decision integrity.

Each test maps to one verified defect (D-1..D-8) and fails on the pre-fix code.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING

import pytest

from model_headroom.analysis.intervention_record import InterventionRecord
from model_headroom.paired.compare import ComparisonError, compare_documents
from model_headroom.paired.decision import evaluate_strategy
from model_headroom.paired.schema import LayerMeasurement, MeasurementDocument

if TYPE_CHECKING:
    from model_headroom.paired.compare import ComparisonReport


def _record(
    baseline: dict[str, float],
    post: dict[str, float],
    *,
    memory_budget_gb: float | None = 0.5,
) -> InterventionRecord:
    return InterventionRecord(
        intervention_id="irec-a3",
        intervention_type="continuous_parameters_frozen_codes",
        checkpoint_hash="c" * 16,
        architecture="bert-base",
        runtime_versions={"torch": "2.0"},
        affected_parameters=["encoder.layer0.q_proj.weight"],
        memory_budget_gb=memory_budget_gb,
        baseline_measurements=baseline,
        post_measurements=post,
    )


def _layer(name: str, *, cosine: float = 0.9) -> LayerMeasurement:
    return LayerMeasurement(
        layer_name=name,
        layer_index=0,
        family="attention",
        output_cosine=cosine,
        normalized_reconstruction_error=0.1,
        output_norm_ratio=1.0,
        status="measured",
    )


def _document(
    model_id: str,
    role: str,
    *,
    fingerprint: str | None,
    checkpoint_hash: str | None,
) -> MeasurementDocument:
    return MeasurementDocument(
        model_id=model_id,
        checkpoint_hash=checkpoint_hash,
        role=role,  # type: ignore[arg-type]
        input_fingerprint=fingerprint,
        layers=(_layer("encoder.layer0"),),
    )


class TestD1MixedUnitOrdering:
    """D-1: verdict must not be an artifact of heterogeneous unit magnitudes."""

    def test_grad_norm_dominated_ordering_does_not_flip_the_verdict(self) -> None:
        # grad_norm (L2 scale ~1e3) improves; loss (nats ~1) regresses.
        # Pre-fix: unweighted mean is dominated by grad_norm => SUPPORTED.
        # Post-fix: one required key regresses beyond epsilon => not SUPPORTED.
        record = _record(
            {"gradients.grad_norm": 1000.0, "loss": 1.0},
            {"gradients.grad_norm": 900.0, "loss": 1.5},
        )
        evidence = evaluate_strategy(
            record,
            held_out_keys=["gradients.grad_norm", "loss"],
            coverage=0.9,
        )
        assert evidence.verdict != "SUPPORTED"

    def test_loss_dominated_ordering_does_not_flip_the_verdict(self) -> None:
        # Same qualitative situation, magnitudes swapped: loss-scale key improves,
        # grad_norm-scale key regresses. Pre-fix mean flips sign with units.
        record = _record(
            {"gradients.grad_norm": 1.0, "loss": 1000.0},
            {"gradients.grad_norm": 1.5, "loss": 900.0},
        )
        evidence = evaluate_strategy(
            record,
            held_out_keys=["gradients.grad_norm", "loss"],
            coverage=0.9,
        )
        assert evidence.verdict != "SUPPORTED"

    def test_every_key_improving_beyond_epsilon_is_supported(self) -> None:
        record = _record(
            {"gradients.grad_norm": 1000.0, "loss": 1.0},
            {"gradients.grad_norm": 900.0, "loss": 0.5},
        )
        evidence = evaluate_strategy(
            record,
            held_out_keys=["gradients.grad_norm", "loss"],
            coverage=0.9,
        )
        assert evidence.verdict == "SUPPORTED"

    def test_per_key_ratios_are_reported(self) -> None:
        record = _record({"loss": 1.0}, {"loss": 0.5})
        evidence = evaluate_strategy(record, held_out_keys=["loss"], coverage=0.9)
        assert evidence.per_key_deltas is not None
        assert "loss" in dict(evidence.per_key_deltas)


class TestD3EpsilonBand:
    """D-3: float noise must not produce SUPPORTED; exact zero stays INCONCLUSIVE."""

    @pytest.mark.parametrize("delta", [1e-15, -1e-15])
    def test_float_noise_delta_is_inconclusive(self, delta: float) -> None:
        record = _record({"loss": 1.0}, {"loss": 1.0 + delta})
        evidence = evaluate_strategy(record, held_out_keys=["loss"], coverage=0.9)
        assert evidence.verdict == "INCONCLUSIVE"

    def test_exact_zero_is_inconclusive(self) -> None:
        record = _record({"loss": 1.0}, {"loss": 1.0})
        evidence = evaluate_strategy(record, held_out_keys=["loss"], coverage=0.9)
        assert evidence.verdict == "INCONCLUSIVE"

    def test_real_improvement_beyond_epsilon_is_supported(self) -> None:
        record = _record({"loss": 1.0}, {"loss": 0.5})
        evidence = evaluate_strategy(record, held_out_keys=["loss"], coverage=0.9)
        assert evidence.verdict == "SUPPORTED"

    def test_epsilon_constants_are_declared(self) -> None:
        from model_headroom.paired.decision import ABS_TOL, REL_TOL

        assert ABS_TOL == 1e-12
        assert REL_TOL == 1e-9


class TestD2DirectionRegistry:
    """D-2: a reward key under the default direction must not be silently inverted."""

    def test_reward_key_under_default_direction_is_not_silently_lower_is_better(
        self,
    ) -> None:
        # reward improves when it goes UP. Pre-fix default lower_is_better
        # calls an increase a regression => REFUTED.
        record = _record({"reward": 1.0}, {"reward": 1.3})
        evidence = evaluate_strategy(record, held_out_keys=["reward"], coverage=0.9)
        assert evidence.verdict == "SUPPORTED"

    def test_unknown_direction_key_is_inconclusive_with_reason(self) -> None:
        record = _record({"mystery_metric": 1.0}, {"mystery_metric": 0.5})
        evidence = evaluate_strategy(
            record, held_out_keys=["mystery_metric"], coverage=0.9
        )
        assert evidence.verdict == "INCONCLUSIVE"
        assert "direction unknown" in evidence.verdict_reason

    def test_explicit_caller_direction_wins_and_is_recorded(self) -> None:
        record = _record({"loss": 1.0}, {"loss": 1.3})
        evidence = evaluate_strategy(
            record,
            held_out_keys=["loss"],
            coverage=0.9,
            metric_direction="higher_is_better",
        )
        assert evidence.verdict == "SUPPORTED"
        assert evidence.metric_direction == "higher_is_better"
        assert evidence.direction_source == "caller"


class TestD5SymmetricGates:
    """D-5: REFUTED must face the same coverage gate as SUPPORTED."""

    def test_regression_with_unknown_coverage_is_inconclusive(self) -> None:
        record = _record({"loss": 1.0}, {"loss": 1.3})
        evidence = evaluate_strategy(record, held_out_keys=["loss"], coverage=None)
        assert evidence.verdict == "INCONCLUSIVE"

    def test_regression_below_coverage_threshold_is_inconclusive(self) -> None:
        record = _record({"loss": 1.0}, {"loss": 1.3})
        evidence = evaluate_strategy(record, held_out_keys=["loss"], coverage=0.5)
        assert evidence.verdict == "INCONCLUSIVE"

    def test_regression_with_full_coverage_is_refuted(self) -> None:
        record = _record({"loss": 1.0}, {"loss": 1.3})
        evidence = evaluate_strategy(record, held_out_keys=["loss"], coverage=0.9)
        assert evidence.verdict == "REFUTED"


class TestD6CoverageGapNotUncertainty:
    """D-6: coverage is not statistical uncertainty."""

    def test_coverage_gap_replaces_uncertainty(self) -> None:
        record = _record({"loss": 1.0}, {"loss": 0.5})
        evidence = evaluate_strategy(record, held_out_keys=["loss"], coverage=0.9)
        assert evidence.coverage_gap == pytest.approx(0.1)
        assert evidence.uncertainty is None
        assert any("uncertainty" in note for note in evidence.deprecations)

    def test_uncertainty_key_is_deprecated_but_present(self) -> None:
        record = _record({"loss": 1.0}, {"loss": 0.5})
        evidence = evaluate_strategy(record, held_out_keys=["loss"], coverage=0.9)
        assert any("uncertainty" in note for note in evidence.deprecations)


class TestD7DeclaredBudgetNotOverhead:
    """D-7: a declared budget must never be labeled measured overhead."""

    def test_declared_budget_is_labeled_declared(self) -> None:
        record = _record({"loss": 1.0}, {"loss": 0.5})
        evidence = evaluate_strategy(record, held_out_keys=["loss"], coverage=0.9)
        assert evidence.declared_memory_budget_gb == 0.5
        assert evidence.measured_overhead_gb is None

    def test_memory_overhead_key_is_deprecated(self) -> None:
        record = _record({"loss": 1.0}, {"loss": 0.5})
        evidence = evaluate_strategy(record, held_out_keys=["loss"], coverage=0.9)
        assert any("memory_overhead_gb" in note for note in evidence.deprecations)


class TestD8DecisionGradeProvenance:
    """D-8: incomplete provenance is a block, not a footnote."""

    def test_none_fingerprints_block_decision_grade_comparison(self) -> None:
        reference = _document(
            "ref", "reference", fingerprint=None, checkpoint_hash=None
        )
        candidate = _document(
            "cand", "compressed", fingerprint=None, checkpoint_hash=None
        )
        report = compare_documents(reference, candidate)
        assert report.input_fingerprint_match is None
        assert report.decision_grade is False

    def test_checkpoint_mismatch_raises(self) -> None:
        reference = _document(
            "ref", "reference", fingerprint="fp", checkpoint_hash="a" * 16
        )
        candidate = _document(
            "cand", "compressed", fingerprint="fp", checkpoint_hash="b" * 16
        )
        with pytest.raises(ComparisonError) as excinfo:
            compare_documents(reference, candidate)
        assert "checkpoint mismatch" in str(excinfo.value)

    def test_matching_provenance_is_decision_grade(self) -> None:
        reference = _document(
            "ref", "reference", fingerprint="fp", checkpoint_hash="a" * 16
        )
        candidate = _document(
            "cand", "compressed", fingerprint="fp", checkpoint_hash="a" * 16
        )
        report = compare_documents(reference, candidate)
        assert report.input_fingerprint_match is True
        assert report.decision_grade is True

    def test_unknown_fingerprint_is_a_blocking_warning(self) -> None:
        reference = _document(
            "ref", "reference", fingerprint="fp", checkpoint_hash="a" * 16
        )
        candidate = _document(
            "cand", "compressed", fingerprint=None, checkpoint_hash="a" * 16
        )
        report = compare_documents(reference, candidate)
        assert report.input_fingerprint_match is None
        assert report.decision_grade is False
        assert any("decision-grade" in warning for warning in report.warnings)


class TestFrozenContractsPreserved:
    def test_strategy_evidence_is_still_frozen(self) -> None:
        record = _record({"loss": 1.0}, {"loss": 0.5})
        evidence = evaluate_strategy(record, held_out_keys=["loss"], coverage=0.9)
        with pytest.raises(dataclasses.FrozenInstanceError):
            evidence.verdict = "REFUTED"  # type: ignore[misc]

    def test_comparison_report_is_still_frozen(self) -> None:
        reference = _document(
            "ref", "reference", fingerprint="fp", checkpoint_hash="a" * 16
        )
        candidate = _document(
            "cand", "compressed", fingerprint="fp", checkpoint_hash="a" * 16
        )
        report: ComparisonReport = compare_documents(reference, candidate)
        with pytest.raises(dataclasses.FrozenInstanceError):
            report.coverage = 0.0  # type: ignore[misc]
