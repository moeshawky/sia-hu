"""FIX-A4 regression tests: the diff-audit polish wave (F1, F2, F4, F9, F10, F12).

Each test pins one repaired defect and fails on the pre-fix tree (976015d).
Assertions name the measured property, not a restatement of the implementation.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import pytest
import torch

from model_headroom.acquire.optimization import run_optimization_probe
from model_headroom.acquire.probes import ProbeBudget, ProbeSpec, run_probe
from model_headroom.analysis.intervention_record import InterventionRecord
from model_headroom.models.loader import (
    load_gradient_provenance_diagnostic,
    load_gradient_provenance_from_json,
    load_weight_pairs_diagnostic,
    load_weight_pairs_from_json,
)
from model_headroom.paired.decision import evaluate_strategy
from model_headroom.signals.gradient_coherence import compute_gradient_coherence

if TYPE_CHECKING:
    from pathlib import Path

WEIGHT = [[1.0, 0.0], [0.0, 1.0]]


def _pairs_file(tmp_path: Path, name: str, status: object) -> str:
    path = tmp_path / name
    path.write_text(
        json.dumps(
            {
                "pairs": [
                    {
                        "gradient": WEIGHT,
                        "weight": WEIGHT,
                        "layer_name": "layer_0_q",
                        "gradient_status": status,
                    }
                ]
            }
        )
    )
    return str(path)


class TestF1MisTypedGradientStatus:
    """F1: a mis-typed gradient_status is an unknown value, never a TypeError."""

    @pytest.mark.parametrize(
        ("name", "status"),
        [
            ("list.json", ["captured"]),
            ("dict.json", {"status": "captured"}),
            ("int.json", 7),
        ],
    )
    def test_mis_typed_value_loads_as_none_without_crash(
        self, tmp_path: Path, name: str, status: object
    ) -> None:
        path = _pairs_file(tmp_path, name, status)
        outcome = load_weight_pairs_diagnostic(path)
        assert outcome.error is None
        pair = outcome.data[0]
        assert pair.gradient_status is None
        assert load_weight_pairs_from_json(path) is not None

    def test_valid_string_is_carried(self, tmp_path: Path) -> None:
        path = _pairs_file(tmp_path, "ok.json", "captured")
        outcome = load_weight_pairs_diagnostic(path)
        assert outcome.data[0].gradient_status == "captured"

    def test_garbage_string_never_laundered_into_known_state(
        self, tmp_path: Path
    ) -> None:
        path = _pairs_file(tmp_path, "garbage.json", "definitely_captured")
        pair = load_weight_pairs_diagnostic(path).data[0]
        assert pair.gradient_status is None

    def test_mis_typed_sampling_mode_same_defect_class(self, tmp_path: Path) -> None:
        path = tmp_path / "sm.json"
        path.write_text(
            json.dumps(
                {
                    "pairs": [
                        {
                            "gradient": WEIGHT,
                            "weight": WEIGHT,
                            "layer_name": "layer_0_q",
                            "sampling_mode": ["full_matrix"],
                        }
                    ]
                }
            )
        )
        outcome = load_weight_pairs_diagnostic(str(path))
        assert outcome.error is None
        assert outcome.data[0].sampling_mode is None


class TestF2RawGradientStatusVisible:
    """F2: the raw carrier value is stored, exactly as the type comment claims."""

    def test_pair_carries_truncated_raw_for_mis_typed_value(
        self, tmp_path: Path
    ) -> None:
        path = _pairs_file(tmp_path, "raw_list.json", ["captured"])
        pair = load_weight_pairs_diagnostic(path).data[0]
        assert pair.gradient_status is None
        assert pair.gradient_status_raw == "['captured']"

    def test_pair_carries_raw_for_unknown_string(self, tmp_path: Path) -> None:
        path = _pairs_file(tmp_path, "raw_str.json", "definitely_captured")
        pair = load_weight_pairs_diagnostic(path).data[0]
        assert pair.gradient_status_raw == "definitely_captured"

    def test_raw_is_truncated(self, tmp_path: Path) -> None:
        path = _pairs_file(tmp_path, "long.json", "x" * 200)
        pair = load_weight_pairs_diagnostic(path).data[0]
        assert pair.gradient_status_raw is not None
        assert len(pair.gradient_status_raw) == 120

    def test_absent_key_leaves_raw_none(self, tmp_path: Path) -> None:
        path = tmp_path / "no_key.json"
        path.write_text(
            json.dumps(
                {"pairs": [{"gradient": WEIGHT, "weight": WEIGHT, "layer_name": "l"}]}
            )
        )
        pair = load_weight_pairs_diagnostic(str(path)).data[0]
        assert pair.gradient_status is None
        assert pair.gradient_status_raw is None

    def test_known_value_carried_and_raw_none(self, tmp_path: Path) -> None:
        path = _pairs_file(tmp_path, "known.json", "not_captured")
        pair = load_weight_pairs_diagnostic(path).data[0]
        assert pair.gradient_status == "not_captured"
        assert pair.gradient_status_raw is None

    def test_provenance_fields_have_writers(self, tmp_path: Path) -> None:
        path = tmp_path / "prov.json"
        path.write_text(
            json.dumps(
                {
                    "provenance": {
                        "source_type": "measured",
                        "gradient_status": "captured",
                    }
                }
            )
        )
        prov = load_gradient_provenance_from_json(str(path))
        assert prov is not None
        assert prov.gradient_status == "captured"
        assert prov.gradient_status_raw is None
        diag = load_gradient_provenance_diagnostic(str(path))
        assert diag.error is None
        assert diag.data.gradient_status == "captured"

    def test_provenance_unknown_value_visible_downstream(self, tmp_path: Path) -> None:
        path = tmp_path / "prov_raw.json"
        path.write_text(
            json.dumps(
                {
                    "provenance": {
                        "source_type": "measured",
                        "gradient_status": {"how": "do_you_read_me"},
                    }
                }
            )
        )
        prov = load_gradient_provenance_from_json(str(path))
        assert prov is not None
        assert prov.gradient_status is None
        assert prov.gradient_status_raw == "{'how': 'do_you_read_me'}"
        diag = load_gradient_provenance_diagnostic(str(path))
        assert diag.data.gradient_status_raw == "{'how': 'do_you_read_me'}"


class TestF4CoherenceZeroArms:
    """F4: all-zero gradients are measured_zero; zero cosines never count as
    measured orthogonality inside a computed mean."""

    def test_all_zero_is_measured_zero_not_computed(self) -> None:
        rep = compute_gradient_coherence([torch.zeros(4, 4)] * 3)
        assert rep.signal_status == "measured_zero"
        assert rep.mean_cosine_similarity == 0.0
        assert rep.zero_norm_pairs_excluded == 3

    def test_all_zero_pair_arm(self) -> None:
        rep = compute_gradient_coherence([torch.zeros(4, 4), torch.zeros(4, 4)])
        assert rep.signal_status == "measured_zero"
        assert rep.zero_norm_pairs_excluded == 1

    def test_mixed_mean_excludes_zero_pairs_and_counts_them(self) -> None:
        a = torch.ones(4, 4)
        b = torch.ones(4, 4) * 2
        baseline = compute_gradient_coherence([a, b])
        mixed = compute_gradient_coherence([a, b, torch.zeros(4, 4)])
        assert baseline.signal_status == "computed"
        assert baseline.zero_norm_pairs_excluded == 0
        assert mixed.signal_status == "computed"
        assert mixed.mean_cosine_similarity == pytest.approx(
            baseline.mean_cosine_similarity
        )
        assert mixed.zero_norm_pairs_excluded == 2

    def test_no_defined_cosine_is_insufficient_not_zero_meaned(self) -> None:
        rep = compute_gradient_coherence([torch.ones(4, 4), torch.zeros(4, 4)])
        assert rep.signal_status == "insufficient_data"
        assert rep.error_message is not None
        assert "zero-norm" in rep.error_message
        assert rep.zero_norm_pairs_excluded == 1


class TestF9DeclaredOnlyByteBounds:
    """F9: the de-bunked docstring matches reality — byte bounds never gate."""

    def test_max_grad_bytes_zero_does_not_stop_execution(self) -> None:
        spec = ProbeSpec(
            probe_id="f9",
            question="q",
            hypothesis="h",
            target_model="m",
            target_revision=None,
            measurement="m",
            acquisition_mechanism="existing_artifact",
            input_data=None,
            input_provenance=None,
            experimental_control=None,
            intervention=None,
            seed=1,
            budget=ProbeBudget(max_grad_bytes=0),
            stopping_condition="never",
            expected_observations=None,
        )
        result = run_probe(spec, execute=lambda: ({"ran": True}, {"model_loads": 1}))
        assert result.status == "completed"
        assert result.budget_exhausted is False


def _spec(**overrides: object) -> ProbeSpec:
    budget = overrides.pop("budget", ProbeBudget(max_seconds=10.0, max_model_loads=1))
    defaults: dict[str, object] = {
        "probe_id": "fx4",
        "question": "q",
        "hypothesis": "h",
        "target_model": "m",
        "target_revision": None,
        "measurement": "m",
        "acquisition_mechanism": "pytorch_backward",
        "input_data": None,
        "input_provenance": None,
        "experimental_control": None,
        "intervention": None,
        "seed": 3,
        "budget": budget,
        "stopping_condition": "never",
        "expected_observations": None,
    }
    defaults.update(overrides)
    return ProbeSpec(**defaults)  # type: ignore[arg-type]


def _loss_fn(model: torch.nn.Module, inputs: tuple[torch.Tensor, ...]) -> torch.Tensor:
    x, y = inputs
    import torch.nn.functional as F

    assert isinstance(model, torch.nn.Linear)
    return F.mse_loss(model(x), y)


class TestF10PhaseModeObservation:
    """F10: the observation names the phase that produced it."""

    def test_held_out_phase_records_eval(self) -> None:
        result = run_optimization_probe(
            _spec(budget=ProbeBudget(max_forward_passes=5, max_backward_passes=1)),
            model_factory=lambda: torch.nn.Linear(4, 2),
            loss_fn=_loss_fn,
            inputs=(torch.randn(8, 4), torch.randn(8, 2)),
            held_out_inputs=(torch.randn(4, 4), torch.randn(4, 2)),
            steps=1,
            lr=1e-3,
        )
        obs = result.probe_result.observations
        assert obs["phase_mode"] == "eval"
        assert "training_mode" not in obs


def _record(baseline: dict[str, float], post: dict[str, float]) -> InterventionRecord:
    return InterventionRecord(
        intervention_id="irec-a4",
        intervention_type="continuous_parameters_frozen_codes",
        checkpoint_hash="c" * 16,
        architecture="bert-base",
        runtime_versions={"torch": "2.0"},
        affected_parameters=["encoder.layer0.q_proj.weight"],
        memory_budget_gb=0.5,
        baseline_measurements=baseline,
        post_measurements=post,
    )


class TestF12DirectionHonesty:
    """F12: metric_direction states the polarity that produced the verdict,
    and per_key_state carries the resolved direction per key."""

    def test_reward_up_registry_verdict_records_higher_is_better(self) -> None:
        evidence = evaluate_strategy(
            _record({"reward": 1.0}, {"reward": 1.3}),
            held_out_keys=["reward"],
            coverage=0.9,
        )
        assert evidence.verdict == "SUPPORTED"
        assert evidence.metric_direction == "higher_is_better"
        assert evidence.direction_source == "registry"
        assert evidence.per_key_state is not None
        key, oriented, direction, state = evidence.per_key_state[0]
        assert key == "reward"
        assert oriented > 0.0
        assert direction == "higher_is_better"
        assert state == "improved"

    def test_mixed_direction_supported_verdict_has_none_polarity(self) -> None:
        # loss down AND reward up: both improve under their own directions.
        evidence = evaluate_strategy(
            _record({"loss": 1.0, "reward": 1.0}, {"loss": 0.7, "reward": 1.3}),
            held_out_keys=["loss", "reward"],
            coverage=0.9,
        )
        assert evidence.verdict == "SUPPORTED"
        assert evidence.metric_direction is None
        assert evidence.per_key_state is not None
        by_key = {
            key: (direction, state)
            for key, _o, direction, state in evidence.per_key_state
        }
        assert by_key["loss"] == ("lower_is_better", "improved")
        assert by_key["reward"] == ("higher_is_better", "improved")

    def test_mixed_direction_refuted_verdict_has_none_polarity(self) -> None:
        # loss up and reward down: both regress; REFUTED despite no single polarity.
        evidence = evaluate_strategy(
            _record({"loss": 1.0, "reward": 1.0}, {"loss": 1.3, "reward": 0.7}),
            held_out_keys=["loss", "reward"],
            coverage=0.9,
        )
        assert evidence.verdict == "REFUTED"
        assert evidence.metric_direction is None
        assert evidence.per_key_state is not None
        by_key = {key: direction for key, _o, direction, _s in evidence.per_key_state}
        assert by_key["loss"] == "lower_is_better"
        assert by_key["reward"] == "higher_is_better"

    def test_unknown_direction_only_verdict_has_none_polarity(self) -> None:
        evidence = evaluate_strategy(
            _record({"mystery_metric": 1.0}, {"mystery_metric": 0.5}),
            held_out_keys=["mystery_metric"],
            coverage=0.9,
        )
        assert evidence.metric_direction is None
        assert evidence.per_key_state is None

    def test_caller_override_still_records_caller_source(self) -> None:
        evidence = evaluate_strategy(
            _record({"loss": 1.0}, {"loss": 1.3}),
            held_out_keys=["loss"],
            coverage=0.9,
            metric_direction="higher_is_better",
        )
        assert evidence.direction_source == "caller"
        assert evidence.metric_direction == "higher_is_better"
        assert evidence.per_key_state is not None
        assert evidence.per_key_state[0][2] == "higher_is_better"

    def test_per_key_deltas_keep_the_two_tuple_contract(self) -> None:
        evidence = evaluate_strategy(
            _record({"loss": 1.0}, {"loss": 0.5}),
            held_out_keys=["loss"],
            coverage=0.9,
        )
        assert evidence.per_key_deltas is not None
        assert "loss" in dict(evidence.per_key_deltas)

    def test_none_polarity_next_experiment_names_per_key_payload(self) -> None:
        from model_headroom.paired.decision import next_experiment_for

        evidence = evaluate_strategy(
            _record({"loss": 1.0, "reward": 1.0}, {"loss": 0.7, "reward": 1.3}),
            held_out_keys=["loss", "reward"],
            coverage=0.9,
        )
        text = next_experiment_for(evidence)
        assert "per_key_state" in text
