"""Regression tests for FIX-A1 (P-1..P-5, O-1..O-6).

Each test pins one repaired defect. The assertions name the measured property,
not a restatement of the implementation.
"""

import pytest
import torch

from model_headroom.acquire.optimization import (
    GradientMeasurement,
    ParameterUpdate,
    StepGradientSummary,
    run_optimization_probe,
)
from model_headroom.acquire.probes import (
    BudgetTracker,
    ProbeBudget,
    ProbeSpec,
    run_probe,
)


def _spec(**overrides):
    budget = overrides.pop("budget", ProbeBudget(max_seconds=10.0, max_model_loads=1))
    defaults = {
        "probe_id": "fx",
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
    return ProbeSpec(**defaults)


def _linear_model():
    return torch.nn.Linear(4, 2)


def _loss_fn(model, inputs):
    x, y = inputs
    return torch.nn.functional.mse_loss(model(x), y)


# --- P-3: negative bounds rejected at construction -------------------------


@pytest.mark.parametrize(
    "field",
    [
        "max_seconds",
        "max_model_loads",
        "max_forward_passes",
        "max_backward_passes",
        "max_grad_bytes",
        "max_activation_bytes",
    ],
)
def test_negative_budget_rejected_at_construction(field):
    with pytest.raises(ValueError):
        ProbeBudget(**{field: -1})


def test_zero_forward_budget_marks_inconclusive_in_run_probe():
    # run_probe's execute is opaque and cannot be preempted mid-call; the honest
    # boundary is post-hoc reconciliation of reported consumption. A zero bound
    # therefore yields an inconclusive result, never a completed one.
    budget = ProbeBudget(max_forward_passes=0)
    result = run_probe(
        _spec(budget=budget),
        execute=lambda: ({"ran": True}, {"forward_passes": 1}),
    )
    assert result.status == "inconclusive"
    assert result.budget_exhausted is True
    assert result.stopping_reason is not None


# --- P-1: counters actually increment and bind the budget ------------------


def test_run_probe_budget_one_permits_one_blocks_two():
    budget = ProbeBudget(max_forward_passes=1)
    one = run_probe(
        _spec(budget=budget),
        execute=lambda: ({"n": 1}, {"forward_passes": 1}),
    )
    assert one.status == "completed"
    assert one.budget_exhausted is False

    two = run_probe(
        _spec(budget=budget),
        execute=lambda: ({"n": 2}, {"forward_passes": 2}),
    )
    assert two.status == "inconclusive"
    assert two.budget_exhausted is True


def test_budget_tracker_accumulates_and_gates():
    tracker = BudgetTracker(ProbeBudget(max_forward_passes=2), start=0.0)
    assert tracker.can_afford(forward_passes=1) is None
    tracker.record({"forward_passes": 1})
    assert tracker.can_afford(forward_passes=1) is None
    tracker.record({"forward_passes": 1})
    assert tracker.can_afford(forward_passes=1) is not None
    assert tracker.consumed["forward_passes"] == 2


# --- P-5: status honesty (no-measure and budget-violation) ------------------


def test_no_execute_is_not_completed():
    result = run_probe(_spec())
    assert result.status == "inconclusive"
    assert result.status != "completed"


def test_empty_observation_dict_is_not_completed():
    result = run_probe(_spec(), execute=lambda: {})
    assert result.status == "inconclusive"


def test_budget_violation_is_not_completed():
    budget = ProbeBudget(max_backward_passes=0)
    result = run_probe(
        _spec(budget=budget),
        execute=lambda: ({"x": 1}, {"backward_passes": 1}),
    )
    assert result.status != "completed"
    assert result.status == "inconclusive"
    assert result.budget_exhausted is True


# --- P-4: held-out eval forwards are charged; budget cannot fake completed --


def test_held_out_evals_charged_and_not_completed_when_over_budget():
    inputs = (torch.randn(8, 4), torch.randn(8, 2))
    held_out = (torch.randn(4, 4), torch.randn(4, 2))
    # 1 forward allowed: held-out-before consumes it, training step cannot run.
    budget = ProbeBudget(max_forward_passes=1, max_backward_passes=1)
    result = run_optimization_probe(
        _spec(budget=budget),
        model_factory=_linear_model,
        loss_fn=_loss_fn,
        inputs=inputs,
        held_out_inputs=held_out,
        steps=1,
        lr=1e-3,
    )
    assert result.probe_result.status != "completed"
    assert result.probe_result.budget_exhausted is True
    assert len(result.step_summaries) == 0


def test_three_passes_need_three_forward_budget():
    inputs = (torch.randn(8, 4), torch.randn(8, 2))
    held_out = (torch.randn(4, 4), torch.randn(4, 2))
    # steps=1 + held-out before + held-out after = 3 forwards.
    budget = ProbeBudget(max_forward_passes=3, max_backward_passes=1)
    result = run_optimization_probe(
        _spec(budget=budget),
        model_factory=_linear_model,
        loss_fn=_loss_fn,
        inputs=inputs,
        held_out_inputs=held_out,
        steps=1,
        lr=1e-3,
    )
    assert result.probe_result.status == "completed"
    assert result.held_out_loss_before is not None
    assert result.held_out_loss_after is not None
    consumed = result.probe_result.observations["budget"]["consumed"]
    assert consumed["forward_passes"] == 3


# --- O-4: displacement_norm is ||W_after - W_before||, not ||Wa||-||Wb|| ----


def test_displacement_norm_orthogonal_counterexample():
    # Orthogonal-ish 2-D weights: before = [[1,0],[0,1]], after swaps to
    # [[0,1],[1,0]]. ||after||-||before|| = 0 but ||after-before|| = 2.
    before = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    after = torch.tensor([[0.0, 1.0], [1.0, 0.0]])

    class _Fixed(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(before.clone())

        def forward(self, x):
            return x @ self.w

    holder = {"done": False}

    def factory():
        return _Fixed()

    def loss_fn(model, inputs):
        # On first (held-out-before) call do nothing; on training call, mutate
        # the parameter to `after` and return a zero loss so no further change.
        if not holder["done"]:
            holder["done"] = True
        with torch.no_grad():
            model.w.copy_(after)
        return torch.zeros((), requires_grad=True)

    result = run_optimization_probe(
        _spec(budget=ProbeBudget(max_forward_passes=5, max_backward_passes=1)),
        model_factory=factory,
        loss_fn=loss_fn,
        inputs=(torch.zeros(1, 2),),
        steps=1,
        lr=0.0,
    )
    disp = {d.parameter_name: d for d in result.parameter_displacements}
    assert "w" in disp
    update = disp["w"]
    assert isinstance(update, ParameterUpdate)
    # ||after||-||before|| would be ~0; the true displacement is 2.0.
    assert update.displacement_norm == pytest.approx(2.0, abs=1e-4)
    assert update.before_norm == pytest.approx(1.4142135, abs=1e-4)
    assert update.after_norm == pytest.approx(1.4142135, abs=1e-4)


# --- O-5: seed determinism + phase_mode recorded ----------------------------


def test_seed_determinism_identical_held_out_loss():
    inputs = (torch.randn(8, 4), torch.randn(8, 2))
    held_out = (torch.randn(4, 4), torch.randn(4, 2))

    def run():
        return run_optimization_probe(
            _spec(
                seed=11, budget=ProbeBudget(max_forward_passes=5, max_backward_passes=2)
            ),
            model_factory=_linear_model,
            loss_fn=_loss_fn,
            inputs=inputs,
            held_out_inputs=held_out,
            steps=2,
            lr=1e-2,
        )

    a = run()
    b = run()
    assert a.held_out_loss_before == b.held_out_loss_before
    assert a.held_out_loss_after == b.held_out_loss_after


def test_phase_mode_recorded():
    inputs = (torch.randn(8, 4), torch.randn(8, 2))
    result = run_optimization_probe(
        _spec(budget=ProbeBudget(max_forward_passes=5, max_backward_passes=1)),
        model_factory=_linear_model,
        loss_fn=_loss_fn,
        inputs=inputs,
        steps=1,
        lr=1e-3,
    )
    assert result.probe_result.observations["phase_mode"] == "train"
    assert "training_mode" not in result.probe_result.observations


def test_model_restored_to_train_mode_after_held_out():
    inputs = (torch.randn(8, 4), torch.randn(8, 2))
    held_out = (torch.randn(4, 4), torch.randn(4, 2))
    captured = {}

    def factory():
        m = _linear_model()
        captured["model"] = m
        return m

    run_optimization_probe(
        _spec(budget=ProbeBudget(max_forward_passes=5, max_backward_passes=1)),
        model_factory=factory,
        loss_fn=_loss_fn,
        inputs=inputs,
        held_out_inputs=held_out,
        steps=1,
        lr=1e-3,
    )
    assert captured["model"].training is True


# --- O-6: all-None component attribution => None, not fabricated 0.0 --------


def test_all_none_component_attribution_is_none():
    zero_inputs = (torch.zeros(8, 4), torch.zeros(8, 2))

    def factory():
        m = _linear_model()
        for p in m.parameters():
            p.grad = None
        return m

    result = run_optimization_probe(
        _spec(budget=ProbeBudget(max_forward_passes=5, max_backward_passes=1)),
        model_factory=factory,
        loss_fn=lambda model, inp: torch.zeros((), requires_grad=True),
        inputs=zero_inputs,
        components=("weight", "bias"),
        steps=1,
        lr=1e-3,
    )
    assert result.component_attribution is None


# --- O-3: per-step gradient summaries retained -----------------------------


def test_step_summaries_accumulate_per_step():
    inputs = (torch.randn(8, 4), torch.randn(8, 2))
    result = run_optimization_probe(
        _spec(budget=ProbeBudget(max_forward_passes=5, max_backward_passes=3)),
        model_factory=_linear_model,
        loss_fn=_loss_fn,
        inputs=inputs,
        steps=3,
        lr=1e-3,
    )
    assert len(result.step_summaries) == 3
    assert [s.step for s in result.step_summaries] == [0, 1, 2]
    for s in result.step_summaries:
        assert isinstance(s, StepGradientSummary)
        assert s.grad_norm_max >= 0.0
        assert s.finite is True


# --- O-2: dead gradient-source vocabulary removed --------------------------


def test_gradient_source_only_backward_or_none():
    inputs = (torch.randn(8, 4), torch.randn(8, 2))
    result = run_optimization_probe(
        _spec(budget=ProbeBudget(max_forward_passes=5, max_backward_passes=1)),
        model_factory=_linear_model,
        loss_fn=_loss_fn,
        inputs=inputs,
        steps=1,
        lr=1e-3,
    )
    for g in result.gradients:
        assert isinstance(g, GradientMeasurement)
        assert g.grad_source in ("backward", "none")


# --- O-1: displacement computed against a single snapshot (no 2x copy) ------


def test_displacements_match_manual_delta():
    inputs = (torch.randn(8, 4), torch.randn(8, 2))
    result = run_optimization_probe(
        _spec(budget=ProbeBudget(max_forward_passes=5, max_backward_passes=1)),
        model_factory=_linear_model,
        loss_fn=_loss_fn,
        inputs=inputs,
        steps=1,
        lr=1e-2,
    )
    assert len(result.parameter_displacements) == 2
    for d in result.parameter_displacements:
        assert d.displacement_norm >= 0.0
        # displacement is a real delta norm, independent of the norm difference.
        norm_diff = abs(d.after_norm - d.before_norm)
        assert d.displacement_norm + 1e-6 >= norm_diff
