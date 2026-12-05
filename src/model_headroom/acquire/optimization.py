"""Optimization probes: bounded PyTorch experiments measuring gradients and
parameter updates on disposable experimental copies.

All mutation happens on copies constructed in memory; the source checkpoint is
never loaded or modified. Gradient presence alone does not prove that every
intended computational path contributed — this module reports what is actually
measured (grad_norm, grad_weight_ratio per parameter, component attribution)
and marks unattributed paths as unavailable.
"""

from __future__ import annotations

from dataclasses import dataclass
from time import monotonic
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from collections.abc import Callable

    import torch

from model_headroom.acquire.probes import (
    BudgetTracker,
    ProbeResult,
    ProbeSpec,
    ProbeStatus,
    _set_seed,
)

GradientSource = Literal["backward", "none"]


@dataclass(frozen=True)
class GradientMeasurement:
    """One parameter's gradient measurement from a backward pass."""

    parameter_name: str
    grad_norm: float | None
    weight_norm: float | None
    grad_weight_ratio: float | None
    grad_source: GradientSource
    finite: bool


@dataclass(frozen=True)
class ParameterUpdate:
    """One parameter's measured update across the optimization run.

    ``displacement_norm`` is the norm of the actual delta ``W_after - W_before``,
    which ``after_norm - before_norm`` does not equal in general.
    """

    parameter_name: str
    before_norm: float
    after_norm: float
    displacement_norm: float


@dataclass(frozen=True)
class StepGradientSummary:
    """Cheap per-step gradient summary retained across the run."""

    step: int
    grad_norm_sum: float
    grad_norm_max: float
    finite: bool


@dataclass(frozen=True)
class OptimizationProbeResult:
    """Outcome of one optimization probe."""

    probe_result: ProbeResult
    gradients: tuple[GradientMeasurement, ...]
    parameter_updates: tuple[
        tuple[str, float, float], ...
    ]  # (name, before_norm, after_norm)
    parameter_displacements: tuple[ParameterUpdate, ...]
    step_summaries: tuple[StepGradientSummary, ...]
    held_out_loss_before: float | None
    held_out_loss_after: float | None
    component_attribution: dict[str, float] | None
    gradient_presence_proven: bool


def _named_parameters(model: torch.nn.Module) -> dict[str, torch.nn.Parameter]:
    return dict(model.named_parameters())


def _snapshot_parameters(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    """Clone each parameter once; peak extra memory is one model, not two."""
    return {
        name: param.detach().clone() for name, param in _named_parameters(model).items()
    }


def _measure_gradients(model: torch.nn.Module) -> tuple[GradientMeasurement, ...]:
    import torch

    measurements: list[GradientMeasurement] = []
    for name, param in _named_parameters(model).items():
        if param.grad is None:
            measurements.append(
                GradientMeasurement(
                    parameter_name=name,
                    grad_norm=None,
                    weight_norm=float(param.detach().norm().item())
                    if param.detach().numel()
                    else 0.0,
                    grad_weight_ratio=None,
                    grad_source="none",
                    finite=bool(torch.isfinite(param.detach()).all().item()),
                )
            )
            continue
        grad = param.grad.detach()
        grad_norm = float(grad.norm().item())
        weight = param.detach()
        weight_norm = float(weight.norm().item())
        ratio = grad_norm / weight_norm if weight_norm > 0 else None
        measurements.append(
            GradientMeasurement(
                parameter_name=name,
                grad_norm=grad_norm,
                weight_norm=weight_norm,
                grad_weight_ratio=ratio,
                grad_source="backward",
                finite=bool(torch.isfinite(grad).all().item()),
            )
        )
    return tuple(measurements)


def _parameter_displacements(
    before: dict[str, torch.Tensor],
    model: torch.nn.Module,
) -> tuple[ParameterUpdate, ...]:
    """Stream per-parameter displacement from the live model against a snapshot."""
    updates: list[ParameterUpdate] = []
    for name, param in _named_parameters(model).items():
        snapshot = before.get(name)
        if snapshot is None:
            continue
        after = param.detach()
        delta = after - snapshot
        updates.append(
            ParameterUpdate(
                parameter_name=name,
                before_norm=float(snapshot.norm().item()),
                after_norm=float(after.norm().item()),
                displacement_norm=float(delta.norm().item()),
            )
        )
    return tuple(updates)


def _inconclusive(
    spec: ProbeSpec,
    reason: str,
    start: float,
    *,
    error: str | None = None,
) -> OptimizationProbeResult:
    probe_result = ProbeResult(
        probe_id=spec.probe_id,
        status="inconclusive",
        observations={},
        provenance=None,
        error_message=error if error is not None else reason,
        duration_seconds=monotonic() - start,
        budget_exhausted=True,
        stopping_reason=reason,
    )
    return OptimizationProbeResult(
        probe_result=probe_result,
        gradients=(),
        parameter_updates=(),
        parameter_displacements=(),
        step_summaries=(),
        held_out_loss_before=None,
        held_out_loss_after=None,
        component_attribution=None,
        gradient_presence_proven=False,
    )


def run_optimization_probe(
    spec: ProbeSpec,
    model_factory: Callable[[], torch.nn.Module],
    loss_fn: Callable[[torch.nn.Module, Any], torch.Tensor],
    inputs: Any,
    held_out_inputs: Any | None = None,
    components: tuple[str, ...] = (),
    steps: int = 1,
    lr: float = 1e-3,
) -> OptimizationProbeResult:
    """Run a bounded optimization probe on a disposable model copy.

    Parameters:
        spec: The probe contract (budget, seed, target revision, etc.).
        model_factory: Callable returning a fresh torch.nn.Module (the experimental copy).
        loss_fn: Callable(model, inputs) -> scalar loss tensor.
        inputs: Training inputs for the backward pass.
        held_out_inputs: Optional held-out inputs for before/after loss comparison.
        components: Parameter name prefixes for component attribution.
        steps: Requested optimization steps; the budget, not a silent clamp, bounds them.
        lr: Learning rate for the update step.

    The source model is never loaded. model_factory constructs the experimental
    copy in memory. Every load, forward, and backward is charged against the
    budget; a declared held-out eval that the budget cannot afford yields an
    inconclusive result, never ``completed``. ``completed`` requires at least one
    measured gradient and no violated bound.
    """
    import torch

    _set_seed(spec.seed)
    start = monotonic()
    tracker = BudgetTracker(spec.budget, start)

    load_stop = tracker.can_afford(model_loads=1)
    if load_stop is not None:
        return _inconclusive(spec, load_stop, start)

    model = model_factory()
    tracker.record({"model_loads": 1})
    before = _snapshot_parameters(model)

    held_out_loss_before = None
    held_out_loss_after = None
    # phase_mode records the mode of the most recent governed measurement
    # phase: "eval" once a held-out forward ran under model.eval(), "train"
    # while only training-loop forwards/backwards ran. It is a phase label,
    # not a claim about the model's mode at observation assembly.
    phase_mode = "train"
    if held_out_inputs is not None:
        fwd_stop = tracker.can_afford(forward_passes=1)
        if fwd_stop is not None:
            return _inconclusive(spec, fwd_stop, start)
        was_training = model.training
        model.eval()
        phase_mode = "eval"
        with torch.no_grad():
            held_out_loss_before = float(loss_fn(model, held_out_inputs).item())
        if was_training:
            model.train()
        tracker.record({"forward_passes": 1})

    optimizer = torch.optim.SGD(model.parameters(), lr=lr)
    gradients: tuple[GradientMeasurement, ...] = ()
    step_summaries: list[StepGradientSummary] = []
    stop_reason: str | None = None
    error: str | None = None
    status: ProbeStatus = "inconclusive"

    try:
        for step in range(steps):
            step_stop = tracker.can_afford(forward_passes=1, backward_passes=1)
            if step_stop is not None:
                stop_reason = step_stop
                break
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model, inputs)
            tracker.record({"forward_passes": 1})
            loss.backward()  # type: ignore[no-untyped-call]  # torch.Tensor.backward untyped in installed stubs; required for gradient measurement
            tracker.record({"backward_passes": 1})
            gradients = _measure_gradients(model)
            norms = [g.grad_norm for g in gradients if g.grad_norm is not None]
            step_summaries.append(
                StepGradientSummary(
                    step=step,
                    grad_norm_sum=float(sum(norms)),
                    grad_norm_max=float(max(norms)) if norms else 0.0,
                    finite=all(g.finite for g in gradients),
                )
            )
            optimizer.step()

        after_stop = tracker.can_afford(forward_passes=1)
        if held_out_inputs is not None and after_stop is None:
            was_training = model.training
            model.eval()
            phase_mode = "eval"
            with torch.no_grad():
                held_out_loss_after = float(loss_fn(model, held_out_inputs).item())
            if was_training:
                model.train()
            tracker.record({"forward_passes": 1})
        elif held_out_inputs is not None and after_stop is not None:
            stop_reason = after_stop
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        status = "failed"

    final_stop = tracker.check()
    if status != "failed":
        if final_stop is not None:
            stop_reason = final_stop
            status = "inconclusive"
        elif stop_reason is not None:
            status = "inconclusive"
        elif gradients and any(g.grad_norm is not None for g in gradients):
            status = "completed"
        else:
            status = "inconclusive"

    displacements = _parameter_displacements(before, model)
    updates = tuple(
        (d.parameter_name, d.before_norm, d.after_norm) for d in displacements
    )

    component_attribution: dict[str, float] | None = None
    if components and gradients:
        attribution: dict[str, float] = {}
        for comp in components:
            comp_grads = [g for g in gradients if g.parameter_name.startswith(comp)]
            norms = [g.grad_norm for g in comp_grads if g.grad_norm is not None]
            if norms:
                attribution[comp] = sum(norms) / len(norms)
        if attribution:
            component_attribution = attribution

    gradient_presence_proven = any(
        g.grad_norm is not None and g.grad_norm > 0 for g in gradients
    )

    probe_result = ProbeResult(
        probe_id=spec.probe_id,
        status=status,
        observations={
            "steps": len(step_summaries),
            "requested_steps": steps,
            "lr": lr,
            "parameter_count": len(_named_parameters(model)),
            "gradient_count": len(gradients),
            "gradients_with_presence": sum(
                1 for g in gradients if g.grad_norm is not None
            ),
            "phase_mode": phase_mode,
            "budget": {
                "limits": {
                    "max_seconds": spec.budget.max_seconds,
                    "max_model_loads": spec.budget.max_model_loads,
                    "max_forward_passes": spec.budget.max_forward_passes,
                    "max_backward_passes": spec.budget.max_backward_passes,
                    "max_grad_bytes": spec.budget.max_grad_bytes,
                    "max_activation_bytes": spec.budget.max_activation_bytes,
                },
                "consumed": tracker.consumed,
            },
        },
        provenance=None,
        error_message=error,
        duration_seconds=monotonic() - start,
        budget_exhausted=stop_reason is not None,
        stopping_reason=stop_reason,
    )

    return OptimizationProbeResult(
        probe_result=probe_result,
        gradients=gradients,
        parameter_updates=updates,
        parameter_displacements=displacements,
        step_summaries=tuple(step_summaries),
        held_out_loss_before=held_out_loss_before,
        held_out_loss_after=held_out_loss_after,
        component_attribution=component_attribution,
        gradient_presence_proven=gradient_presence_proven,
    )
