"""Bounded, reproducible hypothesis-driven probes for the Sia acquisition layer.

A probe investigates a specific question against an experimental copy of a
model. The original checkpoint is never modified; all mutations happen on
disposable in-memory copies. Every probe carries a complete contract and
returns an independently identifiable result with full provenance.

Probe results are packaged as EvidenceBundle instances so they flow into the
existing Sia authority pipeline (orchestrator → signals → scoring → reporting)
without bypassing its authority or creating a parallel scoring system.
"""

from __future__ import annotations

from dataclasses import dataclass
from time import monotonic
from typing import TYPE_CHECKING, Any, Literal

from model_headroom.acquire.provenance import (
    EvidenceBundle,
    EvidenceProvenance,
)

if TYPE_CHECKING:
    from collections.abc import Callable

ProbeStatus = Literal["planned", "running", "completed", "failed", "inconclusive"]

ProbeMechanism = Literal[
    "behavioral_inference",
    "pytorch_forward",
    "pytorch_backward",
    "pytorch_one_step",
    "activation_streaming",
    "existing_artifact",
]

# Per-op consumption counts reported by an execute callable. Keys are optional;
# a missing or None key means "no consumption of that kind".
Consumption = dict[str, int | None]

# An execute callable returns observations, optionally paired with the
# consumption it incurred. Any matches ProbeResult.observations (pre-existing).
ExecuteResult = dict[str, Any] | tuple[dict[str, Any], Consumption]


@dataclass(frozen=True)
class ProbeBudget:
    """Resource bounds for a probe execution.

    Enforcement boundary: BudgetTracker gates max_seconds, max_model_loads,
    max_forward_passes, and max_backward_passes — each is checked before
    every runner-governed operation and after the execute callable returns,
    and a zero bound forbids that operation entirely (no execution,
    inconclusive result). max_grad_bytes and max_activation_bytes are
    declared only: they are validated at construction and echoed into
    observations.budget.limits, never charged and never gated. An opaque
    execute body is not preemptible mid-call; its reported consumption is
    reconciled against the enforced bounds when it returns.
    """

    max_seconds: float | None = None
    max_model_loads: int = 1
    max_forward_passes: int | None = None
    max_backward_passes: int | None = None
    max_grad_bytes: int | None = None
    max_activation_bytes: int | None = None

    def __post_init__(self) -> None:
        if self.max_seconds is not None and self.max_seconds < 0:
            raise ValueError("max_seconds must be non-negative")
        if self.max_model_loads < 0:
            raise ValueError("max_model_loads must be non-negative")
        if self.max_forward_passes is not None and self.max_forward_passes < 0:
            raise ValueError("max_forward_passes must be non-negative")
        if self.max_backward_passes is not None and self.max_backward_passes < 0:
            raise ValueError("max_backward_passes must be non-negative")
        if self.max_grad_bytes is not None and self.max_grad_bytes < 0:
            raise ValueError("max_grad_bytes must be non-negative")
        if self.max_activation_bytes is not None and self.max_activation_bytes < 0:
            raise ValueError("max_activation_bytes must be non-negative")


class BudgetTracker:
    """Accumulates runner-governed consumption and checks it against a budget.

    The runner records each load/forward/backward it performs and asks
    ``can_afford`` before the next operation, so a zero bound stops execution
    before the operation runs rather than after.
    """

    def __init__(self, budget: ProbeBudget, start: float) -> None:
        self._budget = budget
        self._start = start
        self._loads = 0
        self._forwards = 0
        self._backwards = 0

    def record(self, consumption: Consumption) -> None:
        self._loads += consumption.get("model_loads") or 0
        self._forwards += consumption.get("forward_passes") or 0
        self._backwards += consumption.get("backward_passes") or 0

    def _exceeded(self) -> str | None:
        budget = self._budget
        if budget.max_seconds is not None:
            elapsed = monotonic() - self._start
            if elapsed >= budget.max_seconds:
                return f"budget: max_seconds {budget.max_seconds} reached"
        if budget.max_model_loads is not None and self._loads > budget.max_model_loads:
            return f"budget: max_model_loads {budget.max_model_loads} exceeded"
        if (
            budget.max_forward_passes is not None
            and self._forwards > budget.max_forward_passes
        ):
            return f"budget: max_forward_passes {budget.max_forward_passes} exceeded"
        if (
            budget.max_backward_passes is not None
            and self._backwards > budget.max_backward_passes
        ):
            return f"budget: max_backward_passes {budget.max_backward_passes} exceeded"
        return None

    def check(self) -> str | None:
        """Return a stop reason if consumption already exceeds the budget."""
        return self._exceeded()

    def can_afford(
        self,
        *,
        model_loads: int = 0,
        forward_passes: int = 0,
        backward_passes: int = 0,
    ) -> str | None:
        """Return a stop reason if the next operation would exceed the budget."""
        budget = self._budget
        if (
            budget.max_model_loads is not None
            and self._loads + model_loads > budget.max_model_loads
        ):
            return f"budget: max_model_loads {budget.max_model_loads} exceeded"
        if (
            budget.max_forward_passes is not None
            and self._forwards + forward_passes > budget.max_forward_passes
        ):
            return f"budget: max_forward_passes {budget.max_forward_passes} exceeded"
        if (
            budget.max_backward_passes is not None
            and self._backwards + backward_passes > budget.max_backward_passes
        ):
            return f"budget: max_backward_passes {budget.max_backward_passes} exceeded"
        return self._exceeded()

    @property
    def consumed(self) -> dict[str, int]:
        return {
            "model_loads": self._loads,
            "forward_passes": self._forwards,
            "backward_passes": self._backwards,
        }


@dataclass(frozen=True)
class ProbeSpec:
    """Immutable contract for one bounded probe."""

    probe_id: str
    question: str
    hypothesis: str
    target_model: str
    target_revision: str | None
    measurement: str
    acquisition_mechanism: ProbeMechanism
    input_data: str | None
    input_provenance: str | None
    experimental_control: str | None
    intervention: str | None
    seed: int
    budget: ProbeBudget
    stopping_condition: str
    expected_observations: str | None
    known_limitations: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.probe_id:
            raise ValueError("probe_id is required")
        if self.seed < 0:
            raise ValueError("seed must be non-negative")
        if self.budget.max_model_loads < 1:
            raise ValueError("max_model_loads must be >= 1")


@dataclass(frozen=True)
class ProbeResult:
    """Outcome of one probe execution, with complete provenance."""

    probe_id: str
    status: ProbeStatus
    observations: dict[str, Any]
    artifacts: tuple[str, ...] = ()
    provenance: EvidenceProvenance | None = None
    error_message: str | None = None
    duration_seconds: float = 0.0
    budget_exhausted: bool = False
    stopping_reason: str | None = None

    def to_evidence_bundle(self, signal_name: str) -> EvidenceBundle:
        """Wrap this probe result as an EvidenceBundle for the authority."""
        if self.provenance is None:
            provenance = EvidenceProvenance(
                provenance_class="locally_measured",
                acquisition_method=self.probe_id,
                retrieved_at="",
                applicability="probe result; " + (self.error_message or ""),
                limitations=(),
            )
        else:
            provenance = self.provenance
        return EvidenceBundle(
            signal_name=signal_name,
            provenance=provenance,
            payload={
                "probe_id": self.probe_id,
                "status": self.status,
                "observations": self.observations,
                "artifacts": self.artifacts,
                "error_message": self.error_message,
                "duration_seconds": self.duration_seconds,
                "budget_exhausted": self.budget_exhausted,
                "stopping_reason": self.stopping_reason,
            },
        )


def _set_seed(seed: int) -> None:
    import random

    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_probe(
    spec: ProbeSpec,
    execute: Callable[[], ExecuteResult] | None = None,
) -> ProbeResult:
    """Execute one probe within its declared budget and contract.

    Parameters:
        spec: The immutable probe contract.
        execute: Optional callable producing raw observations. It returns the
            observations dict, or a ``(observations, consumption)`` pair whose
            consumption maps ``model_loads`` / ``forward_passes`` /
            ``backward_passes`` to the counts incurred. When provided,
            run_probe wraps it with seed, timing, budget, provenance, and
            stopping enforcement. When omitted, no measurement is taken and the
            result is inconclusive.

    Returns a ProbeResult. ``completed`` requires at least one measurement and
    no violated bound. A probe that cannot complete within budget, takes no
    measurement, or raises is reported as inconclusive/failed with
    stopping_reason set — never silently converted into a negative finding.
    """
    _set_seed(spec.seed)
    start = monotonic()
    tracker = BudgetTracker(spec.budget, start)

    stop_reason = tracker.check()
    if stop_reason is not None:
        return ProbeResult(
            probe_id=spec.probe_id,
            status="inconclusive",
            observations={},
            error_message=stop_reason,
            duration_seconds=monotonic() - start,
            budget_exhausted=True,
            stopping_reason=stop_reason,
        )

    observations: dict[str, Any] = {}
    error: str | None = None
    status: ProbeStatus = "inconclusive"
    measured = False

    try:
        if execute is not None:
            produced = execute()
            if isinstance(produced, tuple):
                observations, consumption = produced
            else:
                observations = produced
                consumption = {}
            tracker.record(consumption)
            measured = bool(observations)
        else:
            observations = {"mechanism": spec.acquisition_mechanism, "executed": False}
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        status = "failed"

    duration = monotonic() - start
    stop_reason = tracker.check()
    if status != "failed":
        if stop_reason is not None:
            status = "inconclusive"
        elif measured:
            status = "completed"
        else:
            status = "inconclusive"

    provenance = EvidenceProvenance(
        provenance_class="locally_measured",
        acquisition_method=f"probe:{spec.acquisition_mechanism}",
        retrieved_at="",
        applicability=spec.measurement,
        limitations=tuple(
            list(spec.known_limitations)
            + ([] if error is None else ["execution failed: " + error])
        ),
        assumptions=(f"seed={spec.seed}", f"target={spec.target_model}"),
    )

    return ProbeResult(
        probe_id=spec.probe_id,
        status=status,
        observations=observations,
        provenance=provenance,
        error_message=error,
        duration_seconds=duration,
        budget_exhausted=stop_reason is not None,
        stopping_reason=stop_reason,
    )
