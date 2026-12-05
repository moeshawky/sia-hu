"""Per-strategy recovery verdict engine.

Reads InterventionRecord evidence and emits a SUPPORTED / REFUTED /
INCONCLUSIVE verdict for each candidate recovery strategy. INCONCLUSIVE is
the default; it is returned whenever measurements cannot distinguish the
strategies. No composite headroom score is converted into a derived number,
and no derived-number field exists anywhere in this module.

Aggregation is per-key, never across units. A raw delta on a loss (nats), a
gradient norm (L2), an effective rank (integer), and a coherence (unitless)
are heterogeneous quantities: an unweighted mean over them is an artifact of
unit magnitude, not evidence. evaluate_strategy() therefore orients each key
by its own direction and by the reference magnitude of that key, producing a
per-key normalized improvement ratio. SUPPORTED requires EVERY required key
to improve by more than the epsilon band; REFUTED requires at least one
required key to regress by more than the epsilon band while the rest do not
improve; every other case is INCONCLUSIVE. The per-key ratios are reported in
per_key_deltas. observed_delta keeps the raw arithmetic mean of post - base
for magnitude evidence and backward compatibility; no verdict is derived
from it.

Epsilon band: a per-key delta counts as an improvement or a regression only
when it exceeds max(ABS_TOL, REL_TOL * |reference|) for that key. ABS_TOL
(1e-12) and REL_TOL (1e-9) are declared tolerances, not measurements; they
are stated in the report so float noise at the 1e-15 scale can never produce
a verdict.

Polarity: InterventionRecord.compute_delta() returns post - base, so the sign
of a delta alone does not say whether the change is an improvement. Each key
resolves a direction from the per-key registry (loss/error/norm/ratio/
perplexity-like keys are lower_is_better; reward/accuracy/recall/f1-like keys
are higher_is_better). An unknown key yields INCONCLUSIVE with reason
"direction unknown" — never a silent default. An explicit caller-supplied
metric_direction still wins, and direction_source records which resolved it.
StrategyEvidence.metric_direction states the polarity that produced the
verdict: the caller value under "caller", and under "registry" the single
polarity shared by every resolved key — None when keys disagree or none
resolve, never a fallback constant. per_key_state carries the resolved
direction for every scored key.

Held-out rule: a verdict other than INCONCLUSIVE requires at least one
held-out key that was actually measured, whatever its sign. When
held_out_keys is None or empty the per-key deltas are still computed over the
shared keys and reported, because the magnitude is evidence, but the verdict
is INCONCLUSIVE with downgrade_reasons naming the missing held-out set.

Evidence gates are symmetric: SUPPORTED and REFUTED both require a held-out
measurement and coverage at or above COVERAGE_THRESHOLD. Unknown coverage
downgrades BOTH directions to INCONCLUSIVE. Coverage is the fraction of
layers measured; it is reported as coverage_gap (1 - coverage) and is never
presented as statistical uncertainty (uncertainty is always None).

Memory: declared_memory_budget_gb carries the declared budget, labeled
declared. measured_overhead_gb is None unless a measured value is supplied.
The two are never conflated.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from collections.abc import Sequence

    from model_headroom.analysis.evidence_store import EvidenceArtifact, EvidenceStore
    from model_headroom.analysis.intervention_record import InterventionRecord
    from model_headroom.paired.compare import ComparisonReport

COVERAGE_THRESHOLD: float = 0.8

ABS_TOL: float = 1e-12
REL_TOL: float = 1e-9

MetricDirection = Literal["lower_is_better", "higher_is_better"]

DirectionSource = Literal["registry", "caller"]

RecoveryStrategy = Literal[
    "continuous_parameters_frozen_codes",
    "targeted_low_rank",
    "rebuild_source_before_quantization",
]

Verdict = Literal["SUPPORTED", "REFUTED", "INCONCLUSIVE"]

_STRATEGY_BY_TYPE: dict[str, RecoveryStrategy] = {
    "continuous_parameters_frozen_codes": "continuous_parameters_frozen_codes",
    "continuous_parameters": "continuous_parameters_frozen_codes",
    "frozen_codes": "continuous_parameters_frozen_codes",
    "quantization_recovery": "continuous_parameters_frozen_codes",
    "targeted_low_rank": "targeted_low_rank",
    "low_rank": "targeted_low_rank",
    "lora": "targeted_low_rank",
    "qlora": "targeted_low_rank",
    "rebuild_source_before_quantization": "rebuild_source_before_quantization",
    "rebuild_source": "rebuild_source_before_quantization",
    "rebuild": "rebuild_source_before_quantization",
    "retrain": "rebuild_source_before_quantization",
}

_FAMILY_BY_SUFFIX: tuple[tuple[str, str], ...] = (
    ("attention.output.dense", "attention"),
    ("q_proj", "attention"),
    ("k_proj", "attention"),
    ("v_proj", "attention"),
    ("o_proj", "attention"),
    ("gate_proj", "mlp"),
    ("up_proj", "mlp"),
    ("down_proj", "mlp"),
    ("intermediate", "mlp"),
    ("output.dense", "mlp"),
    ("embedding", "embedding"),
    ("embeddings", "embedding"),
    ("ln", "norm"),
    ("norm", "norm"),
)

_LOWER_IS_BETTER_MARKERS: tuple[str, ...] = (
    "loss",
    "error",
    "norm",
    "ratio",
    "perplexity",
    "kl",
    "divergence",
    "mse",
    "rmse",
    "mae",
    "distance",
    "cost",
)
_HIGHER_IS_BETTER_MARKERS: tuple[str, ...] = (
    "reward",
    "accuracy",
    "acc",
    "recall",
    "f1",
    "precision",
    "auc",
    "score",
    "return",
    "gain",
    "improvement",
)


@dataclass(frozen=True)
class StrategyEvidence:
    """Frozen evidence and verdict for one recovery strategy."""

    strategy: RecoveryStrategy
    metric_direction: MetricDirection | None
    direction_source: DirectionSource
    intervention_id: str | None
    observed_delta: float | None
    per_key_deltas: tuple[tuple[str, float], ...] | None
    held_out_keys: tuple[str, ...]
    affected_families: tuple[str, ...]
    declared_memory_budget_gb: float | None
    measured_overhead_gb: float | None
    parameter_overhead: int | None
    coverage_gap: float | None
    coverage: float | None
    abs_tol: float
    rel_tol: float
    verdict: Verdict
    verdict_reason: str
    missing_evidence: tuple[str, ...]
    next_experiment: str | None
    downgrade_reasons: tuple[str, ...]
    deprecations: tuple[str, ...]
    uncertainty: float | None = None
    memory_overhead_gb: float | None = None
    per_key_state: tuple[tuple[str, float, MetricDirection, str], ...] | None = None


@dataclass(frozen=True)
class RecoveryDecision:
    """Frozen per-strategy verdict and distinguishability result."""

    strategies: tuple[StrategyEvidence, ...]
    distinguishable: bool
    summary: str
    warnings: tuple[str, ...]


def _strategy_for(record: InterventionRecord) -> RecoveryStrategy:
    return _STRATEGY_BY_TYPE.get(
        record.intervention_type, "continuous_parameters_frozen_codes"
    )


def _families_for(affected_parameters: Sequence[str]) -> tuple[str, ...]:
    families: list[str] = []
    for name in affected_parameters:
        matched = False
        for suffix, family in _FAMILY_BY_SUFFIX:
            if name.endswith(suffix):
                families.append(family)
                matched = True
                break
        if not matched:
            families.append("unknown")
    return tuple(families)


def _direction_for_key(key: str) -> MetricDirection | None:
    lowered = key.lower()
    has_lower = any(marker in lowered for marker in _LOWER_IS_BETTER_MARKERS)
    has_higher = any(marker in lowered for marker in _HIGHER_IS_BETTER_MARKERS)
    if has_lower and not has_higher:
        return "lower_is_better"
    if has_higher and not has_lower:
        return "higher_is_better"
    return None


def _epsilon(reference: float) -> float:
    return max(ABS_TOL, REL_TOL * abs(reference))


def _ratio(
    delta: float, reference: float, direction: MetricDirection, epsilon: float
) -> tuple[float, str]:
    magnitude = abs(reference)
    normalized = delta / epsilon if magnitude == 0.0 else delta / magnitude
    oriented = -normalized if direction == "lower_is_better" else normalized
    if abs(delta) < epsilon:
        state = "flat"
    elif oriented > 0.0:
        state = "improved"
    else:
        state = "regressed"
    return oriented, state


def _next_experiment_supported(
    keys: Sequence[str], metric_direction: MetricDirection | None
) -> str:
    key_list = ", ".join(keys) if keys else "the recorded signals"
    direction_clause = (
        "with direction " + metric_direction
        if metric_direction is not None
        else "with directions resolved per key (see per_key_state)"
    )
    return (
        "Re-run the held-out measurement on "
        + key_list
        + "; the strategy is supported only while every required key improves "
        + "beyond max(abs_tol, rel_tol * |reference|) "
        + direction_clause
        + "."
    )


def _next_experiment_refuted(
    keys: Sequence[str], metric_direction: MetricDirection | None
) -> str:
    key_list = ", ".join(keys) if keys else "the recorded signals"
    direction_clause = (
        "with direction " + metric_direction
        if metric_direction is not None
        else "with directions resolved per key (see per_key_state)"
    )
    return (
        "Re-run the held-out measurement on "
        + key_list
        + "; the regression stands only while at least one required key "
        + "regresses beyond max(abs_tol, rel_tol * |reference|) "
        + direction_clause
        + " and the rest do not improve."
    )


def _next_experiment_inconclusive(
    keys: Sequence[str],
    coverage: float | None,
    metric_direction: MetricDirection | None,
) -> str:
    key_list = ", ".join(keys) if keys else "the recorded signals"
    coverage_clause = (
        " with coverage at or above " + str(COVERAGE_THRESHOLD)
        if coverage is not None
        else " and a coverage estimate"
    )
    return (
        "Collect a held-out measurement on "
        + key_list
        + coverage_clause
        + " with a known direction per key (caller metric_direction="
        + str(metric_direction)
        + " only when every key shares it); the verdict stays inconclusive "
        + "while any required key is flat, its direction is unknown, or "
        + "coverage is below "
        + str(COVERAGE_THRESHOLD)
        + "."
    )


def evaluate_strategy(
    record: InterventionRecord,
    *,
    held_out_keys: Sequence[str] | None = None,
    coverage: float | None = None,
    metric_direction: MetricDirection | None = None,
    measured_overhead_gb: float | None = None,
) -> StrategyEvidence:
    deltas = record.compute_delta()
    keys: list[str] = []
    absent: list[str] = []
    if held_out_keys:
        for key in held_out_keys:
            if key in deltas:
                keys.append(key)
            else:
                absent.append(key)
    else:
        keys = list(deltas.keys())
    held_out_supplied = held_out_keys is not None and len(held_out_keys) > 0
    no_held_out_supplied = not held_out_supplied
    downgrade: list[str] = []
    missing: list[str] = []
    if not keys:
        downgrade.append("no shared numeric keys between baseline and post")
        missing.append("shared numeric measurement between baseline and post")
    if absent:
        downgrade.append("held-out keys not measured: " + ", ".join(absent))
        for key in absent:
            missing.append("missing held-out measurement: " + key)
    if no_held_out_supplied:
        downgrade.append("no held-out keys supplied")
        missing.append("held-out measurement set")
    if coverage is None:
        downgrade.append("coverage unknown")
        missing.append("coverage estimate")
    elif coverage < COVERAGE_THRESHOLD:
        downgrade.append("coverage below threshold")
        missing.append("coverage estimate at or above threshold")
    if record.memory_budget_gb is None:
        missing.append("memory budget")
    coverage_gap: float | None = None
    if coverage is not None:
        coverage_gap = 1.0 - coverage
    declared_memory_budget_gb = record.memory_budget_gb
    parameter_overhead: int | None = None
    if parameter_overhead is None:
        missing.append("parameter overhead")
    affected_families = _families_for(record.affected_parameters)
    strategy = _strategy_for(record)
    observed_delta: float | None = None
    if keys:
        observed_delta = sum(deltas[key] for key in keys) / len(keys)
    per_key: list[tuple[str, float]] = []
    per_key_state: list[tuple[str, float, MetricDirection, str]] = []
    unknown_direction: list[str] = []
    resolved_directions: list[MetricDirection] = []
    for key in keys:
        if metric_direction is not None:
            direction = metric_direction
        else:
            resolved = _direction_for_key(key)
            if resolved is None:
                unknown_direction.append(key)
                continue
            direction = resolved
        epsilon = _epsilon(record.baseline_measurements[key])
        oriented, state = _ratio(
            deltas[key], record.baseline_measurements[key], direction, epsilon
        )
        per_key.append((key, oriented))
        per_key_state.append((key, oriented, direction, state))
        resolved_directions.append(direction)
    if metric_direction is not None:
        direction_source: DirectionSource = "caller"
        resolved_direction: MetricDirection | None = metric_direction
    else:
        direction_source = "registry"
        # Top-level polarity is honest only when one polarity covers every
        # resolved key; a mixed or empty resolution is None, never a default.
        unique_directions = set(resolved_directions)
        resolved_direction = (
            next(iter(unique_directions)) if len(unique_directions) == 1 else None
        )
    per_key_deltas: tuple[tuple[str, float], ...] | None = (
        tuple(per_key) if per_key else None
    )
    improved_keys = [
        key
        for key, _oriented, _direction, state in per_key_state
        if state == "improved"
    ]
    regressed_keys = [
        key
        for key, _oriented, _direction, state in per_key_state
        if state == "regressed"
    ]
    flat_keys = [
        key for key, _oriented, _direction, state in per_key_state if state == "flat"
    ]
    if unknown_direction:
        for key in unknown_direction:
            downgrade.append("direction unknown: " + key)
            missing.append("direction for key: " + key)
    if not keys:
        verdict: Verdict = "INCONCLUSIVE"
        verdict_reason = "no shared numeric measurement between baseline and post"
        next_experiment = _next_experiment_inconclusive(
            keys, coverage, resolved_direction
        )
    elif unknown_direction:
        verdict = "INCONCLUSIVE"
        verdict_reason = "direction unknown for " + ", ".join(unknown_direction)
        next_experiment = _next_experiment_inconclusive(
            keys, coverage, resolved_direction
        )
    elif not held_out_supplied:
        verdict = "INCONCLUSIVE"
        verdict_reason = "no held-out keys supplied: delta is in-sample"
        next_experiment = _next_experiment_inconclusive(
            keys, coverage, resolved_direction
        )
    elif flat_keys and not improved_keys and not regressed_keys:
        verdict = "INCONCLUSIVE"
        verdict_reason = "all required keys within the epsilon band"
        next_experiment = _next_experiment_inconclusive(
            keys, coverage, resolved_direction
        )
    elif not regressed_keys and len(improved_keys) == len(keys):
        if coverage is None:
            verdict = "INCONCLUSIVE"
            verdict_reason = "coverage unknown"
            next_experiment = _next_experiment_inconclusive(
                keys, coverage, resolved_direction
            )
        elif coverage >= COVERAGE_THRESHOLD:
            verdict = "SUPPORTED"
            verdict_reason = (
                "every required key improved beyond the epsilon band "
                "(per-key oriented ratios "
                + str(per_key_deltas)
                + ", directions resolved per key, caller metric_direction="
                + str(metric_direction)
                + ")"
            )
            next_experiment = _next_experiment_supported(keys, resolved_direction)
        else:
            verdict = "INCONCLUSIVE"
            verdict_reason = "coverage below threshold"
            next_experiment = _next_experiment_inconclusive(
                keys, coverage, resolved_direction
            )
    elif regressed_keys and not improved_keys:
        if coverage is None:
            verdict = "INCONCLUSIVE"
            verdict_reason = "coverage unknown"
            next_experiment = _next_experiment_inconclusive(
                keys, coverage, resolved_direction
            )
        elif coverage >= COVERAGE_THRESHOLD:
            verdict = "REFUTED"
            verdict_reason = (
                "at least one required key regressed beyond the epsilon band "
                "(per-key oriented ratios "
                + str(per_key_deltas)
                + ", directions resolved per key, caller metric_direction="
                + str(metric_direction)
                + ")"
            )
            next_experiment = _next_experiment_refuted(keys, resolved_direction)
        else:
            verdict = "INCONCLUSIVE"
            verdict_reason = "coverage below threshold"
            next_experiment = _next_experiment_inconclusive(
                keys, coverage, resolved_direction
            )
    else:
        verdict = "INCONCLUSIVE"
        verdict_reason = (
            "mixed per-key outcomes: improved="
            + str(improved_keys)
            + " regressed="
            + str(regressed_keys)
            + " flat="
            + str(flat_keys)
        )
        next_experiment = _next_experiment_inconclusive(
            keys, coverage, resolved_direction
        )
    deprecations: list[str] = []
    uncertainty: float | None = None
    deprecations.append(
        "uncertainty is deprecated and always None; coverage_gap carries "
        "1 - coverage and is not a statistical uncertainty"
    )
    memory_overhead_gb = declared_memory_budget_gb
    deprecations.append(
        "memory_overhead_gb is a deprecated alias of the declared budget; "
        "use declared_memory_budget_gb (declared) and measured_overhead_gb "
        "(measured, None unless supplied)"
    )
    return StrategyEvidence(
        strategy=strategy,
        metric_direction=resolved_direction,
        direction_source=direction_source,
        intervention_id=record.intervention_id,
        observed_delta=observed_delta,
        per_key_deltas=per_key_deltas,
        held_out_keys=tuple(keys),
        affected_families=affected_families,
        declared_memory_budget_gb=declared_memory_budget_gb,
        measured_overhead_gb=measured_overhead_gb,
        parameter_overhead=parameter_overhead,
        coverage_gap=coverage_gap,
        coverage=coverage,
        abs_tol=ABS_TOL,
        rel_tol=REL_TOL,
        verdict=verdict,
        verdict_reason=verdict_reason,
        missing_evidence=tuple(missing),
        next_experiment=next_experiment,
        downgrade_reasons=tuple(downgrade),
        deprecations=tuple(deprecations),
        uncertainty=uncertainty,
        memory_overhead_gb=memory_overhead_gb,
        per_key_state=tuple(per_key_state) if per_key_state else None,
    )


def next_experiment_for(evidence: StrategyEvidence) -> str:
    if evidence.verdict == "SUPPORTED":
        return _next_experiment_supported(
            evidence.held_out_keys, evidence.metric_direction
        )
    if evidence.verdict == "REFUTED":
        return _next_experiment_refuted(
            evidence.held_out_keys, evidence.metric_direction
        )
    return _next_experiment_inconclusive(
        evidence.held_out_keys, evidence.coverage, evidence.metric_direction
    )


def decide(
    records: Sequence[InterventionRecord],
    comparison: ComparisonReport | None = None,
    *,
    held_out_keys: Sequence[str] | None = None,
    metric_direction: MetricDirection | None = None,
    measured_overhead_gb: float | None = None,
) -> RecoveryDecision:
    evidence_list: list[StrategyEvidence] = []
    coverage = comparison.coverage if comparison is not None else None
    warnings: list[str] = list(comparison.warnings) if comparison is not None else []
    decision_grade = comparison.decision_grade if comparison is not None else True
    if comparison is not None and not decision_grade:
        warnings.append(
            "comparison is not decision-grade: provenance or coverage "
            "incomplete; verdicts are INCONCLUSIVE blocks"
        )
    for record in records:
        evidence = evaluate_strategy(
            record,
            held_out_keys=held_out_keys,
            coverage=coverage,
            metric_direction=metric_direction,
            measured_overhead_gb=measured_overhead_gb,
        )
        if not decision_grade and evidence.verdict != "INCONCLUSIVE":
            evidence = replace(
                evidence,
                verdict="INCONCLUSIVE",
                verdict_reason=(
                    "comparison is not decision-grade (provenance or "
                    "coverage incomplete)"
                ),
                downgrade_reasons=(
                    *evidence.downgrade_reasons,
                    "comparison not decision-grade",
                ),
            )
        evidence_list.append(evidence)
    non_inconclusive = sum(
        1 for evidence in evidence_list if evidence.verdict != "INCONCLUSIVE"
    )
    distinguishable = non_inconclusive >= 2
    if distinguishable:
        summary = "Two or more strategies reached a supported or refuted verdict; the evidence distinguishes them."
    else:
        summary = "Fewer than two strategies reached a supported or refuted verdict, so the result is inconclusive."
    return RecoveryDecision(
        strategies=tuple(evidence_list),
        distinguishable=distinguishable,
        summary=summary,
        warnings=tuple(warnings),
    )


def persist_decision(
    decision: RecoveryDecision,
    store: EvidenceStore,
    *,
    parent_id: str | None = None,
) -> EvidenceArtifact:
    return store.store(
        artifact_type="paired_recovery_decision",
        content=asdict(decision),
        parameters=None,
        parent_id=parent_id,
    )
