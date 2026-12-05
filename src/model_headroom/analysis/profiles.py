"""WS-C measurement profiles: signal-scope and evidence-class policy.

A profile is a projection of the ontology classes documented in
docs/model-headroom/measurement-ontology.md: it decides WHICH signals and
WHICH evidence classes count, what a measured zero contributes, and what
honest-refusal gaps a run must name. Profiles never own weights:
DEFAULT_SIGNAL_WEIGHTS is inherited untouched and every profile renormalizes
over its in-scope weight using the same exclusion semantics as the legacy
composite (INV-WSC-3).

The legacy composite is a profile-independent default: this module computes
an additive view over an existing report and never mutates or recomputes the
report's frozen fields.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from typing import TYPE_CHECKING, Any, Final, Literal, cast

from model_headroom.analysis.scoring import (
    _EXCLUDED_STATUSES,
    _GRADIENT_DERIVED_SIGNALS,
    _MIN_COVERAGE_FOR_DECISION_GRADE,
    DEFAULT_SIGNAL_WEIGHTS,
    EVIDENCE_STATE_FULL,
    EVIDENCE_STATE_INSUFFICIENT,
    EVIDENCE_STATE_NO_APPLICABLE,
    EVIDENCE_STATE_PARTIAL,
    _score_signal,
    _unmeasured_contribution,
)

if TYPE_CHECKING:
    from collections.abc import Mapping

    from model_headroom.analysis.intervention_record import InterventionRecord
    from model_headroom.models.types import HeadroomReport, SignalResult

MeasurementProfile = Literal[
    "static", "activity", "optimization", "paired", "historical"
]

#: Profile-layer evidence-class vocabulary. A..C4 mirror acquire.provenance.EvidenceClass;
#: "C-none" names the honest absence of a class on a direct checkpoint read
#: (evidence_class None, acquisition local_safetensors/GGUF sampling). It is a
#: documentation sentinel, not a runtime value: _established_class below reads only
#: A..C4 out of probe entries, so no comparison can evaluate to "C-none"; the
#: admission gate keys on established classes, and classless evidence enters
#: every profile's signal scope, gap-disclosed (measurement-ontology.md § 7).
ProfileEvidenceClass = Literal["A", "B", "C1", "C2", "C3", "C4", "C-none"]

MeasuredZeroPolicy = Literal["count", "neutral_disclosed"]
DecisionGradeCap = Literal["full", "diagnostic_only"]

#: Representative mechanism named per evidence class for refusal messages (§6).
CLASS_MECHANISMS: Final[dict[str, str]] = {
    "A": "historical training artifact",
    "B": "existing accessible artifact",
    "C1": "behavioral_inference",
    "C2": "pytorch_forward / activation_streaming",
    "C3": "pytorch_backward",
    "C4": "pytorch_one_step",
    "C-none": "direct checkpoint read (no probe mechanism)",
}

#: Catalog labels for refusal messages; the authority's fixed signal vocabulary.
SIGNAL_CATALOG: Final[dict[str, tuple[str, str]]] = {
    "loss_saturation": ("R-01", "Optimization"),
    "growth_factor": ("R-02", "Optimization"),
    "effective_rank": ("R-03", "Structure"),
    "grad_weight_ratio": ("R-04", "Optimization"),
    "dead_neurons": ("R-05", "Activity"),
    "load_balance": ("R-06", "Activity"),
    "specialization": ("R-07", "Structure(weak)/Activity(strong)"),
}


@dataclass(frozen=True)
class ProfileSpec:
    """Frozen scope policy for one measurement profile.

    No weights field exists by law: profiles renormalize over
    DEFAULT_SIGNAL_WEIGHTS with the legacy exclusion semantics.
    """

    name: MeasurementProfile
    ontology_class: Literal[
        "Structure",
        "Activity",
        "Optimization",
        "ObservedIntervention",
        "HistoricalOptimization",
    ]
    admitted_signals: tuple[str, ...]
    admitted_evidence_classes: frozenset[ProfileEvidenceClass]
    measured_zero_policy: MeasuredZeroPolicy
    decision_grade_cap: DecisionGradeCap
    scope_rationale: str


#: Exactly five entries; values frozen at module load.
PROFILE_REGISTRY: Final[dict[str, ProfileSpec]] = {
    "static": ProfileSpec(
        name="static",
        ontology_class="Structure",
        admitted_signals=("effective_rank", "specialization"),
        admitted_evidence_classes=frozenset({"C-none", "B"}),
        measured_zero_policy="neutral_disclosed",
        decision_grade_cap="full",
        scope_rationale=(
            "Structure-class evidence read directly from the checkpoint or an existing "
            "artifact; no probe mechanism and no training-time quantity is claimed."
        ),
    ),
    "activity": ProfileSpec(
        name="activity",
        ontology_class="Activity",
        admitted_signals=("dead_neurons", "load_balance", "specialization"),
        admitted_evidence_classes=frozenset({"C1", "C2", "B"}),
        measured_zero_policy="count",
        decision_grade_cap="full",
        scope_rationale=(
            "Activity-class evidence from inference-time observation: which neurons and "
            "experts do the work at serve time."
        ),
    ),
    "optimization": ProfileSpec(
        name="optimization",
        ontology_class="Optimization",
        admitted_signals=("loss_saturation", "growth_factor", "grad_weight_ratio"),
        admitted_evidence_classes=frozenset({"B", "C3", "C4"}),
        measured_zero_policy="count",
        decision_grade_cap="full",
        scope_rationale=(
            "Optimization-class evidence from instrumented backward passes, controlled "
            "one-step experiments, or published training artifacts."
        ),
    ),
    "paired": ProfileSpec(
        name="paired",
        ontology_class="ObservedIntervention",
        admitted_signals=("grad_weight_ratio",),
        admitted_evidence_classes=frozenset({"B", "C4"}),
        measured_zero_policy="count",
        decision_grade_cap="full",
        scope_rationale=(
            "Observed intervention-response evidence: baseline versus post-intervention "
            "measurements on one chain-complete gradient record."
        ),
    ),
    "historical": ProfileSpec(
        name="historical",
        ontology_class="HistoricalOptimization",
        admitted_signals=("loss_saturation", "growth_factor"),
        admitted_evidence_classes=frozenset({"A", "B"}),
        measured_zero_policy="neutral_disclosed",
        decision_grade_cap="diagnostic_only",
        scope_rationale=(
            "Historical class-A training evidence, unrecoverable today; claimed A evidence "
            "is diagnostic-only and never decision-grade (INV-WSC-8)."
        ),
    ),
}


@dataclass(frozen=True)
class ProfileView:
    """Profile-aware additive view over an existing HeadroomReport."""

    profile: MeasurementProfile
    in_scope_signals: tuple[str, ...]
    excluded_signals: tuple[tuple[str, str], ...]
    measured_weight: float
    total_in_scope_weight: float
    coverage: float
    measured_score: float
    lower_bound: float
    upper_bound: float
    composite: float
    composite_kind: str
    evidence_state: str
    decision_grade: bool
    measured_zero_disclosures: tuple[str, ...]
    out_of_profile_evidence: tuple[str, ...]
    gaps: tuple[str, ...]
    diagnostics: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def resolve_profile(name: str | None) -> ProfileSpec | None:
    """Resolve a profile name; None means the legacy default path.

    An unknown name raises ValueError naming the received value and the five
    valid ones (fail-fast; mirrors the bundle-schema rejection style).
    """
    if name is None:
        return None
    spec = PROFILE_REGISTRY.get(name)
    if spec is None:
        msg = (
            f"unknown measurement profile {name!r}; valid profiles: "
            f"{', '.join(sorted(PROFILE_REGISTRY))}"
        )
        raise ValueError(msg)
    return spec


def _established_class(
    entry: dict[str, Any] | None,
) -> ProfileEvidenceClass | None:
    if not isinstance(entry, dict):
        return None
    value = entry.get("evidence_class")
    if value in ("A", "B", "C1", "C2", "C3", "C4"):
        return cast("ProfileEvidenceClass", value)
    return None


def _mechanism_of(entry: dict[str, Any] | None) -> Any:
    if isinstance(entry, dict):
        return entry.get("mechanism")
    return None


def _probe_evidence_index(metadata: dict[str, Any]) -> dict[str, dict[str, Any]]:
    nested = metadata.get("probe_evidence")
    index: dict[str, dict[str, Any]] = {}
    if isinstance(nested, dict):
        for key, entry in nested.items():
            signal = key.removeprefix("probe_evidence:")
            if isinstance(entry, dict):
                index[signal] = entry
    for key, entry in metadata.items():
        if key.startswith("probe_evidence:") and isinstance(entry, dict):
            index.setdefault(key.removeprefix("probe_evidence:"), entry)
    return index


def _signal_label(name: str) -> str:
    number, ontology = SIGNAL_CATALOG.get(name, ("R-??", "unmapped"))
    return f"{number} {name} [{ontology}]"


def _gap_block(lead: str, evidence: str, cause: str, action: str) -> str:
    return f"gap: {lead}\n  evidence: {evidence}\n  cause: {cause}\n  action: {action}"


def _out_of_profile_block(
    name: str, evidence_class: str, mechanism: Any, spec: ProfileSpec
) -> str:
    admitted = ", ".join(sorted(spec.admitted_evidence_classes))
    return (
        f"out_of_profile: {_signal_label(name)} — evidence class {evidence_class} "
        f"(mechanism {mechanism})\n"
        f"  evidence: mechanism={mechanism}, class={evidence_class}, "
        f"source=probe_evidence:{name}\n"
        f"  cause:    {spec.name} profile admits {{{admitted}}}; "
        f"{evidence_class} is {SIGNAL_CATALOG.get(name, ('R-??', 'unmapped'))[1]} evidence\n"
        f"  action:   rerun with a profile that admits {evidence_class} "
        f"({CLASS_MECHANISMS.get(evidence_class, 'unknown mechanism')}), or drop the payload "
        f"for a {spec.name} view"
    )


def _missing_evidence_block(name: str, status: str, spec: ProfileSpec) -> str:
    admitted = ", ".join(sorted(spec.admitted_evidence_classes))
    mechanisms = "; ".join(
        f"{cls}={CLASS_MECHANISMS.get(cls, 'unknown')}"
        for cls in sorted(spec.admitted_evidence_classes)
    )
    return _gap_block(
        f"{_signal_label(name)} requires evidence from classes {{{admitted}}}; supplied: {status}",
        f"signal in profile '{spec.name}' scope; status={status} produced no scoreable value",
        f"no admitted acquisition ({mechanisms}) was run for this checkpoint",
        f"supply admitted evidence for {name}, or rerun under a profile whose scope "
        f"excludes it (see PROFILE_REGISTRY scope_rationale)",
    )


def _class_not_established_block(name: str) -> str:
    return _gap_block(
        f"{_signal_label(name)} computed from measured source but evidence class "
        "not established",
        f"source_type=measured, evidence_class=not_established "
        f"(no probe_evidence bundle for {name})",
        "file-loaded artifacts carry no EvidenceClass stamp yet "
        "(loader stamping deferred — OQ-1)",
        "stamp provenance at acquisition (--acquire path) or accept diagnostic-grade standing",
    )


def _measured_zero_disclosure(name: str, spec: ProfileSpec, counted: bool) -> str:
    if counted:
        note = (
            f"counted as a measurement by profile '{spec.name}': coverage counted, "
            "contribution read through the frozen mapping (a measured zero is "
            "no high pressure, never absence)"
        )
    else:
        note = (
            f"NOT counted by profile '{spec.name}' (policy neutral_disclosed): "
            f"contributes the neutral prior; rerun with --profile optimization or "
            f"--profile paired to count it"
        )
    return f"measured_zero: {_signal_label(name)} — {note}"


def _zero_neutral_gap(name: str, spec: ProfileSpec) -> str:
    return _gap_block(
        f"{_signal_label(name)} measured_zero held neutral by profile '{spec.name}'",
        "measured all-zero payload; profile policy neutral_disclosed",
        "this profile's ontology class does not own measured-zero counting; "
        "legacy keeps the same neutral arithmetic for numeric identity",
        "rerun with --profile optimization or --profile paired to count the measurement",
    )


def _historical_mismatch_gap(name: str) -> str:
    return _gap_block(
        f"{_signal_label(name)} measured_zero under a historical profile is a class mismatch",
        "historical (class A) artifacts carry no live backward passes",
        "a measured zero can only arrive from instrumented acquisition, which class A "
        "excludes by definition",
        "route instrumented evidence to --profile optimization or --profile paired",
    )


def _paired_refusal_block() -> str:
    return _gap_block(
        "R-04 grad_weight_ratio under the paired profile requires an intervention record",
        "no --intervention-record supplied; no baseline/post measurement chain to observe",
        "the paired profile measures observed intervention response; without a record "
        "there is no pair, only a plan",
        "supply --intervention-record PATH written by the paired producers",
    )


def _paired_incomplete_gap() -> str:
    return _gap_block(
        "paired intervention record is not chain-complete",
        "baseline_measurements and post_measurements share no numeric gradient key",
        "a pair with no shared gradient measurement observes no intervention response; "
        "deltas ride as diagnostics, they do not synthesize a score",
        "re-run the paired producer so baseline and post share the gradient family",
    )


def _gradient_provenance_gap(model_revision: Any, model_name: str) -> str:
    if model_revision is None:
        detail = (
            "gradient provenance incomplete: model_revision and dataset_hash required"
        )
    else:
        detail = (
            f"gradient provenance identity mismatch: model_revision {model_revision!r} "
            f"does not match model being scored {model_name!r}"
        )
    return _gap_block(
        f"gradient-derived signal in profile scope fails the provenance gate: {detail}",
        "computed gradient-derived signal present in profile scope",
        "decision-grade claims about gradient evidence require provenance that names "
        "this model",
        "supply --gradient-provenance-file matching the scored model revision",
    )


def _chain_complete(record: InterventionRecord) -> bool:
    shared = set(record.baseline_measurements) & set(record.post_measurements)
    for key in shared:
        if "grad" not in key.lower():
            continue
        base = record.baseline_measurements[key]
        post = record.post_measurements[key]
        if isinstance(base, (int, float)) and isinstance(post, (int, float)):
            return True
    return False


def compute_profile_view(
    report: HeadroomReport,
    spec: ProfileSpec,
    *,
    intervention_record: InterventionRecord | None = None,
) -> ProfileView:
    """Compute the profile-aware additive view over an existing report.

    Evidence classes are read from ``report.metadata`` probe entries; absent
    classes are ``not_established`` and never guessed (INV-WSC-5). Legacy
    fields of ``report`` are read-only here: this function never mutates them.
    """
    probe_index = _probe_evidence_index(report.metadata)
    admitted = set(spec.admitted_signals)

    in_scope: list[str] = []
    excluded: list[tuple[str, str]] = []
    out_of_profile: list[str] = []
    gaps: list[str] = []
    disclosures: list[str] = []

    total = 0.0
    measured_weight = 0.0
    measured_sum = 0.0
    weighted_sum = 0.0
    unverified: list[str] = []
    weak_sampling: list[str] = []
    computed_gradient_signal = False

    for signal in report.signals:
        name = signal.signal_name
        entry = probe_index.get(name)
        evidence_class = _established_class(entry)
        if name not in admitted:
            reason = (
                f"profile '{spec.name}' scope is {spec.ontology_class}: "
                f"{name} is outside profile scope"
            )
            if signal.status == "measured_zero":
                disclosures.append(_measured_zero_disclosure(name, spec, counted=False))
                if spec.name == "historical":
                    gaps.append(_historical_mismatch_gap(name))
            if (
                evidence_class is not None
                and evidence_class not in spec.admitted_evidence_classes
            ):
                out_of_profile.append(
                    _out_of_profile_block(
                        name, evidence_class, _mechanism_of(entry), spec
                    )
                )
                reason += f"; established evidence class {evidence_class} not admitted"
            excluded.append((name, reason))
            continue
        if (
            evidence_class is not None
            and evidence_class not in spec.admitted_evidence_classes
        ):
            out_of_profile.append(
                _out_of_profile_block(name, evidence_class, _mechanism_of(entry), spec)
            )
            excluded.append(
                (
                    name,
                    f"established evidence class {evidence_class} is not admitted by "
                    f"profile '{spec.name}'",
                )
            )
            continue
        in_scope.append(name)
        if (
            evidence_class is None
            and signal.status == "computed"
            and signal.source_type == "measured"
        ):
            gaps.append(_class_not_established_block(name))
        if name in _GRADIENT_DERIVED_SIGNALS and signal.status in (
            "computed",
            "measured_zero",
        ):
            computed_gradient_signal = True
        if signal.status in _EXCLUDED_STATUSES:
            continue
        weight = DEFAULT_SIGNAL_WEIGHTS.get(name, 0.1)
        total += weight
        if signal.status == "measured_zero":
            counted = spec.measured_zero_policy == "count"
            disclosures.append(_measured_zero_disclosure(name, spec, counted))
            if not counted:
                weighted_sum += weight * _unmeasured_contribution(signal.status)
                if spec.name == "historical":
                    gaps.append(_historical_mismatch_gap(name))
                else:
                    gaps.append(_zero_neutral_gap(name, spec))
                continue
            zero_score = _score_signal(replace(signal, status="computed"))
            if zero_score is None:
                weighted_sum += weight * _unmeasured_contribution(signal.status)
                gaps.append(_missing_evidence_block(name, signal.status, spec))
                continue
            weighted_sum += weight * zero_score
            if signal.source_type == "measured":
                measured_weight += weight
                measured_sum += weight * zero_score
            _collect_gate_flags(signal, unverified, weak_sampling)
            continue
        score = _score_signal(signal)
        if score is None:
            weighted_sum += weight * _unmeasured_contribution(signal.status)
            gaps.append(_missing_evidence_block(name, signal.status, spec))
            continue
        weighted_sum += weight * score
        if signal.source_type == "measured":
            measured_weight += weight
            measured_sum += weight * score
        _collect_gate_flags(signal, unverified, weak_sampling)

    coverage = measured_weight / total if total > 0 else 0.0
    measured_score = measured_sum / measured_weight if measured_weight > 0 else 0.0
    lower_bound = measured_sum / total if total > 0 else 0.0
    upper_bound = (
        (measured_sum + (total - measured_weight)) / total if total > 0 else 0.0
    )
    composite = weighted_sum / total if total > 0 else 0.0
    state = _profile_evidence_state(total, measured_weight)

    diagnostics: dict[str, Any] = {}
    raw_diagnostics = report.metadata.get("gradient_diagnostics")
    if isinstance(raw_diagnostics, dict):
        diagnostics["gradient_diagnostics"] = raw_diagnostics

    decision_gaps = _profile_decision_gaps(
        report,
        spec,
        coverage,
        unverified,
        weak_sampling,
        computed_gradient_signal,
        intervention_record,
    )
    paired_no_record = spec.name == "paired" and intervention_record is None
    if paired_no_record:
        gaps.append(_paired_refusal_block())
    if (
        spec.name == "paired"
        and intervention_record is not None
        and not _chain_complete(intervention_record)
    ):
        gaps.append(_paired_incomplete_gap())

    composite_kind = (
        "measured" if state == EVIDENCE_STATE_FULL else "prior_mixed_expectation"
    )
    if paired_no_record:
        composite_kind = "prior_mixed_expectation"

    return ProfileView(
        profile=spec.name,
        in_scope_signals=tuple(in_scope),
        excluded_signals=tuple(excluded),
        measured_weight=measured_weight,
        total_in_scope_weight=total,
        coverage=coverage,
        measured_score=measured_score,
        lower_bound=lower_bound,
        upper_bound=upper_bound,
        composite=composite,
        composite_kind=composite_kind,
        evidence_state=state,
        decision_grade=not decision_gaps,
        measured_zero_disclosures=tuple(disclosures),
        out_of_profile_evidence=tuple(out_of_profile),
        gaps=tuple(gaps),
        diagnostics=diagnostics,
    )


def _collect_gate_flags(
    signal: SignalResult,
    unverified: list[str],
    weak_sampling: list[str],
) -> None:
    """Flag decision-grade hazards on a signal that produced a score. The
    predicate mirrors the legacy coverage gates, restricted to profile scope."""
    if signal.status != "computed":
        return
    if signal.source_type in ("synthetic", "fixture", "unknown", "estimated"):
        unverified.append(signal.signal_name)
    if signal.verification_status in ("unverified", "provenance_incomplete"):
        unverified.append(signal.signal_name)
    if signal.sampling_mode in ("single_tile", "unknown"):
        weak_sampling.append(signal.signal_name)


def _profile_evidence_state(total: float, measured: float) -> str:
    if total <= 0.0:
        return EVIDENCE_STATE_NO_APPLICABLE
    if measured <= 0.0:
        return EVIDENCE_STATE_INSUFFICIENT
    if measured < total:
        return EVIDENCE_STATE_PARTIAL
    return EVIDENCE_STATE_FULL


def _profile_decision_gaps(
    report: HeadroomReport,
    spec: ProfileSpec,
    coverage: float,
    unverified: list[str],
    weak_sampling: list[str],
    computed_gradient_signal: bool,
    intervention_record: InterventionRecord | None,
) -> list[str]:
    gaps: list[str] = []
    if coverage < _MIN_COVERAGE_FOR_DECISION_GRADE:
        gaps.append(
            f"coverage {coverage:.0%} below decision-grade threshold "
            f"{_MIN_COVERAGE_FOR_DECISION_GRADE:.0%}"
        )
    if unverified:
        gaps.append(
            f"unverified or estimated computed signals: {', '.join(sorted(set(unverified)))}"
        )
    if computed_gradient_signal:
        prov = report.metadata.get("gradient_provenance")
        prov_map: dict[str, Any] = prov if isinstance(prov, dict) else {}
        revision = prov_map.get("model_revision")
        dataset_hash = prov_map.get("dataset_hash")
        if revision is None or dataset_hash is None:
            gaps.append(_gradient_provenance_gap(None, report.model_name))
        elif revision != report.model_name:
            gaps.append(_gradient_provenance_gap(revision, report.model_name))
    if weak_sampling:
        gaps.append(
            f"non-full-matrix sampling on computed signals: {', '.join(sorted(set(weak_sampling)))}"
        )
    if spec.decision_grade_cap != "full":
        gaps.append(
            f"profile '{spec.name}' caps decision grade at diagnostic-only "
            "(claimed historical evidence is never decision-grade)"
        )
    if spec.name == "paired":
        if intervention_record is None:
            gaps.append("paired profile: no intervention record — nothing was observed")
        elif not _chain_complete(intervention_record):
            gaps.append("paired intervention record is not chain-complete")
    return gaps


def legacy_measured_zero_disclosures(report: HeadroomReport) -> list[str]:
    """Name every measured zero in the evidence of a completed report.

    Emitted on the legacy default path too (additive metadata key): the legacy
    composite keeps its neutral arithmetic for numeric identity, and this
    disclosure is what keeps that identity honest rather than silent — the
    status, the contribution, and the profiles that count it are all named.
    """
    lines: list[str] = []
    for signal in report.signals:
        label = _signal_label(signal.signal_name)
        if signal.status == "measured_zero":
            lines.append(
                f"measured_zero: {label} — status measured_zero; the legacy composite "
                "keeps the neutral prior 0.5 (numeric identity by release law); this "
                "IS a measurement: counted under --profile optimization or "
                "--profile paired"
            )
        elif isinstance(signal.data, list):
            zeros = [
                item
                for item in signal.data
                if getattr(item, "signal_status", None) == "measured_zero"
            ]
            if zeros:
                lines.append(
                    f"measured_zero: {label} — {len(zeros)} of {len(signal.data)} "
                    "layers measured all-zero; counted in the frozen cross-layer "
                    "mapping (read as no high pressure), never treated as absence"
                )
    return lines


def profile_gap_messages(view: ProfileView) -> list[str]:
    """Render gaps and out-of-profile evidence as honest-refusal lines.

    Domain contract: every block carries evidence, cause, and action. No exit
    codes appear here; the CLI adapter adds ``Exit:`` lines (INV-WSC-10).
    """
    lines: list[str] = []
    for block in (*view.gaps, *view.out_of_profile_evidence):
        lines.extend(block.splitlines())
    return lines


def profile_gap_lines_from_view_dict(view: Mapping[str, Any]) -> list[str]:
    """Flatten pre-rendered gap blocks from a serialized profile view.

    The blocks are rendered by the domain at view-computation time; the CLI
    adapter only flattens and prefixes them, so exit codes stay out of the
    domain (INV-WSC-10).
    """
    lines: list[str] = []
    for key in ("gaps", "out_of_profile_evidence"):
        blocks: object = view.get(key, ())
        if isinstance(blocks, (list, tuple)):
            for block in blocks:
                lines.extend(str(block).splitlines())
    return lines
