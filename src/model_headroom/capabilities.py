"""Machine-readable capability discovery for the authority's acquisition paths.

One record per acquisition capability the authority can exercise. The registry
is the release's honest answer to "what can this authority actually measure
today, and what is the proof?": every status is assigned by evidence, never by
aspiration.

Status vocabulary (exact):

- ``VERIFIED``: an executed proof against the real target exists AND is
  codified as a re-provable test; the record carries a :class:`ProofPointer`
  (test name + artifact). A ``VERIFIED`` record without a proof pointer cannot
  be constructed — :meth:`CapabilityRecord.__post_init__` rejects it.
- ``AVAILABLE_BUT_UNTESTED``: the mechanism is implemented and reachable, and
  unit-level coverage exists, but no target-level executed proof is codified
  in this chain. One-off executed evidence may support availability; it is
  quoted in the workstream evidence, not promoted into the record.
- ``UNSUPPORTED``: the mechanism is not implemented in the repo; the record
  names what is missing. Mechanisms that exist are never marked this way.
- ``BLOCKED``: the mechanism is implemented but an environmental constraint
  blocks execution; the record names the constraint.
- ``UNAVAILABLE``: the capability's required inputs or artifacts are absent
  in this deployment; the record names them.

Retention tiers (the definitions the release's artifact story builds on):

- ``L0``: transient, in-run only — the measurement exists while the run does.
- ``L1``: persisted artifact, re-derivable — the evidence survives as an
  artifact and can be re-derived by re-running the acquisition.
- ``L2``: persisted + provenance-complete, publish-grade — the artifact
  carries a complete provenance record (source, revision, class, limitations).

Evidence classes are the mission taxonomy from
:mod:`model_headroom.acquire.provenance` (``A`` historical training evidence,
``B`` existing accessible artifact, ``C1`` inference-only observation,
``C2`` instrumented forward, ``C3`` instrumented backward, ``C4`` controlled
experiment) — reused, never cloned. A transport capability (offline import)
yields ``None``: the evidence class belongs to the stored evidence, and a
class is never guessed.

The requirement vocabulary is ``model_load``, ``gpu``, ``checkpoint_format``,
``network``. No record requires ``gpu``: every measurement path has an honest
CPU fallback (:mod:`model_headroom.device` resolves accelerator-preferred
with CPU fallback), so a GPU is an accelerator, never a precondition.

This module is dependency-free (stdlib plus the stdlib-only provenance types)
so it can be imported — and the CLI's capability surface served — without the
``[headroom]`` extra.
"""

from __future__ import annotations

import textwrap
from dataclasses import dataclass
from typing import Any, Literal

from model_headroom.acquire.provenance import EvidenceClass

#: Wire format version for :func:`capabilities_payload`. A consumer that does
#: not recognize the version must reject the payload rather than guess it.
CAPABILITIES_SCHEMA_VERSION = "1"

CapabilityStatus = Literal[
    "VERIFIED",
    "AVAILABLE_BUT_UNTESTED",
    "UNSUPPORTED",
    "BLOCKED",
    "UNAVAILABLE",
]

Requirement = Literal["model_load", "gpu", "checkpoint_format", "network"]

RetentionTier = Literal["L0", "L1", "L2"]

_STATUSES = frozenset[CapabilityStatus](
    {"VERIFIED", "AVAILABLE_BUT_UNTESTED", "UNSUPPORTED", "BLOCKED", "UNAVAILABLE"}
)

_EVIDENCE_CLASSES = frozenset[EvidenceClass]({"A", "B", "C1", "C2", "C3", "C4"})

_REQUIREMENTS = frozenset[Requirement](
    {"model_load", "gpu", "checkpoint_format", "network"}
)

_TIERS = frozenset[RetentionTier]({"L0", "L1", "L2"})


@dataclass(frozen=True)
class ProofPointer:
    """Pointer to the executed proof behind a ``VERIFIED`` record.

    Attributes:
        test: The test node that re-proves the capability (repo-relative
            path plus test name), so any consumer can re-execute the proof.
        artifact: What the executed proof produced — the measurement, the
            persisted artifact, or the captured output that the status rests
            on.
    """

    test: str
    artifact: str

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-safe dict of the pointer."""
        return {"test": self.test, "artifact": self.artifact}


@dataclass(frozen=True)
class CapabilityRecord:
    """One acquisition capability of the authority, with its evidence-based status.

    Attributes:
        capability_id: Stable identifier of the capability.
        status: The evidence-based status (see the module docstring for the
            exact vocabulary and the semantics of each value).
        evidence_class: The mission evidence class this capability yields, or
            ``None`` for a transport that preserves the stored class (never a
            guess).
        requires: The preconditions that must hold for the capability to run,
            from the requirement vocabulary.
        retention_tier: The retention class of the evidence this capability
            yields (``L0``/``L1``/``L2`` — see the module docstring).
        limitation: The honest limitation string: what the capability does and
            does not establish, including one-off executed evidence quoted for
            non-VERIFIED records.
        proof: The executed-proof pointer. Required exactly when ``status`` is
            ``VERIFIED``; ``None`` otherwise.
    """

    capability_id: str
    status: CapabilityStatus
    evidence_class: EvidenceClass | None
    requires: tuple[Requirement, ...]
    retention_tier: RetentionTier
    limitation: str
    proof: ProofPointer | None = None

    def __post_init__(self) -> None:
        """Enforce the registry's structural invariants at construction.

        Raises:
            ValueError: On an empty ``capability_id``, a status, evidence
                class, requirement, or retention tier outside the declared
                vocabularies, or a ``VERIFIED`` status without a proof
                pointer — a capability cannot claim verification it cannot
                point at an executed proof for.
        """
        if not self.capability_id:
            raise ValueError("capability_id must not be empty")
        if self.status not in _STATUSES:
            raise ValueError(
                f"capability {self.capability_id!r}: status {self.status!r} is "
                f"outside the declared vocabulary {sorted(_STATUSES)}"
            )
        if (
            self.evidence_class is not None
            and self.evidence_class not in _EVIDENCE_CLASSES
        ):
            raise ValueError(
                f"capability {self.capability_id!r}: evidence_class "
                f"{self.evidence_class!r} is outside the declared vocabulary "
                f"{sorted(_EVIDENCE_CLASSES)}"
            )
        unknown = [req for req in self.requires if req not in _REQUIREMENTS]
        if unknown:
            raise ValueError(
                f"capability {self.capability_id!r}: requirements {unknown} are "
                f"outside the declared vocabulary {sorted(_REQUIREMENTS)}"
            )
        if self.retention_tier not in _TIERS:
            raise ValueError(
                f"capability {self.capability_id!r}: retention_tier "
                f"{self.retention_tier!r} is outside the declared vocabulary "
                f"{sorted(_TIERS)}"
            )
        if self.status == "VERIFIED" and self.proof is None:
            raise ValueError(
                f"capability {self.capability_id!r} claims VERIFIED without a "
                "proof pointer: VERIFIED requires an executed proof (test name "
                "+ artifact); restore the strongest status the evidence "
                "supports or record the missing proof operation"
            )

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-safe dict of the record (stable schema)."""
        return {
            "capability_id": self.capability_id,
            "status": self.status,
            "evidence_class": self.evidence_class,
            "requires": list(self.requires),
            "retention_tier": self.retention_tier,
            "limitation": self.limitation,
            "proof": self.proof.to_dict() if self.proof is not None else None,
        }


CAPABILITIES: tuple[CapabilityRecord, ...] = (
    CapabilityRecord(
        capability_id="static_weight_scan",
        status="AVAILABLE_BUT_UNTESTED",
        evidence_class="B",
        requires=("checkpoint_format",),
        retention_tier="L1",
        limitation=(
            "Reads weight matrices directly from the checkpoint artifact "
            "(models/loader.py, models/gguf_loader.py, "
            "models/safetensors_sampling.py, acquire/layout.py); the evidence "
            "is re-derivable from the persisted checkpoint, hence tier L1. "
            "Exercised by the unit suite against synthetic fixtures "
            "(model_headroom/tests/test_loader.py, test_gguf_loader.py, "
            "test_safetensors_sampling.py — green in this chain); no "
            "real-checkpoint scan is codified as a release proof. One-off "
            "executed 2026-12-05 against Qwen2.5-VL-3B-Instruct as supporting "
            "evidence: weight map 824 tensors, layout prefix='model' "
            "container='mlp' 36 layers, sampled model.layers.0.mlp.gate_proj "
            "(64, 2048) from parent (11008, 2048). GGUF sub-path requires the "
            "[gguf] extra (installed in the verify env; unit-covered)."
        ),
    ),
    CapabilityRecord(
        capability_id="instrumented_forward",
        status="VERIFIED",
        evidence_class="C2",
        requires=("model_load", "checkpoint_format"),
        retention_tier="L0",
        limitation=(
            "Native torch forward hooks via the existing acquire machinery "
            "(acquire/activations.capture_ffn_channel_stats): streaming "
            "per-channel FFN statistics, O(channels) memory, raw activation "
            "tensors never retained, hooks always removed. Targets dense "
            "SwiGLU-style FFN containers exposing gate_proj/up_proj; MoE "
            "expert interiors are outside this slice. CPU is an honest "
            "fallback and the device is recorded per run (no record requires "
            "gpu). Measurement is transient in-run (tier L0): no persistence "
            "machinery for raw activations is added by this workstream."
        ),
        proof=ProofPointer(
            test=(
                "model_headroom/tests/test_capabilities_real_model.py::"
                "test_native_forward_hooks_capture_real_activations"
            ),
            artifact=(
                "In-run FFNChannelStats capture on Qwen2.5-VL-3B-Instruct: "
                "108 measurement points across 36 FFN containers x "
                "{gate, up, down} from one real tokenized forward; device "
                "recorded by the test"
            ),
        ),
    ),
    CapabilityRecord(
        capability_id="instrumented_backward",
        status="AVAILABLE_BUT_UNTESTED",
        evidence_class="C3",
        requires=("model_load", "checkpoint_format"),
        retention_tier="L0",
        limitation=(
            "Autograd gradient capture through the probe machinery "
            "(acquire/probes.py mechanism pytorch_backward); gradients are "
            "transient in-run (tier L0). One-off executed 2026-12-05 on "
            "Qwen2.5-VL-3B-Instruct as supporting evidence: LM loss "
            "3.290992, forward 0.4s + backward 0.1s on cuda, 434/824 params "
            "finite-grad (vision-tower params do not participate in a "
            "text-only forward), peak host RSS 4866 MiB, CUDA peak allocated "
            "14755 MiB. Not codified as a repeatable-cheap test: a real-model "
            "backward is minutes-scale on CPU and the release chain stays "
            "repeatable-cheap."
        ),
    ),
    CapabilityRecord(
        capability_id="controlled_experiment",
        status="AVAILABLE_BUT_UNTESTED",
        evidence_class="C4",
        requires=("model_load", "checkpoint_format"),
        retention_tier="L1",
        limitation=(
            "Bounded optimizer-step probe "
            "(acquire/optimization.run_optimization_probe, mechanism "
            "pytorch_one_step): budget-enforced forward/backward/step on a "
            "disposable in-memory copy; the source checkpoint is never "
            "modified. The result packages as an EvidenceBundle and persists "
            "through the existing EvidenceStore machinery (tier L1, "
            "re-derivable by re-running the probe). One-off executed "
            "2026-12-05 on Qwen2.5-VL-3B-Instruct as supporting evidence: "
            "status=completed in 48.5s, 434/824 finite-grad, 367 params "
            "displaced after one SGD step at lr=1e-3 (bf16 sub-ulp rounding "
            "explains the non-movers), max displacement 0.3047, budget "
            "consumed {1 load, 1 forward, 1 backward}, peak host RSS 4869 "
            "MiB. Not codified as a repeatable-cheap test: a real-model step "
            "is ~1 minute on GPU and minutes-scale on CPU."
        ),
    ),
    CapabilityRecord(
        capability_id="offline_evidence_import",
        status="VERIFIED",
        evidence_class=None,
        requires=(),
        retention_tier="L1",
        limitation=(
            "Re-imports persisted evidence bundles via "
            "EvidenceBundle.from_dict (bundle_schema_version '1', "
            "BUNDLE_SCHEMA_VERSION at 0dd5f99) through the EvidenceStore at "
            "0dd5f99; the persisted bundle is re-derivable (tier L1). This is "
            "a transport: the evidence class belongs to the stored evidence "
            "and is preserved exactly, so this record yields None — a class "
            "is never guessed. Payload round-trips as JSON: a stored tuple "
            "field returns as a list, which is the truth of the wire format."
        ),
        proof=ProofPointer(
            test=(
                "model_headroom/tests/test_capabilities.py::"
                "TestOfflineImportProof::"
                "test_persisted_bundle_reimports_in_fresh_process"
            ),
            artifact=(
                "EvidenceStore artifact (type 'evidence_bundle') persisted "
                "from synthetic evidence and rehydrated by from_dict in a "
                "fresh torch-blocked subprocess; every carried field "
                "(signal_name, provenance_class, evidence_class, mechanism, "
                "limitations, payload) asserted by the test"
            ),
        ),
    ),
    CapabilityRecord(
        capability_id="published_loss_evidence",
        status="AVAILABLE_BUT_UNTESTED",
        evidence_class="B",
        requires=("network",),
        retention_tier="L2",
        limitation=(
            "Metadata-first Hub acquisition (acquire/published.py): lists the "
            "repo tree, downloads ONLY the chosen small artifact, never the "
            "weights, refuses non-HTTPS, and degrades every failure to an "
            "honest 'unavailable' bundle — nothing is ever fabricated. The "
            "bundle is persisted with complete provenance (source URL, "
            "revision, class, limitations), hence tier L2 (publish-grade). "
            "The mapping is unit-tested offline "
            "(model_headroom/tests/test_acquire_published.py). Network path "
            "executed one-off 2026-12-05 as supporting evidence: "
            "huggingface.co reachable; moeshawky/rae-005-research-evidence "
            "degraded honestly to unavailable (HTTP 401 Unauthorized); "
            "moeshawky/RockAndEgg-313M-v2 listed 14 files with no "
            "training-history artifact and degraded honestly to unavailable. "
            "No codified network test exists by workstream law (tests stay "
            "network-free). Lineage authentication is an operator attestation "
            "and is never inferred."
        ),
    ),
    CapabilityRecord(
        capability_id="behavioral_inference",
        status="AVAILABLE_BUT_UNTESTED",
        evidence_class="C1",
        requires=(),
        retention_tier="L1",
        limitation=(
            "Input/output-only behavioral probes "
            "(acquire/behavioral.run_behavioral_probe) against an injectable "
            "InferenceClient — never exposes internals (gradients, "
            "activations). The result packages as an EvidenceBundle and "
            "persists through the existing EvidenceStore machinery (tier L1). "
            "Exercised against MockInferenceClient in the unit suite "
            "(model_headroom/tests/test_behavioral_probes.py); a real "
            "endpoint (SGLang, vLLM, or any submit() client) is a serving "
            "process outside this package, so no real-endpoint proof is "
            "codified here."
        ),
    ),
)


def capabilities_payload() -> dict[str, Any]:
    """Return the machine-readable registry payload (stable schema).

    Output:
        A dict with the ``schema_version`` literal and one entry per record
        in :data:`CAPABILITIES`, in registry order. JSON-safe: every value is
        a JSON primitive, list, or nested dict.
    """
    return {
        "schema_version": CAPABILITIES_SCHEMA_VERSION,
        "capabilities": [record.to_dict() for record in CAPABILITIES],
    }


def render_capabilities_table() -> str:
    """Render the registry as a human-readable table.

    Output:
        A multi-line string: a header, one row per record (id, status,
        evidence class, tier, requirements), the VERIFIED proof pointers, and
        the limitation of every record wrapped for reading.
    """
    lines: list[str] = [
        f"ACQUISITION CAPABILITIES — schema {CAPABILITIES_SCHEMA_VERSION!r}",
        "",
        f"{'capability':<24}{'status':<24}{'class':<7}{'tier':<6}requires",
    ]
    for record in CAPABILITIES:
        evidence = record.evidence_class if record.evidence_class is not None else "-"
        requires = ", ".join(record.requires) if record.requires else "-"
        lines.append(
            f"{record.capability_id:<24}{record.status:<24}{evidence:<7}"
            f"{record.retention_tier:<6}{requires}"
        )

    verified = [record for record in CAPABILITIES if record.proof is not None]
    if verified:
        lines.append("")
        lines.append("VERIFIED proofs:")
        for record in CAPABILITIES:
            proof = record.proof
            if proof is None:
                continue
            lines.append(f"  {record.capability_id}:")
            lines.append(f"    test: {proof.test}")
            lines.append(f"    artifact: {proof.artifact}")

    lines.append("")
    lines.append("Limitations:")
    for record in CAPABILITIES:
        wrapped = textwrap.fill(
            record.limitation, width=100, initial_indent="  ", subsequent_indent="  "
        )
        lines.append(f"  {record.capability_id}:")
        lines.append(wrapped)
    return "\n".join(lines)
