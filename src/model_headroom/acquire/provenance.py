"""Provenance types for evidence acquired from external or local sources.

Defines the authority-side provenance vocabulary for the evidence-acquisition
package. The seven-value ``ProvenanceClass`` taxonomy is the binding contract:
it separates evidence that *is* the checkpoint (``exact_checkpoint``) from
evidence about a known training ancestor (``authenticated_ancestor``), from
evidence that merely shares context (``published_context``,
``related_comparison``), from measurements made locally on the checkpoint
(``locally_measured``), from estimates (``estimated``), and from the honest
absence of evidence (``unavailable``).

``EvidenceProvenance`` is a frozen dataclass — immutable, exactly like the
other authority type contracts in :mod:`model_headroom.models.types`. It is
deliberately a *new* dataclass: existing frozen dataclasses in
``models/types.py`` are never edited.

``EvidenceBundle`` pairs a signal name, its provenance, and an opaque
``payload``. The payload is typed ``Any`` by design — each signal consumes a
different evidence shape (a list of ``LossDataPoint``, a weight matrix, a
per-channel statistic table) and the bundle must not force a single shape on
all of them. The signal that reads the bundle is responsible for validating
the payload; the bundle only asserts *where the evidence came from*.

This module is dependency-free (stdlib only) so it can be imported without the
``[headroom]`` extra.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, cast

if TYPE_CHECKING:
    from collections.abc import Mapping

ProvenanceClass = Literal[
    "exact_checkpoint",
    "authenticated_ancestor",
    "related_comparison",
    "published_context",
    "locally_measured",
    "estimated",
    "unavailable",
]

#: Machine-readable evidence class (mission taxonomy). Orthogonal to
#: ``ProvenanceClass``: that answers *where the record came from*, this answers
#: *what kind of acquisition could produce it*.
EvidenceClass = Literal["A", "B", "C1", "C2", "C3", "C4"]

#: Wire format version for ``EvidenceBundle.to_dict``/``from_dict``. A document
#: whose ``bundle_schema_version`` does not match is rejected with a ValueError
#: naming both versions.
BUNDLE_SCHEMA_VERSION = "1"


@dataclass(frozen=True)
class EvidenceProvenance:
    """Provenance record for one piece of acquired evidence.

    Attributes:
        provenance_class: The seven-value taxonomy class. ``unavailable`` is
            the honest answer when no evidence could be obtained — it is a
            valid, non-fabricated state, not an error to hide.
        source_url: URL the evidence was read from, when it came from a
            remote source (e.g. a Hugging Face Hub resolve URL).
        source_revision: The repo revision/commit the source was pinned to.
        source_sha256: SHA-256 of the exact artifact bytes, when recorded.
        acquisition_method: How the evidence was obtained, e.g.
            ``"local_safetensors"``, ``"hub_metadata_tree"``,
            ``"transformers_forward_hook"``.
        artifact_path: Local path or in-repo path of the artifact, when any.
        retrieved_at: ISO-8601 UTC timestamp of when the evidence was read.
        applicability: Human-readable statement of what this evidence DOES and
            DOES NOT establish. A training loss is not a validation loss; this
            field is where that distinction is said out loud.
        limitations: Exact, machine-readable list of the limits of this
            evidence (e.g. which quantity was NOT available).
        assumptions: The assumptions the acquisition made (e.g. "token count
            derived as steps*batch*max_len because tokens were not logged").
        evidence_class: Machine-readable mission class. ``"A"`` historical
            training evidence, unrecoverable today; ``"B"`` existing accessible
            artifact (published logs, committed runs); ``"C1"`` inference-only
            observation; ``"C2"`` instrumented forward pass; ``"C3"``
            instrumented backward pass; ``"C4"`` controlled experiment (an
            intervention such as one optimizer step). Producer mapping for
            probe mechanisms: ``behavioral_inference``->C1,
            ``pytorch_forward``/``activation_streaming``->C2,
            ``pytorch_backward``->C3, ``pytorch_one_step``->C4,
            ``existing_artifact``->B. ``None`` means the class was not
            established by the acquisition — it is never guessed.
        mechanism: The probe mechanism that produced this record, lifted out of
            the ``"probe:<mechanism>"`` prose of ``acquisition_method`` into a
            typed field (one of the ``probes.ProbeMechanism`` values). ``None``
            for non-probe acquisitions or when the mechanism is not stated.
        backend_version: Serving-backend version that produced this record, as
            the authority-side mirror of the carrier's ``runtime_settings``
            version. ``None`` when no serving backend was involved (in-process
            measurement, published artifact).
    """

    provenance_class: ProvenanceClass
    source_url: str | None = None
    source_revision: str | None = None
    source_sha256: str | None = None
    acquisition_method: str = ""
    artifact_path: str | None = None
    retrieved_at: str | None = None
    applicability: str = ""
    limitations: tuple[str, ...] = ()
    assumptions: tuple[str, ...] = ()
    evidence_class: EvidenceClass | None = None
    mechanism: str | None = None
    backend_version: str | None = None


@dataclass(frozen=True)
class EvidenceBundle:
    """A unit of acquired evidence: signal name + provenance + payload.

    Serializes through :meth:`to_dict` / :meth:`from_dict` with an explicit
    ``bundle_schema_version``; a stored document whose version does not match
    is rejected by ``from_dict`` naming both versions. ``from_dict`` decodes
    provenance back into tuples; the payload is returned exactly as decoded
    (JSON has no tuples: a round-tripped tuple field is a list, which is the
    truth of the wire format, not a corruption).

    Attributes:
        signal_name: The headroom signal this evidence feeds (e.g.
            ``"loss_saturation"`` for R-01).
        provenance: Where the evidence came from and what it does/does not
            establish.
        payload: The evidence itself, in whatever shape the target signal
            consumes. Typed ``Any`` because the payload shape is
            signal-specific; the consuming signal validates it. ``None`` when
            ``provenance.provenance_class`` is ``"unavailable"``.
    """

    signal_name: str
    provenance: EvidenceProvenance
    payload: Any

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-safe dict carrying the bundle schema version."""
        prov = self.provenance
        return {
            "bundle_schema_version": BUNDLE_SCHEMA_VERSION,
            "signal_name": self.signal_name,
            "provenance": {
                "provenance_class": prov.provenance_class,
                "source_url": prov.source_url,
                "source_revision": prov.source_revision,
                "source_sha256": prov.source_sha256,
                "acquisition_method": prov.acquisition_method,
                "artifact_path": prov.artifact_path,
                "retrieved_at": prov.retrieved_at,
                "applicability": prov.applicability,
                "limitations": list(prov.limitations),
                "assumptions": list(prov.assumptions),
                "evidence_class": prov.evidence_class,
                "mechanism": prov.mechanism,
                "backend_version": prov.backend_version,
            },
            "payload": self.payload,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> EvidenceBundle:
        """Rebuild a bundle from ``to_dict`` output.

        The three additive optional keys — ``evidence_class``, ``mechanism``,
        ``backend_version`` — default to ``None`` when absent, so a hand-built
        v1-shaped document predating them loads; every other provenance key is
        indexed directly and a missing one fails loudly (G14 round-2 C-1).

        Raises:
            ValueError: If ``bundle_schema_version`` is missing or does not
                match ``BUNDLE_SCHEMA_VERSION`` — the error names both the
                expected and the received version.
            KeyError: If a required provenance key (e.g. ``provenance_class``)
                is absent.
        """
        received = data.get("bundle_schema_version")
        if received != BUNDLE_SCHEMA_VERSION:
            msg = (
                "evidence bundle schema_version mismatch: expected "
                f"{BUNDLE_SCHEMA_VERSION!r}, got {received!r}"
            )
            raise ValueError(msg)
        raw = cast("Mapping[str, Any]", data["provenance"])
        provenance = EvidenceProvenance(
            provenance_class=cast("ProvenanceClass", raw["provenance_class"]),
            source_url=cast("str | None", raw["source_url"]),
            source_revision=cast("str | None", raw["source_revision"]),
            source_sha256=cast("str | None", raw["source_sha256"]),
            acquisition_method=cast("str", raw["acquisition_method"]),
            artifact_path=cast("str | None", raw["artifact_path"]),
            retrieved_at=cast("str | None", raw["retrieved_at"]),
            applicability=cast("str", raw["applicability"]),
            limitations=tuple(cast("list[str]", raw["limitations"])),
            assumptions=tuple(cast("list[str]", raw["assumptions"])),
            evidence_class=cast("EvidenceClass | None", raw.get("evidence_class")),
            mechanism=cast("str | None", raw.get("mechanism")),
            backend_version=cast("str | None", raw.get("backend_version")),
        )
        return cls(
            signal_name=cast("str", data["signal_name"]),
            provenance=provenance,
            payload=data["payload"],
        )
