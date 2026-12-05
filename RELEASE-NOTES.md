# sia-hu 0.7.04 — Release Notes (final)
<!-- Integrated verbatim from /tmp/opencode/deliverables/RELEASE-NOTES.md at dfa0ed0 (2026-12-05, DOCUMENTARIAN).
     Cross-refs: RELEASE-READINESS.md (gate evidence), ARCHITECTURAL-DECISIONS.md (decision records),
     VERIFICATION-RESULTS.json (chain/coverage/golden figures), PUBLISH-RUNBOOK.md (operator procedure). -->

*2026-12-05. Final release of the 0.7.0 series. Supersedes 0.7.0b2. Promoted
from 0.7.0b3: the RC soaked, the one open item (E-1) closed post-RC, and the
content below ships unchanged.*

## Promotion to final

0.7.04 promotes the 0.7.0b3 release candidate. The open item at RC — **E-1**,
the on-device CUDA confirmation of the sliced-path peak upper bound (gap-13) —
closed post-RC at commit `749fa3e`: declared 4,194,304 B ≥ live CUDA transient
2,097,152 B, CPU contrast leg exact against the declared upper bound, CONFIRMED
on both legs, zero source changes. PEP 440 canonical: `0.7.04` publishes as
`0.7.4`; the release tag is `v0.7.04`.

Install: `pip install sia-hu==0.7.04` (carrier base) or
`pip install "sia-hu[headroom,gguf]==0.7.04"` (authority scoring). The index
serves the canonical `0.7.4`; the `==0.7.04` specifier normalizes to it.

## New CLI flags

- **`--profile {static,activity,optimization,paired,historical}`** — a WS-C
  measurement profile decides *which* signals and evidence classes count, what
  a measured zero contributes, and which honest-refusal gaps a run must name.
  It is a projection *over* the existing report: the legacy composite score is
  unchanged and byte-identical for the same inputs (golden-locked; the
  isolation suite carries its own falsifiability control). JSON gains the
  conditional keys `measurement_profile` and `profile_view`; the always-on
  legacy path gains `measured_zero_disclosures`.
- **`--intervention-record`** — required by the paired profile; running
  `--profile paired` without an intervention record is a refusal, not a silent
  zero.
- **`--capabilities` / `--capabilities-json`** — prints the acquisition
  capability registry (7 records) as a table or JSON payload.

## Five-state gradient evidence

R-04/R-08/R-09 statuses now distinguish five states instead of collapsing
them: `measured_zero`, `invalid_evidence`, `no_gradient`, plus the existing
computed/unsupported arms (additive; no existing status was renamed or
removed — `SignalResult.status` gains one 13th arm). Practically: an all-zero
gradient — the strongest dead-layer signal — is a *measured zero*, no longer
filed as absent evidence; nonfinite inputs are guarded before scoring;
an all-zero R-08 batch set reports `measured_zero` instead of a laundered
0/0 cosine. Tests that asserted the old zero-collapse behavior were replaced
because they encoded the defect.

## Paired verdict changes — honest migration note

Paired comparisons are now unit-aware, noise-proof, and gate-symmetric:
direction-oriented per-key aggregation with a conservative rollup (units are
never averaged across), an epsilon band so rounding noise cannot count as
improvement, SUPPORTED and REFUTED gated by the same bar, `INCONCLUSIVE` when
the metric direction is unknown, `coverage_gap` reported as such, and
comparisons blocked on missing fingerprint/checkpoint/coverage.

**Migration:** decision-grade runs that previously reported `SUPPORTED` may
now report `INCONCLUSIVE` — most often where the old verdict rested on
mixed-direction aggregation or noise-scale deltas, or where the metric
polarity was never declared. The stricter verdict is the defect being fixed;
declare `metric_direction` (or use a registry-resolved strategy) to recover
a decisive verdict. The top-level `metric_direction` field now states the
sole resolved polarity or `None` — no more hardcoded `lower_is_better`
fallback that could contradict the verdict. `observations["training_mode"]`
is renamed `observations["phase_mode"]` (a phase label for the most recent
governed measurement phase, not a model-mode claim).

## Evidence classes

`EvidenceProvenance` gains additive machine-readable fields:
`evidence_class` (`A`, `B`, `C1`–`C4`), `mechanism`, `backend_version`.
Classes are never guessed. Probe-originated evidence claiming
`exact_checkpoint` is rejected (I-2 guard). `EvidenceBundle` gains
`to_dict`/`from_dict` with a schema-version guard (mismatch raises `ValueError`
naming both versions); unserializable payloads raise `UnserializablePayloadError`
instead of being silently `repr`'d. Carrier `gradient_status` values are
validated against the vocabulary: unknown loads as `None` (never laundered,
never a crash) with `gradient_status_raw` retaining the original text.

## Capability statuses

The registry reports five statuses: `VERIFIED`, `AVAILABLE_BUT_UNTESTED`,
`UNSUPPORTED`, `BLOCKED`, `UNAVAILABLE`. A `VERIFIED` record cannot be
constructed without a pointer to an executed proof — the verification lie is
structurally impossible. Two paths are VERIFIED at this release
(instrumented forward capture; offline evidence-bundle import), each with its
retention tier (L0/L1/L2) recorded.

## Bounded weight sampling (with an honesty note)

Weight sampling draws row indices first and reads them back via `get_slice`
in contiguous runs: the read scales with the sample, not the population
(probe: declared peak 262,144 B vs 67,239,936 B fallback at 4096×4096 f32,
8 rows, seed 42 — sample contents identical across bounded, fallback, and
records-sibling paths, sha256-verified). A frozen `WeightSamplingRecord`
declares population, method, sample size, and `peak_bytes` with source
`"declared"`. The GGUF path now surfaces the honest full-dequantization peak
(`rows × cols × 4`) instead of pretending to be bounded.

**Honesty note:** on safetensors 0.8.0 `get_tensor` is lazy-mmap, so the
expected eager-copy peak did not reproduce as RSS (~5 MB call-retained on
both paths). What this release delivers is *contractual* boundedness plus
honest peak declaration — not a measured RSS win, and we do not claim one.

## Install matrix (clean-environment proofs, py3.13, no repo cwd, no PYTHONPATH)

| Install | Proven | Exit codes |
|---|---|---|
| wheel (base deps) | `import capture_proxy, model_headroom, sia`; `importlib.metadata.version('sia-hu')` → `0.7.0b3`; both resolvers `(0.7.0b3, fallback=False)`; `capture-proxy --help`, `sia --help`, `sia --version`, `model-headroom-paired --help` | all 0 |
| wheel (base deps) | `model-headroom --help`, `model-headroom-refusal --help` without extras | 1 — authority CLI needs `[headroom]` (module-level `huggingface_hub`); by design |
| wheel `[headroom,gguf]` | `python -m model_headroom --capabilities-json` parses (7 records); console script byte-identical to `-m`; `--capabilities` table; `--profile`/`--intervention-record` in help | all 0 |
| sdist `[headroom,gguf]` (fresh source build) | same imports, metadata, resolvers, capabilities — payload identical to the wheel install | all 0 |

The version-metadata fix is *proven by install*, not promised: before, the
evidence store queried a distribution name (`model_headroom`) that exists in
no wheel, so `PackageNotFoundError` forced the fallback literal to be the
active producer of every stamped version. After, the same fresh venv resolves
`sia-hu` metadata — and since `0.7.0b3` is served by no index, a resolved
`0.7.0b3` with `fallback=False` can only come from the installed artifact.
Stamps record which path produced them; a fallback stamp is now visibly a
fallback.
