# Headroom signals — R-01 through R-09

**Purpose:** Reference for every headroom signal: what each measures, its scope
(universal vs MoE-only vs diagnostic), how it is computed, and where it lives in the
code. Cross-references `architecture/authority-carrier.md` (signal ownership) and
`concepts/frozen-contracts.md` (frozen dataclass contracts). No Python code changes
are proposed here.

---

## Signal overview

| ID | Name | Scope | Measures | Computed by |
|----|------|-------|----------|-------------|
| R-01 | Loss Saturation | Universal | Training loss plateau detection | `signals/loss_saturation.py:analyze_loss_saturation()` |
| R-02 | Growth Factor | Universal | Quadratic loss fit, crossover detection | `signals/growth_factor.py:analyze_growth_factor()` |
| R-03 | Effective Rank | Universal | SVD-based spectral entropy of weight matrices | `signals/effective_rank.py:compute_effective_rank()` |
| R-04 | Gradient/Weight Ratio | Universal | Norm ratio, z-score computation | `signals/grad_weight_ratio.py:analyze_grad_weight_ratios()` |
| R-05 | Dead Neurons | Universal | Near-zero activation channel detection | `signals/dead_neurons.py:analyze_dead_neurons()` |
| R-06 | Load Balance | MoE only | Router entropy / balance ratio | `signals/load_balance.py:analyze_load_balance()` |
| R-07 | Specialization | MoE only | Pairwise expert cosine similarity | `signals/specialization.py:analyze_specialization()` |
| R-08 | Gradient Coherence | Diagnostic (opt-in) | Cross-batch gradient cosine similarity | `signals/gradient_coherence.py:compute_gradient_coherence()` |
| R-09 | Gradient Effective Rank | Diagnostic (opt-in) | SVD rank analysis of gradient matrices | `signals/gradient_effective_rank.py:compute_gradient_effective_rank()` |

**7 core signals** always run. **2 diagnostic signals** (R-08, R-09) run only with
`--gradient-diagnostics` and never affect the headroom composite score.

---

## R-01 — Loss Saturation

**Scope:** Universal (requires training dynamics data: `tokens_trained` +
`validation_loss` pairs).

**What it measures:** Whether the training loss curve has plateaued — slope
computation and plateau detection over a loss curve. Handles insufficient data
gracefully.

**Data source:** `--loss-curve loss.json` (LossDataPoint: `{tokens_trained: int,
validation_loss: float}`). Inference traffic carries neither `tokens_trained` nor
`validation_loss` — this signal is training-telemetry only.

**Sidecar key:** `loss_saturation` (reserved null in the sidecar; not emitted by
capture-proxy).

---

## R-02 — Growth Factor

**Scope:** Universal (requires training dynamics data: `compute_flops` +
`model_params` + `measured_loss` triplets).

**What it measures:** Quadratic loss fit over isoFLOP points, crossover detection,
alpha computation. Uses Cramer's rule — numerically unstable for large datasets
(documented gotcha).

**Data source:** `--isoflop isoflop.json` (IsoFLOPPoint: `{compute_flops: float,
model_params: int, measured_loss: float}`). Training-telemetry only.

**Sidecar key:** `growth_factor` (reserved null in the sidecar; not emitted by
capture-proxy).

---

## R-03 — Effective Rank

**Scope:** Universal (requires weight tensors).

**What it measures:** SVD-based spectral entropy of the tile's weight matrix —
how much of the tile's own rank ceiling is actually used. The result field is
`percentage_of_full_rank` = `exp(spectral_entropy) / singular_values_count`, with
`singular_values_count = min(tile_rows, tile_cols)` (`singular_values_count` field at
`models/types.py:207`; the computation and final return at
`signals/effective_rank.py:119-159`).

The percentage is TILE-relative, never parent-level fidelity. `coverage` and
`parent_shape` carry the tile-vs-parent relation
(`signals/effective_rank.py:151-159`), and the human report prints both — tile
rank/tile ceiling with percentage, plus parent ceiling and coverage beside it.
A high tile percentage inside a low-coverage parent is expected, not a
contradiction: a 40-row tile of a rank-40 parent reads 80.6%; of a rank-5120
parent, 99.97%. Do not present the percentage as parent-level fidelity.

**Data source:** `--weight-pairs-file` (a JSON file of weight/gradient pairs
carrying `gradient`, `weight`, and `layer_name` — `load_weight_pairs_from_json`,
`models/loader.py:385`; `GradientWeightPair` fields at `models/types.py:90-98`) AND, since the GGUF path
landed, `--model-path` producing `weight_samples` (weights only — never
presented as gradient data). The sampler covers both a `.gguf` file
(`models/ternary_sampling.py`) and a safetensors checkpoint directory
(`models/safetensors_sampling.py`); both seed the row selection, keep the full
column dimension, cap the row count, and report the FULL parent shape so
coverage is computed against the parent matrix rather than the sample.

**Sidecar key:** `effective_rank` — emitted by the sidecar alongside `load_balance` (metadata-only artifact) and `specialization`; `dead_neurons`, `loss_saturation`, and `growth_factor` remain reserved-null (`src/capture_proxy/headroom.py:1417-1453`).
Weight tensors come from the checkpoint via safetensors.

**Byte cap interaction:** `CAPTURE_HEADROOM_MAX_BYTES` truncates rows of wide
tensors (e.g. 256M cap on 5120×17408 → 3855-row truncation). The sidecar emits
`parent_shape` + `sampling_mode` so the authority can report coverage rather than
silently re-denominating.

---

## R-04 — Gradient/Weight Ratio

**Scope:** Universal (requires weight + gradient pairs).

**What it measures:** Gradient norm / weight norm ratio, z-score computation,
high-pressure thresholding. `grad_weight_ratio` returns a list (not a single
report); `scoring.py` treats `data` as iterable for this signal.

**Data source:** `--weight-pairs-file weights.json` with gradient arrays.

**Sidecar key:** `grad_weight_ratio` — weight-only pairs carry `gradient: null`, so
this reports `signal_status: "no_gradient"` with a null ratio rather than scoring
absent evidence.

---

## R-05 — Dead Neurons

**Scope:** Universal (requires activation data).

**What it measures:** Activity-based dead/inactive channel detection — fraction of
neurons whose maximum absolute activation across all batch and token positions is
exactly 0 (never fires). Signed mean activation is NOT used as the dead criterion,
so negative-but-active channels are never misclassified as dead. Reports three
separate statistics: dead/inactive channels, negative-mean channels, and
never-active channels. Threshold application and index extraction.

**Data source:** `--mlp-activations-file activations.json` or `--activations
expert_activations.json` (ExpertActivationData: `layers: dict[str, dict[str, int]]`
plus metadata).

**Sidecar key:** `dead_neurons` (reserved null; needs forward hooks on inference
traffic — not yet produced by capture-proxy).

---

## R-06 — Load Balance

**Scope:** MoE only. On dense models, the orchestrator emits status `single_expert`
(`analysis/orchestrator.py:564-574` runs `analyze_load_balance` with
`num_experts_architectural=1`; `signals/load_balance.py:84-90` returns
`signal_status="single_expert"` with `balance_ratio=None`). `single_expert` and
`not_applicable` are treated identically by the composite — both are excluded from the
numerator and denominator (`analysis/scoring.py:56,170`) — but the code's emitted label
on dense is `single_expert`, not `not_applicable` (defect D-7 in
`PROJECT-ROADMAP.md`; docs/code label drift). Weights renormalize over remaining signals.

**What it measures:** Router entropy / balance ratio — per-expert integer counts
per layer. Entropy computation, balance ratio, ideal entropy.

**Data source:** `--activations expert_activations.json` — requires a per-expert
routing histogram, observable only from inference traffic with routing visibility.
`moe_expert_profiler.py` does not exist in either repo (documented producer gap).

**Sidecar key:** `load_balance` (reserved null; needs routing histogram —
`CAPTURE_ROUTED_EXPERTS` sidecar is the planned producer path).

**Denominator:** Architectural expert count (not fed count), per fix D4/D5 — a
collapsed router scoring 1-of-8 experts reports `computed` with low ratio, not
`single_expert`.

---

## R-07 — Specialization

**Scope:** MoE only. On dense models, the orchestrator emits status `single_expert`
(`analysis/orchestrator.py:593-601` runs `analyze_specialization` with an empty
`ExpertWeights`; `signals/specialization.py:60,96` return
`signal_status="single_expert"`). `single_expert` and `not_applicable` are scored
identically — excluded from numerator and denominator (`analysis/scoring.py:56,170`) —
but the code's emitted label on dense is `single_expert`, not `not_applicable`
(defect D-7; docs/code label drift).

**What it measures:** Pairwise expert cosine similarity, collapse detection. Uses
worst-case as representative (same as dead_neurons).

**Data source:** `--expert-weights-file experts.json` (expert weight vectors). Weak
offline — activation-weighted specialization needs inference.

**Sidecar key:** `specialization` — emitted since 0.7.04 from the capture's expert weights when the layer has ≥2 experts (`src/capture_proxy/headroom.py:1433-1445`); the activation-weighted variant remains offline.

---

## R-08 — Gradient Coherence (diagnostic)

**Scope:** Diagnostic, opt-in with `--gradient-diagnostics`. Never affects the
headroom score.

**What it measures:** Cross-batch gradient cosine similarity.

**Data source:** `--gradient-provenance-file grad_provenance.json` with weight-pair
files carrying gradients.

---

## R-09 — Gradient Effective Rank (diagnostic)

**Scope:** Diagnostic, opt-in with `--gradient-diagnostics`. Never affects the
headroom score.

**What it measures:** SVD rank analysis of gradient matrices.

**Data source:** `--gradient-provenance-file grad_provenance.json` with weight-pair
files carrying gradients.

---

## Signal status values

`SignalResult.status` is a **12-value literal** at `models/types.py:316-329`:
`computed, skipped, not_applicable, single_expert, expert_count_unknown, error,
insufficient_data, degenerate, poor_fit, zero_weight, no_gradient, invalid_evidence`.
(A per-signal `signal_status` on the individual report dataclasses is a narrower subset;
the composite reads the `SignalResult.status` wrapper.) Scoring treatment
(`analysis/scoring.py:53-66,170,182-190`):

| Status | Meaning | Scored as |
|--------|---------|-----------|
| `computed` | Signal successfully computed | Real value in [0.0, 1.0] |
| `skipped`, `insufficient_data`, `no_gradient`, `expert_count_unknown` | No scoreable evidence obtained | 0.5 (neutral prior) in composite |
| `error`, `degenerate`, `poor_fit`, `invalid_evidence`, `zero_weight` | Computation attempted but unusable | 0.0 |
| `not_applicable`, `single_expert` | Architecturally excluded | Excluded from numerator and denominator |

**Skipped ≠ not_applicable ≠ single_expert.** Skipped (and other no-evidence statuses)
score 0.5 (neutral). `not_applicable` and `single_expert` are excluded from the composite
entirely. On dense models the code emits `single_expert` for R-06/R-07
(`analysis/orchestrator.py:564-601`), NOT `not_applicable` — the two labels score the
same (both excluded), but the emitted label is `single_expert` (defect D-7). The composite
is then computed over the 5 universal signals only.

---

## Cross-references

- `architecture/authority-carrier.md` — which repo owns each signal
- `architecture/contract.md` — sidecar signal keys, reserved keys
- `concepts/frozen-contracts.md` — frozen dataclass types for each signal result
- `concepts/provenance.md` — source_type / verification_status for measured vs synthetic
- `guides/model-headroom.md` — how to run analysis with each signal
- `reference/env-vars.md` -- `CAPTURE_HEADROOM*` env vars controlling sidecar emission
