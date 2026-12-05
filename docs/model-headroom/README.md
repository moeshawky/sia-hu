# model_headroom

Model Headroom Analyzer — 7 core signals + 2 opt-in gradient diagnostics for training headroom on MoE and dense models. Python package, strict types, 25 frozen dataclasses in `models/types.py` (27 including the 2 in `acquire/provenance.py`).

## Installation

```bash
# From the repo root (sia-hu) — the package has no pyproject.toml of its own
pip install -e .
pip install -e ".[dev]"   # pytest / mypy / ruff / pre-commit
pip install -e ".[gguf]"  # optional: GGUF model support
pip install -e ".[headroom]"   # torch / numpy / safetensors
pip install -e ".[dev,headroom,gguf]"   # everything
```

Requires Python ≥3.12, `torch>=2.15`, `numpy>=2.5.4`. Package version 0.7.05 (`pyproject.toml:7`; there is no separate `__version__` in `src/model_headroom/__init__.py` — the single project version is authoritative).
`pip install -e .` alone installs the carrier-free base package; the heavy
scoring deps live in the `headroom` extra, which is what keeps a carrier-only
install from pulling torch. Entry points: `model-headroom`, `model-headroom-refusal`.

## Usage

```bash
model-headroom --model-name NAME --model-path /path/to/model [OPTIONS]
```

Architecture is auto-detected from the model config. Override with `--architecture {auto,moe,dense}`:

```bash
model-headroom --model-name llama-7b --model-path /models/llama-7b --architecture dense
model-headroom --model-name mixtral-8x7b --model-path /models/mixtral --architecture moe
```

### Optional data files (provenance-aware scoring)

```bash
# Training dynamics
model-headroom --model-name NAME --model-path PATH \
  --loss-curve loss.json \
  --isoflop isoflop.json

# Pre-extracted tensors
model-headroom --model-name NAME --model-path PATH \
  --weight-pairs-file weights.json \
  --mlp-activations-file activations.json \
  --expert-weights-file experts.json \
  --activations expert_activations.json

# Rank confidence + provenance
model-headroom --model-name NAME --model-path PATH \
  --weight-pairs-file weights.json \
  --rank-parent-shapes shapes.json \
  --rank-sample-count 64 \
  --sampling-mode randomized_svd \
  --gradient-provenance-file grad_provenance.json
```

### Analysis modes, diagnostics, output

```bash
# Strict decision-grade gate (exit 2 with gaps listed if unmet)
model-headroom --model-name NAME --model-path PATH \
  --analysis-mode decision_grade

# Opt-in gradient diagnostics (R-08/R-09, module families)
model-headroom --model-name NAME --model-path PATH \
  --weight-pairs-file weights.json --gradient-diagnostics

# Provenance overrides + machine-readable output
model-headroom --model-name NAME --model-path PATH \
  --weight-pairs-file weights.json \
  --weight-pairs-source-type measured \
  --mlp-source-type synthetic \
  --output-format json --output-file report.json
```

Exit codes: `0` success, `1` error (bad input, unreadable file, analysis failure), `2` decision-grade not met.

All 35 flags are declared in `src/model_headroom/cli.py:parse_args` (`grep -c add_argument src/model_headroom/cli.py` = 35, measured at commit `2d495ce`, 2026-12-05; the `aa91aad` count of 33 predates `--profile` and `--intervention-record`) — the list above is grouped, not exhaustive.

## Signals

| Signal | Name | Scope | Description |
|--------|------|-------|-------------|
| R-01 | Loss Saturation | Universal | Training loss plateau detection |
| R-02 | Growth Factor | Universal | Quadratic loss fit, crossover detection |
| R-03 | Effective Rank | Universal | SVD-based spectral entropy of weight matrices |
| R-04 | Gradient/Weight Ratio | Universal | Norm ratio, z-score computation |
| R-05 | Dead Neurons | Universal | Near-zero activation channel detection |
| R-06 | Load Balance | MoE only | Router entropy / balance ratio |
| R-07 | Specialization | MoE only | Pairwise expert cosine similarity |
| R-08 | Gradient Coherence | Diagnostic (opt-in `--gradient-diagnostics`) | Cross-batch gradient cosine similarity |
| R-09 | Gradient Effective Rank | Diagnostic (opt-in `--gradient-diagnostics`) | SVD rank analysis of gradient matrices |

On dense models, R-06 and R-07 are marked `single_expert` (`signals/load_balance.py:84`; `signals/specialization.py:60`,`:96`) and excluded from the composite score (computed over the 5 universal signals only); older docs saying `not_applicable` are drifted — the scoring treatment is identical (both statuses excluded, `analysis/scoring.py:56`), only the label differs. On MoE models all 7 signals participate. R-08 and R-09 are computed only with `--gradient-diagnostics` and never affect the headroom score.

### Status and verdict vocabulary (measured at commit `aa91aad`, 2026-12-05)

| Surface | Vocabulary | Source |
|---------|-----------|--------|
| `SignalResult.status` | 13-value literal: `computed`, `skipped`, `not_applicable`, `single_expert`, `expert_count_unknown`, `error`, `insufficient_data`, `degenerate`, `poor_fit`, `zero_weight`, `no_gradient`, `invalid_evidence`, `measured_zero` | `models/types.py:341-354` (13th arm `measured_zero` shipped; `types.py:353`) |
| Gradient-family `signal_status` (R-04/R-08/R-09) | Five-state taxonomy since `8e46dee`: absent evidence → `no_gradient`; **measured** all-zero → `measured_zero` (evidence of no training pressure — never a maximum, never filed as absent); nonfinite → `invalid_evidence`; valid → `computed`; carrier `gradient_status` outside the vocabulary loads as `None`, never laundered | `models/types.py:240`, `:311`, `:327` |
| Report evidence state (4 values) | `no_applicable_signals`, `insufficient_evidence`, `partial_coverage`, `full_coverage` — headline and evidence cannot be read apart | `analysis/scoring.py:70-73` |
| Decision grade | measured coverage ≥ 0.70; `--analysis-mode decision_grade` enforces, exit 2 otherwise | `analysis/scoring.py:38` |
| Paired verdicts (`model-headroom-paired`) | `SUPPORTED` / `REFUTED` / `INCONCLUSIVE` (`paired/decision.py:85`); unknown metric direction is `INCONCLUSIVE`; both directions gate symmetrically (`976015d`) | `paired/decision.py` |
| Paired coverage reporting | reported as `coverage_gap` (= 1 − fraction of layers measured) — never renamed "uncertainty" | `paired/decision.py:49-50` |
| Paired memory fields | `declared_memory_budget_gb` carries a **declared** budget; `measured_overhead_gb` is `None` unless a measured value was supplied — a declared budget is not a measured overhead | `paired/decision.py:160-161` |
| `phase_mode` (governed optimization measurement) | `"train"` while only training-loop forwards ran, `"eval"` once a held-out forward ran under `model.eval()` — a phase label, not a claim about the model's mode at observation assembly | `acquire/optimization.py:231-242`, emitted at `:339` |

## Architecture Detection

Auto-detection reads the HuggingFace config and classifies:
- `dense` — no expert keys, `num_experts=0`
- `moe` — expert keys present, `num_experts > 0`

Architecture subtype detection identifies `hybrid_linear_attention` (mixed full/linear attention layers), `has_vision_tower`, and `has_mtp` (multi-token prediction) capabilities.

## Model Formats

`--model-path` accepts a HuggingFace directory (with `config.json`) or a `.gguf` file. Format is auto-detected from the path (`models/loader.py:_detect_model_format`); GGUF configs are read via `models/gguf_loader.py` (requires the `gguf` extra). Weights resolve through `src/model_headroom/device.py` — accelerator preferred, CPU as fallback (NFR-01).

### GGUF scope and limits

Supported: dense and hybrid-attention GGUF; legacy Prism ternary Q2_0 via the ternary dequant adapters (`_dequantize_gguf_tensor` dispatches to `dequantize_ternary` at `models/gguf_loader.py:712-720`, calls at `:763` and `:882`); config from KV metadata (`load_gguf_config`, `models/gguf_loader.py:488`); family from `expert_count` (`models/loader.py:154`, `has_moe = config.expert_count >= 2`); subtype/attention/vision/MTP flags derived from the tensor-name table with `detection_source="gguf_tensor_names"` (`detect_architecture_details`, `models/loader.py:138-184`).

Not supported: MoE expert extraction end-to-end — there is no architecture→tensor-name resolution; `extract_expert_weight_from_gguf` (`models/gguf_loader.py:608`) is a single-tensor reader keyed by literal tensor name. Headroom sidecar capture from a `.gguf` — safetensors-only, one warning, skipped by design (`src/capture_proxy/app.py:118`, `:2568-2573` — `_gguf_warned_paths`). GGUF weight samples default to provenance `fixture`, which yields 0% measured coverage by construction (`src/model_headroom/cli.py:147`, `:168`, `:180`; applied at `:914`); `--weight-pairs-source-type measured` opts in (`cli.py:176-183`). Sampling: `--rank-sample-count` sets the tile rows (default `None`, `cli.py:122-128`); samples come from layers `0`, `block_count//2`, `block_count-1` across `ffn_gate`/`ffn_up`/`ffn_down` (`cli.py:333`); the printed rank percentage is tile-relative and the parent ceiling + coverage are printed beside it.

## Scoring

Composite score is a weighted average over applicable signals (`analysis/scoring.py:compute_headroom_score`). Fixed weights: loss_saturation 0.20, growth_factor 0.20, effective_rank 0.15, grad_weight_ratio 0.15, dead_neurons / load_balance / specialization 0.10 each. Skipped signals score 0.5 (neutral), errors score 0.0, `not_applicable` signals are excluded from numerator and denominator.

The measured score (`compute_coverage_metrics`) separates verified-measured signals from synthetic/fixture/estimated/unverified ones and reports coverage plus lower/upper bounds. Decision-grade requires ≥70% measured coverage (`--analysis-mode decision_grade` enforces it, exit 2 otherwise). Source types: `measured`, `synthetic`, `fixture`, `estimated`, `imported` — inferred from file paths unless overridden with `--weight-pairs-source-type` / `--mlp-source-type`.

## Output Formats

- `human` (default): terminal report, lines wrapped at 78 columns, truncated at 200 lines.
- `json`: full `HeadroomReport` including per-signal `source_type`/`verification_status`/`sampling_mode`, `analysis_mode`, `decision_grade`, and flattened coverage fields (`measurement_coverage`, `headroom_score_measured`, `score_lower_bound`, `score_upper_bound`).

Use `--output-file` to write to a file instead of stdout. `python -m model_headroom` works identically to the `model-headroom` entry point.

## Refusal direction analysis

Entry point `model-headroom-refusal` (`refusal/cli.py:main`).

Live capture: `--model-path` must be a HuggingFace directory containing
`config.json`, or a Hub id. A file path — including a `.gguf` — is rejected
before `AutoTokenizer` is constructed (`refusal/cli.py:_ModelPathError` raised
in `_load_live` / `_load_live_model`, filesystem-shape test
`_is_filesystem_shaped`), exit 1, because transformers cannot load GGUF
checkpoints. A directory without `config.json` is rejected; a nonexistent
filesystem-shaped path is rejected; a Hub id is passed through for transformers
to resolve.

Live capture tokenizes raw prompt text; instruct/chat models must be
pre-templated — pass `--chat-template` (wraps via
`apply_chat_template(..., add_generation_prompt=True)`) or pre-template the
prompt files — otherwise the direction is computed over un-templated text.

On SGLang 0.5.2 the capture reads `meta_info.hidden_states[0][-1]` from
`POST /generate` with boolean `return_hidden_states: true`; the
`/v1/chat/completions` SSE path is fallback only (broken on 0.5.2:
`bool_parsing` / `input_ids` batch bug).

Domain contrast: the CLI computes `domain_direction = mean(in) - mean(out)` at
the resolved layer from `--domain-activations`/`--out-of-domain-activations`
or `--domain-prompts`/`--out-of-domain-prompts` (plus optional
`--domain-label`, `--model-id`), captured live via `_capture_domain_sglang` /
`_capture_domain_live`. Validated live 2026-11-19 on Tesla T4 in the separate
`/root/.venvs/inference` venv (cohen_d=4.97). `--weight-deltas` is rejected
with any domain flag.

Alternatives named by the guard: `--harmful-activations`/`--harmless-activations`
with pre-captured residuals, or `--sglang-url` with `--enable-return-hidden-states`
(both named in the `_ModelPathError` message raised by `_load_live` /
`_load_live_model`).

Prompt files are newline-delimited `.txt` (exactly one prompt per physical line),
`.json`, or `.jsonl` (`refusal/activations.py:load_prompts`, lines 79-120).
`scripts/fetch_refusal_prompts.py` builds both sets with the standard library
only (AdvBench CSV + the HF datasets-server rows API).

Output: `--output-format {text,json,safetensors,both}` (default `text`);
`--output-file` is required for `safetensors`/`both`.

## Further Docs

- `PROJECT-ROADMAP.md` — living plan; Phases 1–5, 11, 12 complete/implemented, Phases 13–20 and M-doc planned, and the 2026-12 release-candidate wave (gradient taxonomy, paired-verdict integrity, evidence interop, capability registry, bounded sampling, golden lock, profiles) recorded in its § 27.
- `TEST_PROTOCOL.md` — adversarial test protocol, scope, success/failure criteria.
- `docs/guides/runtime-refusal-ablation.md` — refusal-direction operator guide; the TIER-A live-execution evidence lives there.
- Contributor constraints: frozen dataclasses, lint→typecheck→test order (see repo README).

## Project Structure

Package source lives at the root as `src/model_headroom/`, under the single
`sia-hu` project (one `pyproject.toml`, one `uv.lock`, one ruff/mypy/pytest
config, all verified from the repo root).

Measured from commit `2d495ce` (2026-12-05; `find src/model_headroom -name '*.py' | wc -l`, `cat … | wc -l`, `grep -c 'frozen=True'` — reproducible against the commit, not the moving tree; the pre-unification counts this table once carried are history, see the roadmap § 3.4 SUPERSEDED table):

| Metric | Value |
|--------|-------|
| Source files | 61 `.py` files under `src/model_headroom/` (19,071 lines) |
| Test files | 84 `test_*.py` files under `model_headroom/tests/` (20,356 lines) |
| Frozen dataclasses | 25 in `models/types.py` (`@dataclass` count = `frozen=True` count = 25) + 2 in `acquire/provenance.py`; 70 frozen records across the whole package |
| Signal modules | 9 signals + `__init__` (7 core + `gradient_coherence` + `gradient_effective_rank`) |
| Reporting modules | 2 (`human_report.py`, `json_report.py`) |
| Analysis modules | `orchestrator.py` (830 lines), `scoring.py` (505 lines) |
| Model types | `models/types.py` (439 lines), `models/loader.py` (1,098 lines) |
| CLI entry | `cli.py` — `model-headroom` command (1,091 lines, 35 flags) |
| Test functions | 1,273 `def test_*` under `model_headroom/tests/` |
| `py.typed` marker | Present (`src/model_headroom/py.typed`) |

## Key Conventions

- **mypy strict = true** — no `Any` without justification
- **25 frozen dataclasses (27 including acquire/provenance.py)** in `models/types.py` — all immutable
- **Weights resolve through `device.py`** — accelerator preferred (cuda, then xpu, then mps), CPU as fallback (NFR-01).
- **Skipped signals score 0.5** (neutral prior) in composite score; `not_applicable` and `single_expert` signals are excluded entirely (`analysis/scoring.py:56,170`)
- **Provenance-aware scoring** — measured, synthetic, fixture, estimated, imported, unknown data classified and weighted separately (`SourceType`, `models/types.py:14-25`; six accepted externally, `models/loader.py:446-448`)
- **Measured headroom score** separated from legacy composite with coverage and uncertainty bounds
- **One project**: this package ships inside the root `sia-hu` project; install, config, and verify commands are root-level (see `../../README.md`)

## Verification

```bash
# Full verification chain (never skip steps) — root commands
ruff check . && ruff format --check . && mypy src/ && pytest

# Test suite
pytest --tb=short -ra -v

# Coverage (all three src/ packages; floor enforced: fail_under = 90, pyproject.toml:120)
pytest --cov="capture_proxy" --cov="model_headroom" --cov="sia" --cov-report=term-missing -v
```

`mypy src/` is the authoritative typecheck — the authority's own config lives in
the root `pyproject.toml`, and `mypy .` sweeps `tests/` out of scope and yields
pre-existing errors. `mypy src/` takes 1m20s–3m03s; a timeout means *unmeasured*,
not green. `pytest` runs the full suite — authority, carrier, and `sia` (root `addopts`: `-v --tb=short`,
`testpaths` = `model_headroom/tests` + `tests`).
