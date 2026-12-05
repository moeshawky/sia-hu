# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.7.05] - 2026-12-05

Audit-closure and test-restoration release on the public line (`bfe245f..ea2a55b`, 13 commits);
no new user-facing surface, no scoring-contract change — the legacy goldens were untouched
across the wave. PEP 440 canonical 0.7.5; tag v0.7.05; filenames carry 0.7.5, wheel METADATA
carries the literal 0.7.05.

### Fixed
- Refusal-direction pipeline: six audit findings (S1-S5, S8) fixed at `bfe245f` with before/after
  probe witnesses (ledger gap-14) — MA mask on raw rows pre-winsorization, axis-aware `cohen_d`
  presentation, shipped direction normalized from the float64-accumulated difference, per-layer
  selection-error counts, `lm_head`/`embed` vocab-space name gate with `--force` escape, and
  kind-mismatch refusal for mixed-axis paired comparisons.

### Changed
- Golden-seal registry converged to vendor-family granularity at `e4230b4` (gap-12
  closed-with-evidence): evidence-licensed families (AMD AVX2/AVX512, Intel AVX512) with
  exact-SKU precedence; fail-closed posture unchanged; no tier-1 tolerance introduced.
- Carrier test suite restored from the retired nested checkout into root `tests/` at `9a37a9c`
  (gap-01 closed-with-evidence): 35 files, 719 functions (760 parametrized), zero assertions
  deleted; carrier coverage 41.9% -> 91.9% (283 missed / 3,495 statements); suite now
  2232 passed / 14 skipped.
- Coverage floor `fail_under = 90` added at `03281ad`; the floor sits below the carrier's
  documented +-1pp threading oscillation. Three-package path-scoped total: 87.43%
  (capture_proxy 91.90%, model_headroom 85.34%, sia 88.04%) — recorded in
  `VERIFICATION-RESULTS.json`.
- `publish.yml` sdist audit forbid list aligned to the actual 13-path public exclusion policy
  at `2d495ce`.
- Documentation full rehaul across seven commits (`67746d5..ea2a55b`): every `docs/` file
  re-measured against the tree; the rehaul census closed 60 drift findings (recorded).

## [0.7.04] - 2026-12-05

Promote the 0.7.0b3 release candidate to final; no contract changes since the
RC. E-1 on-device CUDA confirmation closed gap-13 post-RC (commit `749fa3e`):
the sliced-path peak upper bound was measured on a real CUDA device — declared
4,194,304 B >= live CUDA transient, CPU contrast leg tight, CONFIRMED on both
legs, zero source changes. PEP 440 canonical: 0.7.4; tag v0.7.04.

## [0.7.0b3] - 2026-12-05

Release-candidate prerelease. Everything since 0.7.0b2 lands here. The scoring-
contract churn in this range is soaked as a prerelease, not shipped as final;
0.7.0b2 remains on PyPI and this version supersedes it.

### Added
- WS-C measurement profiles (static, activity, optimization, paired, historical):
  additive scoring views behind `--profile` / `--intervention-record`, conditional
  JSON keys `measurement_profile` / `profile_view`, and always-emitted
  `measured_zero` disclosures under the frozen legacy default. The legacy composite
  stays byte-identical (golden lock generated at `0dd5f99`; the profile-isolation
  suite carries its own falsifiability control).
- Capability registry (`--capabilities` / `--capabilities-json`): five statuses
  {VERIFIED, AVAILABLE_BUT_UNTESTED, UNSUPPORTED, BLOCKED, UNAVAILABLE}, retention
  tiers L0/L1/L2, and a structural guarantee that a VERIFIED record carries an
  executed-proof pointer. Two VERIFIED paths recorded at commit time: instrumented
  forward capture and offline evidence-bundle import.
- Evidence interop on existing contracts: `EvidenceBundle.to_dict` / `from_dict`
  with a schema-version guard, additive `evidence_class` (A/B/C1-C4), `mechanism`,
  and `backend_version` provenance fields, and `UnserializablePayloadError`
  replacing silent `repr` persistence. Probe-originated evidence claiming
  `exact_checkpoint` is rejected.
- Bounded weight sampling with a declarable peak: row-index-first `get_slice`
  reads, frozen `WeightSamplingRecord` declaring population, method, sample size,
  and `peak_bytes` (source `"declared"`), and an honest full-dequantization peak
  declaration on the GGUF path. The bounded path's deliverable is contractual
  boundedness plus honest peak declaration — no measured RSS win is claimed,
  because safetensors `get_tensor` is lazy-mmap.
- Single-source version resolution: both packages resolve `software_version` from
  the installed `sia-hu` distribution metadata with an explicit fallback-provenance
  flag, recorded in evidence-store artifacts; a fallback stamp can no longer
  masquerade as metadata identity.
- Golden regression lock: eight fixtures, three-tier suite (byte identity /
  additive-key allowlist / profile isolation) with an in-suite perturbation control.
- SGLang launch wrapper `scripts/serve_with_refusal.py` with a pre-capture refusal
  hook; fused-writer output widths resolve in refusal preflight.

### Changed
- Gradient signals (R-04/R-08/R-09) carry a five-state evidence taxonomy:
  `measured_zero` / `invalid_evidence` / `no_gradient` arms on the frozen contracts.
  All-zero gradients are measured zeros, not absent evidence; nonfinite inputs are
  guarded before scoring. Tests that asserted the old zero-collapse behavior were
  replaced because they encoded the defect, not the contract.
- `SignalResult.status` gains the additive 13th arm `measured_zero`; no existing
  status value is renamed or removed.
- Paired verdict integrity: direction-oriented per-key aggregation, conservative
  rollup (units never averaged across), epsilon noise band, symmetric SUPPORTED and
  REFUTED gating, `INCONCLUSIVE` on unknown metric direction, `coverage_gap`
  disclosure, comparisons blocked on missing fingerprint/checkpoint/coverage.
  Migration note: decision-grade runs that previously reported SUPPORTED may now
  report INCONCLUSIVE — the old verdict counted rounding noise and mixed-direction
  aggregation as evidence.
- `observations["training_mode"]` is renamed to `observations["phase_mode"]`: a
  phase label for the most recent governed measurement phase, not a model-mode claim.
- Registry-resolved `metric_direction` states the sole resolved polarity or `None`
  (previously a hardcoded `lower_is_better` fallback that could contradict the verdict).
- Carrier `gradient_status` validates against the vocabulary: unknown values load as
  `None` and `gradient_status_raw` retains the original text; non-string values are
  unknown values, never a crash.
- GGUF sampling-input truthfulness: a missing file raises `file_not_found`, an
  unparseable file propagates `invalid_gguf`, a valid file without the tensor
  returns `[]` (the CLI projection-fallback path is preserved).

### Fixed
- All-zero R-08 batch sets report `measured_zero` (a 0/0 cosine is no longer
  laundered as measured orthogonality); zero-norm pair exclusions are counted.
- Bounded and fallback sampling paths share the RNG draw, so per-seed sample rows
  are identical across paths (probe: sample sha256 identical across bounded,
  fallback, and records-sibling paths at 4096x4096 f32, 8 rows, seed 42).
- `ProbeBudget` docstrings now name exactly which bounds are enforced; declared-
  but-unenforced budgets are labeled as declared.

### Removed
- The stale nested `capture-proxy/` tree is fully untracked; the carrier's live
  test suite lives in the root `tests/` tree, so the root `testpaths` covers both
  packages' suites from the repo root.

## [0.7.0b2] - 2026-11-23

### Fixed
- Publication surface: added explicit sdist build scoping so source distributions
  ship only `src/` plus minimal metadata; the release workflow now inspects the
  sdist contents (path-prefix aware) in addition to the wheel.
- Removed the stale nested `capture-proxy/` project tree (duplicate carrier source,
  second lockfile, per-package agent config, bootstrap scripts). `capture-proxy/`
  retains only its live test suite, config fixture, and ticket ledger. Root scan
  roots no longer index the duplicate, removing graph `ambiguous_name` results.
- Refusal `targets=["auto"]` now resolves real model class names (e.g.
  `Qwen4ExpForCausalLM` -> `qwen4_exp`) instead of only contrived test names;
  unknown architectures still fail with a named error.
- Refusal JSON report now derives `capture_point`/`source` from the artifact axis,
  matching the safetensors metadata instead of hardcoding the residual axis.
- `load_errors` during refusal artifact loading are surfaced instead of silently
  discarded; ragged hidden-state payloads degrade one prompt to `None` instead of
  aborting the whole multi-prompt capture.
- Synthetic weight-pair downloads now declare `source_type: synthetic`, so they
  are no longer reported as measured data; real carrier-captured pairs keep their
  measured provenance.
- Control and ablated capture arms now get distinct run ids and manifests (the
  intervention record participates in run identity), preventing one arm's run
  manifest from overwriting the other's.
- `sia publish` redacts credential-bearing git stderr on push failure; invalid
  numeric capture ports now fail with the corrective error contract instead of a
  raw traceback.

### Changed
- Corrected measured-state claims in README, CHANGELOG, PROJECT-ROADMAP,
  SESSION-HANDOFF, docs layout pages, and the AGENTS.md ignore-policy section.

## [0.6.0] - 2026-11-15

### Added
- Evidence acquisition architecture: `src/model_headroom/acquire/` package with
  prefix-discovering checkpoint layout resolver, streaming per-channel FFN
  activation acquisition (O(channels) memory), published-artifact acquisition
  (metadata-first, revision-pinned, HTTPS-only), and 7-class provenance
  taxonomy as frozen dataclass.
- `--acquire`, `--acquire-prompts`, `--acquire-evidence-repo`,
  `--acquire-evidence-repo-type`, `--acquire-lineage-authenticated` CLI flags.
- `evidence_state()` and `composite_kind` in scoring/reporting: a report with
  no measurements now prints "INSUFFICIENT EVIDENCE" and no headroom bar.
- Composite scoring restored to frozen contract: skipped signals contribute
  neutral prior 0.5 (was effective 0.0).
- Expanded model-headroom roadmap (11,000+ words) + 3 supporting design docs.

### Fixed
- R-04 small-n guard: fewer than 3 scoreable ratios → insufficient_data.
- Dead-neurons degenerate criterion: exact-zero amax with high near-zero
  occupancy disclosed and scored as neutral prior.
- Loss saturation: duplicate/non-increasing token counts → insufficient_data.
- Specialization: NaN/Inf expert weights → error.
- Provenance identity binding: model_revision compared to scored model.
- Checkpoint layout resolver: no longer requires `model.` prefix.

### Changed
- Version bumped 0.5.0 → 0.6.0.

### Added
- `capture-proxy --sync` (one-shot), `--sync-daemon`, `--sync-stop`, `--sync-status` — native off-box capture sync via rclone subprocess; no new runtime Python dependency (pure stdlib), no restored shell scripts. New optional `env` extra (`wrapt>=1.16`) for Kaggle self-healing; not in `[project].dependencies`. Settings flags: `--sync-remote`, `--sync-cmd` (default `copy`), `--sync-min-age` (default `60s`), `--sync-interval` (default `300`), `--sync-dry-run`, `--sync-rclone-opts`, `--sync-rclone-binary`, `--sync-machine-id`, `--sync-pid-file`, `--sync-log-file`.
- `sia doctor` — read-only workspace preflight; every failure names its fix command; exit 0/1/2 (2 on flag errors).
- `sia publish` — push current branch and verify the remote ref matches local HEAD; never auto-commits; `--dry-run` / `--allow-dirty`; credential URLs redacted in output.

### Changed
- Version bumped `0.3.0` → `0.4.0` (`pyproject.toml`).
- `pytest testpaths` extended to include root `tests/`; `sia` added to coverage `source`.

### Removed
- `rclone-sync-captures.sh`, `bootstrap-capture.sh`, `bootstrap.sh` shell scripts — replaced by native `capture-proxy --sync*` flags and `sia doctor`/`sia publish` verbs.

## [0.3.0] - 2026-11-10

### Added
- `--device {auto,cuda,cpu}` on `model-headroom` (default `auto`): accelerator-preferred device selection (cuda → xpu → mps → cpu), resolving through new `src/model_headroom/device.py`. `auto` picks the first available accelerator else CPU; `--device cuda` on a box with no CUDA exits 1 with an informative error, never silently downgrades. The resolved device is recorded in `report.metadata["device"]`.
- New public module `src/model_headroom/device.py` (`available_accelerators()`, `default_device()`, `resolve_device(requested) -> str | None`) — the single source of truth for device selection, threaded into `run_analysis(..., device=...)` and into the GGUF weight-sampling path.
- New `tools/engine_probe.py` capability probe: workspace shim importing neither package and no torch; `probe_engines()` returns a JSON manifest of installed/running serving engines with capability set (`chat_completions`, `embeddings`, `rerank`, `routed_experts`, `hidden_states`), measured hardware, and hard limits. Never raises, never starts/stops a server, never binds a port; identifies an engine by its own `/v1/models` metadata.
- New `env` optional-dependency extra (`wrapt>=1.16`): self-healing on Kaggle-class hosts whose system `sitecustomize.py` imports `wrapt`. Deliberately NOT in `[project].dependencies` — sia-hu never imports wrapt, and a published wheel must not ship a bogus runtime dependency.
- New "Engine Selection Policy" section separating HARD constraints (routed_experts and hidden-state capture require SGLang; measurement signals cannot be served and need in-process forward passes) from PREFERENCES (llama.cpp for GGUF/low-VRAM/FastMTP, vLLM for dense throughput and `/v1/rerank`).

### Changed
- NFR-01 rewritten: previously mandated CPU-only weight loading; now mandates accelerator-preferred with CPU fallback. The 21 frozen dataclasses were not touched.
- `model-headroom-refusal --device` default changed from `cpu` to `auto`: an unflagged refusal run now selects the first available accelerator (cuda → xpu → mps → cpu) instead of silently capturing on CPU; `--device cuda` on a box with no CUDA exits 1, `--device cpu` stays on CPU. `src/model_headroom/refusal/cli.py:158-163`.
- `recover_direction_from_weight_deltas(deltas, spec, device="cpu")` now runs `torch.linalg.svd` on the resolved device and returns the direction on CPU so the serialized report stays device-independent. `src/model_headroom/refusal/recover.py:34-38,103-119,149`; wired at `src/model_headroom/refusal/cli.py:417`.
- The SVD failure message now names the device and suggests `--device cpu`: `SVD failed on device {device}: {exc}; retry with --device cpu`. `src/model_headroom/refusal/recover.py:128`.

### Fixed
- Loader error output now reports the specific cause (file does not exist / JSON malformed / missing required keys with the found keys / tensor is 3-D but must be 2-D / empty-but-valid), the offending path, the flag to use, the expected JSON shape, and where a valid example lives — instead of discarding the cause. New `LoadOutcome` + `*_diagnostic` loader functions in `src/model_headroom/models/loader.py`; existing loaders keep their documented `None`-returning contracts.

## [0.2.0] - 2026-11-06

### Added
- Unified `sia` CLI dispatcher aliasing `capture-proxy`, `model-headroom`, and `model-headroom-refusal`.
- Unified single project layout (`src/`, one `pyproject.toml`, one `uv.lock`).
- MIT license.
- CI workflows for testing and PyPI publishing.

### Changed
- Raised `requires-python` to `>=3.12` (numpy 2.5.4 requirement).
- Bumped all dependencies to latest PyPI versions.
- Ruff target version `py310` → `py312`.

### Fixed
- Removed engineering-process artifacts from published tree (AGENTS.md, agent definitions, tickets, session artifacts, dev tooling configs).