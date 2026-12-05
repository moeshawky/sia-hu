# sia-hu 0.7.05 — Release Notes

*2026-12-05. Audit-closure, test-restoration, and documentation-realignment release on top of
0.7.04. No new user-facing surface and no scoring-contract change: the legacy scoring goldens
were untouched across the whole wave. PEP 440 canonical: `0.7.05` publishes as `0.7.5`; the
release tag is `v0.7.05`. Wheel and sdist filenames carry the canonical `0.7.5`; the wheel
METADATA carries the literal `0.7.05` — measured after the release build with
`unzip -p dist/sia_hu-0.7.5-py3-none-any.whl '*/METADATA' | grep ^Version`.*

## The 0.7.05 arc (13 commits, `bfe245f..ea2a55b`)

- **Refusal-direction math audit closed** (`bfe245f`, gap-14 closed-with-evidence): six
  confirmed findings S1–S5, S8 fixed — MA mask identified on raw rows before winsorization,
  axis-aware `cohen_d` report presentation, shipped direction normalized from the
  float64-accumulated difference, selection-error counts on the per-layer basis, an
  `lm_head`/`embed` vocab-space name gate with a `--force` escape hatch, and kind-mismatch
  refusal for mixed-axis paired comparisons. Every fix carries before/after probe witnesses
  (ledger gap-14 provenance). The refusal-pipeline output changes are the defects being fixed;
  the frozen scoring contract did not move.
- **Golden-seal vendor-family convergence** (`e4230b4`, gap-12 closed-with-evidence): the
  fail-closed environment-seal registry grew evidence-licensed vendor families (AMD/ubuntu-26.04
  AVX2 and AVX512; INTEL/ubuntu-26.04 AVX512) with exact-SKU precedence retained, after an
  8-environment census showed zero intra-vendor payload divergence. Unlicensed environments
  still fail closed with a payload dump; no tier-1 tolerance was introduced anywhere.
- **Carrier test suite restored** (`9a37a9c`, gap-01 closed-with-evidence): all 35 restored
  carrier test files plus conftest, 719 test functions (760 parametrized), zero assertions
  deleted, zero quarantined. Carrier coverage 41.9% → **91.90%** (283 missed of 3,495
  statements; see the coverage note below — the figure oscillates ±0.03pp across runs on one
  threading-dependent branch). Suite: 1460 passed / 13 skipped → **2232 passed / 14 skipped**;
  the 14th skip is an environment skip native to the restored carrier suite
  (`tests/test_taskclass_adversarial.py`).
- **Coverage floor pinned** (`03281ad`): `fail_under = 90`, set below the carrier floor's
  oscillation band. See "Coverage truth, two probe scopes" below — the floor applies to the
  report total, and what the total contains depends on how the probe names its sources.
- **publish.yml audit aligned** (`2d495ce`): the sdist forbid list now enumerates the actual
  13-path public exclusion policy it always claimed to enforce.
- **Docs wave — full rehaul** (`67746d5` `229761a` `964a80a` `212b46b` `a027b55` `6821dde`
  `ea2a55b`): every `docs/` file re-measured against the tree — reference layer rebuilt from
  argparse and config-resolution sites, carrier and authority pages realigned with measured
  code behavior, README and guides realigned. Recorded: the rehaul census closed 60 drift
  findings (the census artifact lives on the private line; the closed findings are visible as
  the corrected doc pages themselves).

## Install

`pip install sia-hu==0.7.05` (carrier base) or
`pip install "sia-hu[headroom,gguf]==0.7.05"` (authority scoring). The index serves the
canonical `0.7.5`; the `==0.7.05` specifier normalizes to it. Post-publish cold-install proofs
for this exact build are scheduled in `PUBLISH-RUNBOOK.md` and belong to the publish lane —
the install matrix below is the 0.7.0b3/0.7.04-era record, not a 0.7.05 claim.

## Coverage truth, two probe scopes (measured on the release line)

`[tool.coverage.run].source` names three packages, but the report's total depends on the probe:
`--cov=model_headroom` (package-name scope) resolves to the repository's tests-only
`model_headroom/` directory — every file in it matches the `*/tests/*` omit — so that report
carries only `capture_proxy` and `sia` and its total (91.66%) clears the 90 floor. The honest
three-package figure needs path-scoped sources (`--cov=src/...`):

| Scope | capture_proxy | model_headroom | sia | report total | fail_under=90 |
|---|---|---|---|---|---|
| path-scoped `src/` (three packages) | 91.90% (283/3495) | 85.34% (1107/7552) | 88.04% (25/209) | **87.43%** | not reached on the three-package total |
| package-name scope (`--cov=capture_proxy --cov=model_headroom --cov=sia`) | 91.87% (284/3495) | — (never reported) | 88.04% (25/209) | 91.66% | reached |

CI runs bare `uv run pytest -q` — coverage is not part of the CI gate, so the floor fires only
in explicit `--cov` runs; the per-package numbers above are what the floor protects. The
carrier's 283-vs-284 missed-line delta between the two runs *is* the oscillation the floor
comment documents. Full figures with commands: `VERIFICATION-RESULTS.json`.

## CI evidence (measured via gh)

Green on Python 3.12 + 3.13 at: `e4230b4` (run 47522470545), `9a37a9c` (47525308466),
`780a7b6` (47526924720), `03281ad` (47527154676), `2d495ce` (47527285457), `6821dde`
(47533530409), `ea2a55b` (47533584761). Honest carve-out: `bfe245f`'s run (47519482705) went
red **only** in the golden tier as designed — fail-closed `GOLDEN SEAL MISSING` when GitHub
re-homed the runner to an unsealed Intel SKU; its tier-1 payloads decoded byte-identical to the
primary seal (zero regressions from the fix), and the gap-12 convergence at `e4230b4` ended
per-SKU seal churn. The version bump `780a7b6` held the literal/canonical split: three
literals + generated lock entry, nothing else.

---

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
closed post-RC at commit `749fa3e` (private lineage — see PUBLISH-RUNBOOK.md § 0.7.04 history): declared 4,194,304 B ≥ live CUDA transient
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
