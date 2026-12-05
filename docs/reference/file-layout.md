# File layout — directory structure of the repo

**Purpose:** Document where everything lives in the sia-hu repository. Cross-references
`guides/quickstart.md` (install), `operations/verify-chain.md` (verify chain), and
`architecture/authority-carrier.md` (which package lives where). No Python code changes
are proposed here.

**Measured state (release 0.7.05, HEAD `2d495ce`):** every path below was checked with
`test -e` in this worktree. The retired nested `capture-proxy/` directory is **absent**;
carrier tests live in root `tests/`, and the canonical carrier config lives at the repo root.
Directory counts printed with their commands.

---

## Repository root

```
sia-hu/
  README.md                  → project overview
  LICENSE                    → MIT
  PROJECT-ROADMAP.md         → unified `sia` CLI plan (phases 1-4 complete; phase 5 authorized)
  CHANGELOG.md               → root release history (includes removed-script record at :164)
  pyproject.toml             → single project (sia-hu); hatchling build (:2-3)
  uv.lock                    → single lockfile at root
  config/capture-proxy.toml  → canonical default carrier config (root, not nested)
  .github/                   → CI and publish workflows
  sia doctor                 → read-only workspace preflight (no commit/push)
  sia publish                → push current branch, verify remote ref, never auto-commit
  docs/                      → unified documentation tree (this tree)
  src/                       → source packages
  model_headroom/            → authority tests (including golden registry) and roadmap source
  tests/                     → root pytest suite (carrier + sia; restored at 9a37a9c)
  scripts/                   → root operational tools
  tools/                     → repo tools
  .gitignore                 → unified ignore rules
  .python-version            → Python 3.13
```

`find tests -maxdepth 1 -name 'test_*.py' | wc -l` → **46** test files (restored from the retired
nested checkout at commit `9a37a9c`; `CHANGELOG.md:100` records the nested-tree removal).
`test -e capture-proxy` → ABSENT.

---

## Source packages (under src/)

All paths below exist at HEAD; module lists are the on-disk `ls` results, not a remembered list.

```
src/
  capture_proxy/             → carrier sidecar package (19 .py + py.typed)
    __init__.py    → package marker
    __main__.py    → CLI entry point (config, daemon/stop/status, uvicorn; 34 flags)
    app.py         → FastAPI routes, handlers, streaming
    alias.py       → Model alias map
    taskclass.py   → Structural task classification
    blobs.py       → Content-addressed store
    schema.py      → schema.json manifest
    upstream.py    → httpx async proxy to upstream
    logger.py      → JSONL file writer (raw/ and errors/)
    headroom.py    → Opt-in headroom sidecar writer
    routing.py     → Opt-in routed-experts sidecar writer
    session.py     → session_id resolution
    runtime.py     → Per-backend process metadata
    stream.py      → SSE parser and streaming log writer
    models.py      → Pydantic schemas (CaptureRecord, HeadroomRef, …)
    names.py       → Shared name contract (stdlib only, R-01 safe)
    sync.py        → Native off-box capture sync (rclone subprocess, lazy import)
    version.py     → Software version resolver
    py.typed       → PEP 561 marker
  model_headroom/            → scoring authority package
    cli.py           → CLI entry point (35 flags; 5 `--acquire*` added in v0.6.0)
    __main__.py      → Enables python -m model_headroom
    capabilities.py  → Acquisition-capability registry (backs --capabilities*)
    device.py        → Device availability policy
    download.py      → HF dataset download / HEADROOM_DATA_DIR resolution
    version.py       → Software version resolver
    acquire/         → Evidence acquisition helpers
    analysis/
      orchestrator.py  → Runs signals with timing, assembles HeadroomReport
      scoring.py     → Weighted composite score → [0.0, 1.0]
      profiles.py    → Measurement profiles (`--profile`)
      evidence_store.py / intervention_record.py / module_discovery.py
      template_compat.py / training_feasibility.py
    models/
      types.py       → 25 frozen dataclasses (27 including acquire/provenance.py)
      loader.py      → HF weight extraction
      gguf_loader.py → GGUF weight extraction (optional extra)
      ternary_sampling.py / safetensors_sampling.py / ternary_quants.py
    reporting/
      json_report.py → JSON output
      human_report.py → Terminal 80-column output; recommendations wrap at 78; ≤200 lines
                        (`human_report.py:238,325,374`)
    signals/
      loss_saturation.py       → R-01
      growth_factor.py         → R-02
      effective_rank.py        → R-03
      grad_weight_ratio.py     → R-04
      dead_neurons.py          → R-05
      load_balance.py          → R-06
      specialization.py        → R-07
      gradient_coherence.py    → R-08 (diagnostic)
      gradient_effective_rank.py → R-09 (diagnostic)
    refusal/           → Refusal analysis (backs `model-headroom-refusal`, 31 flags)
    paired/            → Paired-model recovery diagnostics (backs `model-headroom-paired`)
  sia/                       → unified `sia` CLI dispatcher (cli.py, doctor.py, publish.py)
```

The authority test suite is `model_headroom/tests/` (root-level, tracked). Golden fixtures and
their manifest live under `model_headroom/tests/golden/` (`G1_full_evidence_moe.golden.json` …
`G8_synthetic_source.golden.json`, plus `MANIFEST.json` and `generate_golden.py`);
`model_headroom/tests/golden/MANIFEST.json` is the registry entry point. The seal and
vendor-family narrative is owned by the dedicated machinery doc wave, not this layout reference.

---

## Test directories

```
tests/                       → root pytest suite (46 test_*.py files; carrier + sia;
                               restored at 9a37a9c — no nested capture-proxy/tests/)
model_headroom/tests/        → authority pytest tests (includes golden/ registry)
```

---

## Operational directories

```
config/                     → root config files
  capture-proxy.toml        → canonical default carrier config, byte-identical to the
                              packaged `_DEFAULT_CONFIG_TOML` (`__main__.py:70-82`)

scripts/                    → root operational tools
  capture_query.py          → capture-corpus query tool (relocated from nested tree)
```

There is no `docs/tickets/` directory in this tree. No `capture-proxy/` subtree (tests, config,
or tickets) remains — all three live at the root paths above.

---

## Capture output layout (runtime)

```
{CAPTURE_BASE_PATH}/                         → default /root/captures
  raw/YYYY-MM-DD/*.jsonl       → successful captures
  errors/YYYY-MM-DD/*.jsonl    → failed captures
  blobs/sha256/{dd}/{digest}   → content-addressed request/message bodies
  headroom/YYYY-MM-DD/{capture_id}.headroom.json   → headroom sidecar
  headroom/YYYY-MM-DD/{capture_id}-weight_pairs.json → weight pairs (effective_rank)
  headroom/YYYY-MM-DD/{capture_id}-expert_weights.json → expert weights (specialization)
  headroom/YYYY-MM-DD/{capture_id}.activations.json → expert activations (load_balance, metadata-only)
  routing/YYYY-MM-DD/{capture_id}.routing.json     → routed-experts sidecar
  index/sessions/*.jsonl       → per-session capture index
  index/users/*.jsonl          → per-user capture index
  schema.json                  → schema manifest (written at startup)
```

Artifact filenames are defined at `src/capture_proxy/headroom.py:101-113` and written at
`:1416-1454`. The activation artifact is metadata-only (`headroom.py:1317-1356`).

---

## Cross-references

- `guides/quickstart.md` — install and bootstrap
- `operations/verify-chain.md` — verify chain (ruff → format → mypy → pytest)
- `architecture/authority-carrier.md` — which package does what
