# CLI flags — all four package CLIs plus `sia`

**Purpose:** Complete flag reference for `capture-proxy`, `model-headroom`,
`model-headroom-refusal`, `model-headroom-paired`, and the unified `sia` CLI. Cross-references
`guides/sia-cli.md` (dispatch behavior), `guides/capture-proxy.md` (carrier usage),
`guides/model-headroom.md` (authority usage), and `reference/env-vars.md` (env var
equivalents). No Python code changes are proposed here.

**Measured state (release 0.7.05, HEAD `2d495ce`):** every row below is derived from the
`argparse.add_argument` call site, not from `--help` prose. Counts: **35** authority flags
(`src/model_headroom/cli.py:38-262`), **31** refusal flags
(`src/model_headroom/refusal/cli.py:65-232`), **34** carrier flags
(`src/capture_proxy/__main__.py:99-325`: 20 base + 14 sync). Where help text names a
destructive or inverted-risk meaning, the consuming code was read and the row says what the code
does. In the `Default` column `—` means the site declares no `default=` keyword; a quoted value is
the literal at that site. Rebuild command: AST-walk each file for `Call(func=Attribute(attr=
'add_argument'))` and print `lineno` plus the `name/default/type/choices/action/help` arguments.

---

## capture-proxy (carrier)

20 base flags, all declared at `src/capture_proxy/__main__.py:99-233`.

| Flag | Purpose | Env equivalent |
|------|---------|----------------|
| `--port` | Proxy listen port | `CAPTURE_PORT` |
| `--host` | Bind address | `CAPTURE_HOST` |
| `--upstream-url` | Target upstream backend | `CAPTURE_UPSTREAM_URL` |
| `--base-path` | JSONL storage root | `CAPTURE_BASE_PATH` |
| `--backend` | Backend type (auto/llamacpp/ollama/node-llama-cpp/vllm/sglang) | `CAPTURE_BACKEND` |
| `--model-aliases '{"pub":"upstream"}'` | Public→upstream model map (restart-only) | `CAPTURE_MODEL_ALIASES` |
| `--model-tasks '{"pub":"task"}'` | Public-model-id → task-type map (per-request) | `CAPTURE_MODEL_TASKS` |
| `--headroom` | Enable headroom sidecar capture | `CAPTURE_HEADROOM` |
| `--headroom-weights` | Which projections to snapshot (off/gate/all) | `CAPTURE_HEADROOM_WEIGHTS` |
| `--headroom-max-bytes` | Float32 byte cap per dump (e.g. 256M) | `CAPTURE_HEADROOM_MAX_BYTES` |
| `--headroom-interval` | Sample 1 of every N eligible captures | `CAPTURE_HEADROOM_INTERVAL` |
| `--headroom-dir` | Headroom sidecar root | `CAPTURE_HEADROOM_DIR` |
| `--config PATH` | Config file path (default `~/.config/capture-proxy/config.toml`; `__main__.py:185`) | — |
| `--ensure-config` | Create default config if absent; never overwrite (`__main__.py:191`) | — |
| `--print-effective-config` | Print resolved settings and exit (`__main__.py:199`) | — |
| `--daemon` | Run in background (PID file + log redirect) | — |
| `--stop` | Stop background instance | — |
| `--status` | Show background instance status | — |
| `--pid-file PATH` | Override daemon PID path | — |
| `--log-file PATH` | Override daemon log path | — |

### capture-proxy sync flags (native `--sync`)

The old standalone `rclone-sync-captures.sh` script was removed; `CHANGELOG.md:164` records the
removal in favour of these native `--sync*` flags and the `sia doctor` / `sia publish` verbs.

| Flag | Purpose | Env equivalent |
|------|---------|----------------|
| `--sync` | One-shot sync: run rclone once, then exit | — |
| `--sync-daemon` | Start sync daemon loop (rclone every `--sync-interval` seconds) | — |
| `--sync-stop` | Stop sync daemon loop (SIGTERM to its PID, remove sync.pid) | — |
| `--sync-status` | Show sync daemon status (PID, liveness, log path) (`__main__.py:253-256`) | — |
| `--sync-remote REMOTE` | Sync destination remote/prefix | `CAPTURE_SYNC_REMOTE` |
| `--sync-cmd {copy,sync}` | `copy` (default, never deletes) or `sync` (mirror, **DELETES** remote files absent locally); `sync` requires an explicit instance id (`__main__.py:265`, `:1000-1008`; `sync.py:197`) | `CAPTURE_SYNC_CMD` |
| `--sync-min-age` | Minimum file age to sync; default `60s`, **`0` disables** age filtering (`__main__.py:273`; `sync.py:200-202`) | `CAPTURE_SYNC_MIN_AGE` |
| `--sync-interval SECONDS` | Seconds between sync loop cycles (default `300`; `__main__.py:281`) | `CAPTURE_SYNC_INTERVAL` |
| `--sync-dry-run` / `--no-sync-dry-run` | Dry-run only (`argparse.BooleanOptionalAction`; `__main__.py:290`) | `CAPTURE_SYNC_DRY_RUN` |
| `--sync-rclone-opts OPTS` | Extra rclone options (`shlex.split`; `__main__.py:297`) | `CAPTURE_SYNC_RCLONE_OPTS` |
| `--sync-rclone-binary PATH` | Path to rclone binary (default `rclone`; `__main__.py:304`) | `CAPTURE_SYNC_RCLONE_BINARY` |
| `--sync-machine-id ID` | Explicit sync instance id; chain: flag > `CAPTURE_MACHINE_ID` env > config `machine_id` > derived (hostname > `/etc/machine-id`) (`__main__.py:311-316`, `:976`) | `CAPTURE_MACHINE_ID` |
| `--sync-pid-file PATH` | Sync daemon PID file (default `~/.cache/capture-proxy/sync.pid`; `__main__.py:318-324`, `:963-967`) | — |
| `--sync-log-file PATH` | Sync daemon log file (default `~/.cache/capture-proxy/sync.log`; `__main__.py:325-331`, `:968-972`) | — |

Settings resolve in order: **CLI flag > env var > config file > default**
(`__main__.py:404-420`; `config/capture-proxy.toml`). The last two rows have **no** env
override: no sync PID/log env variable resolves anywhere in `src/` (token scan at HEAD).

---

## model-headroom (authority)

All **35** flags, declared in `src/model_headroom/cli.py:38-262` (`parse_args`). The five
`--acquire*` flags were added in v0.6.0 (`CHANGELOG.md:48-49`) — a dated record, unchanged.
The four trailing flags (`--capabilities`, `--capabilities-json`, `--profile`,
`--intervention-record`) are shipped at `cli.py:242-262` and need no model to run.

| Flag | Default | Type / choices | Purpose (help verified against consuming code) |
|------|---------|----------------|-----------------------------------------------|
| `--model-name` | — | str | Model name for the report; required unless `--model-id` (`cli.py:38`) |
| `--model-path` | — | str | Filesystem path to model directory or `.gguf`; required unless `--model-id` (`cli.py:43`) |
| `--model-id` | — | str | HF model id; downloads `{model-id}-headroom` dataset and runs without `--model-name`/`--model-path` (`cli.py:48-53`) |
| `--dataset-family` | `auto` | `dense`, `moe`, `auto` | Dataset family for download (`cli.py:54-60`) |
| `--data-dir` | — | str | Downloaded-dataset directory; default `~/.cache/headroom/datasets/`, overridable by `HEADROOM_DATA_DIR` (`cli.py:61-65`; `download.py:29-35`) |
| `--architecture` | `auto` | `auto`, `moe`, `dense` | Override architecture auto-detection (`cli.py:66-71`) |
| `--loss-curve` | — | str | Path to loss curve JSON (R-01) (`cli.py:72`) |
| `--isoflop` | — | str | Path to isoFLOP data JSON (R-02) (`cli.py:76`) |
| `--activations` | — | str | Path to `expert_activations.json` from `moe_expert_profiler.py` (R-05/R-06) (`cli.py:80`) |
| `--weight-pairs-file` | — | str | Path to `weight_pairs.json` — gradient/weight tensor pairs for R-03/R-04 (`cli.py:84-89`) |
| `--mlp-activations-file` | — | str | Path to `mlp_activations.json` — activation tensors for R-05 (`cli.py:90-95`) |
| `--expert-weights-file` | — | str | Path to `expert_weights.json` — expert weight matrices for R-07 (`cli.py:96-101`) |
| `--analysis-mode` | `diagnostic` | `diagnostic`, `decision_grade` | `decision_grade` requires full measured evidence (`cli.py:102-107`) |
| `--sampling-mode` | `None` | `full_matrix`, `randomized_svd`, `multi_tile`, `single_tile`, `external`, `unknown` | Sampling scheme for effective_rank; required for decision_grade beyond `unknown` (`cli.py:108-121`) |
| `--rank-sample-count` | `None` | int | Tiles/samples behind the weight-pairs file; feeds the effective_rank confidence ladder (`cli.py:122-128`) |
| `--rank-parent-shapes` | — | str | JSON `{layer_name: [rows, cols]}` of parent tensor shapes for R-03 coverage (`cli.py:129-133`) |
| `--gradient-provenance-file` | — | str | JSON gradient provenance metadata (`cli.py:134-137`) |
| `--training-provenance-file` | — | str | JSON training telemetry metadata, nested under a `provenance` key (`cli.py:138-141`) |
| `--training-source-type` | — | `measured`, `synthetic`, `fixture`, `estimated`, `imported`, `unknown` | Override training telemetry `source_type` (`cli.py:142-153`) |
| `--training-verification-status` | — | `verified`, `provenance_incomplete`, `unverified` | Override training telemetry `verification_status` (`cli.py:154-162`) |
| `--mlp-source-type` | — | `measured`, `synthetic`, `fixture`, `estimated`, `imported`, `unknown` | Override MLP activations `source_type` (`cli.py:163-174`) |
| `--weight-pairs-source-type` | — | `measured`, `synthetic`, `fixture`, `estimated`, `imported`, `unknown` | Override weight pairs `source_type` — includes `unknown` (`cli.py:175-186`) |
| `--gradient-diagnostics` | — | flag (`store_true`) | Compute R-08/R-09 diagnostic signals (`cli.py:187-191`) |
| `--device` | `auto` | `auto`, `cuda`, `cpu` | Tensor device; `auto` picks first available accelerator (cuda preferred), else cpu (`cli.py:192-198`) |
| `--acquire` | — | flag (`store_true`) | Discover/acquire evidence: checkpoint layout, real weight matrices, and with `--acquire-prompts` real FFN activations (`cli.py:199-205`) |
| `--acquire-prompts` | `''` | str | Text driving a real forward pass for FFN acquisition; requires `--acquire` and a transformers-installable model (`cli.py:206-211`) |
| `--acquire-evidence-repo` | `''` | str | Hub repo (model or dataset) to search for published training history; requires `--acquire` (`cli.py:212-217`) |
| `--acquire-evidence-repo-type` | `models` | `models`, `datasets` | Repository type for `--acquire-evidence-repo` (`cli.py:218-223`) |
| `--acquire-lineage-authenticated` | — | flag (`store_true`) | Attest that published history belongs to the checkpoint lineage; sets `authenticated_ancestor` instead of `published_context` (`cli.py:224-231`) |
| `--output-format` | `human` | `json`, `human` | Output format (`cli.py:232-237`) |
| `--output-file` | — | str | Write report to file instead of stdout (`cli.py:238-241`) |
| `--capabilities` | — | flag (`store_true`) | Print the acquisition-capability registry as a table and exit; no model required (`cli.py:242-247`; consumed `cli.py:606-615`) |
| `--capabilities-json` | — | flag (`store_true`) | Print the registry as JSON (schema version 1) and exit; **takes precedence over `--capabilities`** when both are given (`cli.py:248-254`; consumed `cli.py:612-614`) |
| `--profile` | `None` | `static`, `activity`, `optimization`, `paired`, `historical` | Measurement profile: which signals/evidence classes count; omit for the legacy composite (`cli.py:255-261`; consumed `cli.py:1018-1056`) |
| `--intervention-record` | `None` | str | Path to an `InterventionRecord` JSON, consumed by `--profile paired` only (`cli.py:262-266`; consumed `cli.py:975-980`) |

**Exit codes:** 0 success, 1 error, 2 decision-grade not met (`cli.py:1047`).

---

## model-headroom-refusal (authority)

Refusal analysis CLI. Entry point: `model-headroom-refusal = "model_headroom.refusal.cli:main"`
(`pyproject.toml:59`). Same installation and invocation pattern as `model-headroom`.
All **31** flags are declared at `src/model_headroom/refusal/cli.py:65-232` (`parse_args`).
`--device {auto,cuda,cpu}` (default `auto`) picks the first available accelerator
(cuda → xpu → mps → cpu) else CPU — an unflagged refusal run prefers an accelerator instead of
silently capturing on CPU; `--device cuda` on a box without CUDA exits 1.

| Flag | Default | Type / choices | Purpose (help verified against consuming code) |
|------|---------|----------------|-----------------------------------------------|
| `--harmful-activations` | — | str | JSON of pre-captured harmful activations `{"layers":[{"layer_name":"…","activations":[[…]]}]}` (`cli.py:65`) |
| `--harmless-activations` | — | str | Same format, harmless activations (`cli.py:70`) |
| `--model-path` | — | str | HF model directory or hub id for live capture (`cli.py:74`) |
| `--harmful-prompts` | — | str | Prompt set for live capture: `.txt` one-per-line, `.json`, or `.jsonl` (`cli.py:78`; `load_prompts` at `refusal/activations.py:82`) |
| `--harmless-prompts` | — | str | Harmless prompt set, same formats (`cli.py:82`) |
| `--sglang-url` | — | str | Base URL of sglang server started with `--enable-return-hidden-states`; captures final-layer residuals over HTTP; prompts sent verbatim (no chat template) — for pre-template instruct prompts; incompatible with `--chat-template` (`cli.py:86-92`; `:817`) |
| `--sglang-model` | — | str | Served model name (default: whatever the server reports) (`cli.py:93-97`) |
| `--weight-deltas` | — | str | JSON of W − W′ deltas from an abliterated checkpoint; recovers `r` with no activations; consumed, not produced here (`cli.py:98-104`) |
| `--force` | — | flag (`store_true`) | With `--weight-deltas`, recover even when entry names match vocab-space matrices; normally those are refused (`cli.py:105-111`; `:885`) |
| `--layer-name` | — | str | Select this exact layer instead of the depth heuristic (`cli.py:112-115`) |
| `--layer-index` | — | int | Select ordinal layer index (0 = shallowest shared layer) (`cli.py:116-120`) |
| `--depth-fraction` | `0.6` | float | Fraction through the shared layer range when neither `--layer-name` nor `--layer-index` is given (`cli.py:121-127`) |
| `--layer-capture` | `auto` | str: `auto`, `all`, comma list | Layers to hook during live capture; `auto` = depth-fraction layer (`cli.py:128-134`; `:419-431`) |
| `--orthogonalize` | — | flag (`store_true`) | Orthogonalize the direction against the harmless mean so projection does not also remove helpfulness (`cli.py:135-140`; `:248`, `:780`) |
| `--mask-sigma` | `None` | float | Drop rows whose residual norm exceeds mean + sigma×std; off by default (`cli.py:141-147`) |
| `--winsorize` | `None` | float | Symmetrically clamp each prompt's residual components to its own quantile; off by default, `0.95` is common (`cli.py:148-155`) |
| `--min-pairs` | `8` | int | Minimum prompts per side before a direction is emitted (`cli.py:156-162`) |
| `--allow-small-samples` | — | flag (`store_true`) | Emit a direction even below `--min-pairs` (lowers it to 1) (`cli.py:163-167`; `:251`, `:783`) |
| `--position` | `last` | `last`, `mean` | Residual position reduced to a vector; `last` forces left padding during live capture (`cli.py:168-174`) |
| `--device` | `auto` | `auto`, `cuda`, `cpu` | Live-capture device; `auto` picks first available accelerator (cuda preferred), else cpu (`cli.py:175-181`) |
| `--batch-size` | `8` | int | Prompts per forward pass during live capture (`cli.py:182-187`) |
| `--max-length` | `512` | int | Tokenisation truncation length during live capture (`cli.py:188-193`) |
| `--chat-template` | — | flag (`store_true`) | Apply tokenizer chat template (`add_generation_prompt=True`) to each prompt; required for instruct models; off by default; not compatible with `--sglang-url` (`cli.py:194-201`; `:283-302`, `:817`) |
| `--output-format` | `text` | `text`, `json`, `safetensors`, `both` | Output format (`cli.py:202-207`) |
| `--output-file` | — | str | Write the report to a file instead of stdout (`cli.py:208-211`) |
| `--domain-activations` | — | str | Pre-captured in-domain residual activations, same format as `--harmful-activations` (`cli.py:212-215`) |
| `--out-of-domain-activations` | — | str | Pre-captured out-of-domain residual activations, same format (`cli.py:216-219`) |
| `--domain-prompts` | — | str | In-domain contrast-set prompt file (`.txt`, `.json`, `.jsonl`) (`cli.py:220-223`) |
| `--out-of-domain-prompts` | — | str | Out-of-domain contrast-set prompt file (`.txt`, `.json`, `.jsonl`) (`cli.py:224-227`) |
| `--domain-label` | — | str | Optional label recorded in artifact metadata, e.g. `creative_fiction` (`cli.py:228-231`) |
| `--model-id` | — | str | Optional explicit model id recorded in artifact metadata (`cli.py:232`) |

---

## model-headroom-paired (authority — paired-model recovery diagnostics)

Entry point: `model-headroom-paired = "model_headroom.paired.cli:main"`
(`pyproject.toml:60`). Unlike the other CLIs it requires its own subcommand
(`src/model_headroom/paired/cli.py:506-542`): `compare` (`:506`), `decide` (`:513`),
`verify` (`:538`), or `schema-version` (`:542`). Exit 0 on success, 1 on error
(`paired/cli.py:31-36,489-504`). It measures recorded results; it never executes
an intervention (`PROJECT-ROADMAP.md:130-132`). The decision coverage gate is
`COVERAGE_THRESHOLD = 0.8` at `src/model_headroom/paired/decision.py:70`.

### compare — compare two measurement documents (`paired/cli.py:506-512`)

| Flag | Purpose |
|------|---------|
| `--reference` | Reference measurement document (required) |
| `--candidate` | Candidate measurement document (required) |
| `--out` | Write report to file instead of stdout |
| `--outlier-sigma` | Activation-outlier sigma threshold (default `3.0`, `paired/cli.py:510`) |
| `--near-inactive-threshold` | Near-inactive activation threshold (default `1e-3`, `paired/cli.py:511`) |

### decide — decide a recovery strategy (`paired/cli.py:513-537`)

| Flag | Purpose |
|------|---------|
| `--baseline` | Baseline measurement document (with `--post`) or a pre-built intervention record (without `--post`); required (`paired/cli.py:288-299`) |
| `--post` | Post-measurement document; with `--baseline` builds an intervention record |
| `--strategy` | One of `continuous_parameters_frozen_codes` / `targeted_low_rank` / `rebuild_source_before_quantization` (`paired/decision.py:80-82`) |
| `--held-out-keys` | Comma-separated measurement keys held out from the verdict |
| `--metric-direction` | `lower_is_better` (default, `paired/cli.py:522`) or `higher_is_better` |
| `--coverage` | Measured coverage in [0.0, 1.0]; overrides `--comparison` coverage; ≥0.8 required for a SUPPORTED verdict (`paired/cli.py:527`; `decision.py:70`) |
| `--comparison` | Comparison report JSON (from `compare`) carrying coverage |
| `--store` | Evidence store path to persist the decision |
| `--intervention-id` | Intervention id (requires `--post`) (`paired/cli.py:292-298`) |
| `--out` | Write decision to file instead of stdout |

### verify — verify an evidence artifact (`paired/cli.py:538-541`)

| Flag | Purpose |
|------|---------|
| `--store` | Evidence store path (required) |
| `--artifact-id` | Artifact id to verify (required) |

### schema-version — print the measurement schema version (`paired/cli.py:542`)

No flags.

---

## sia (unified dispatcher)

Entry point `sia = "sia.cli:main"` (`pyproject.toml:61`). `sia` has two flags of its own —
**`--version` / `-V`**, which print the resolved version and exit 0 (`src/sia/cli.py:102-103`).
Otherwise it dispatches via subcommands:

```bash
sia --help                    # lists all six subcommands (exit 0)
sia --version                 # prints resolved version (exit 0; -V alias)
sia <subcommand> --help       # shows the underlying CLI's help
sia capture-proxy <args>      # forwards to capture_proxy.__main__:main
sia model-headroom <args>     # forwards to model_headroom.cli:main
sia model-headroom-refusal <args>   # forwards to model_headroom.refusal.cli:main
sia model-headroom-paired <args>    # forwards to model_headroom.paired.cli:main
sia doctor <args>             # forwards to sia.doctor:main (read-only preflight)
sia publish <args>            # forwards to sia.publish:main (push + verify, never auto-commits)
```

Exit codes propagate from the underlying CLI. `sia` itself returns 2 for a missing or unknown
subcommand (`sia/cli.py:96,109`). It adds no other flags, no behavior,
no new subcommands beyond the six it dispatches. `doctor` and `publish` are
`sia`-owned verbs; they do not modify existing CLIs.

| `sia` subcommand | Module | Role |
|---|---|---|
| `sia capture-proxy` | `capture_proxy.__main__:main` | Carrier — emits Hu (capture artifacts) |
| `sia model-headroom` | `model_headroom.cli:main` | Authority — scores Sia (headroom analysis) |
| `sia model-headroom-refusal` | `model_headroom.refusal.cli:main` | Refusal analysis |
| `sia model-headroom-paired` | `model_headroom.paired.cli:main` | Paired-model recovery diagnostics (compare/decide/verify/schema-version) |
| `sia doctor` | `sia.doctor:main` | Read-only workspace preflight; exit 0/1 (`sia/doctor.py:240`) |
| `sia publish` | `sia.publish:main` | Push current branch; verify remote ref matches local HEAD; never auto-commits; `--dry-run`/`--allow-dirty` (`sia/publish.py:56-61`); credential URLs redacted |

`sia doctor` takes no flags. `sia publish` takes `--dry-run` and `--allow-dirty`.

---

## Cross-references

- `guides/sia-cli.md` — unified `sia` CLI dispatch behavior
- `guides/capture-proxy.md` — carrier usage guide
- `guides/model-headroom.md` — authority usage guide
- `reference/env-vars.md` — all env vars (CAPTURE_* and model_headroom vars)
