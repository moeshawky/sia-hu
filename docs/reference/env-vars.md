# Environment variables — all CAPTURE_* and model_headroom vars

**Purpose:** Complete environment variable reference. Cross-references
`reference/cli-flags.md` (flag equivalents), `guides/capture-proxy.md` (carrier
usage), `guides/model-headroom.md` (authority usage), and
`architecture/contract.md` (headroom sidecar contract). No Python code changes are
proposed here.

**Measured state (release 0.7.05, HEAD `2d495ce`):** every row below names a token present in
`src/` (verified by `grep -rl`), and every default is quoted from the resolution site. Three
older sync-id/PID/log env names with **no resolution site anywhere in `src/`** were removed from
this reference; the real id variable is `CAPTURE_MACHINE_ID`
(`src/capture_proxy/__main__.py:976`).

---

## capture-proxy env vars

| Variable | Default | Purpose |
|----------|---------|---------|
| `CAPTURE_PORT` | `8000` | Proxy listen port |
| `CAPTURE_HOST` | `0.0.0.0` | Bind address |
| `CAPTURE_UPSTREAM_URL` | `http://127.0.0.1:11434` | Target upstream backend |
| `CAPTURE_BACKEND` | *(auto)* | Backend type: `auto`, `llamacpp`, `ollama`, `node-llama-cpp`, `vllm`, `sglang` |
| `CAPTURE_BASE_PATH` | `/root/captures` | JSONL storage root |
| `CAPTURE_MODEL_ALIASES` | `off` | Public→upstream model map as JSON. TOML `model_aliases` table; `--model-aliases` flag; proxy-restart-only |
| `CAPTURE_MODEL_TASKS` | `off` | Public-model-id → task-type map as JSON. Keys match the public id exactly; read per request (env) or once at startup (TOML/flag) |
| `CAPTURE_HEADROOM` | `off` | Sidecar capture: `off` \| `all` (all six names) \| comma list of `effective_rank`, `dead_neurons`, `load_balance`, `specialization`, `loss`, `isoflop`. Emitted artifacts: effective_rank → `{capture_id}-weight_pairs.json`, specialization → `{capture_id}-expert_weights.json`, load_balance → `{capture_id}.activations.json`; `dead_neurons`, `loss_saturation`, `growth_factor` stay reserved-null (`src/capture_proxy/headroom.py:1416-1454`) |
| `CAPTURE_HEADROOM_WEIGHTS` | `off` | Which projections: `off` \| `gate` \| `all`. MoE: `gate` or `gate`+`up`+`down`. Dense: `attention` or `attention`+`intermediate`+`output` |
| `CAPTURE_HEADROOM_MAX_BYTES` | `0` | Float32 byte cap per dump (e.g. `256M`); 0 = unlimited |
| `CAPTURE_HEADROOM_INTERVAL` | `0` | Sample 1 of every N eligible captures; 0 = every capture |
| `CAPTURE_HEADROOM_DIR` | `{base_path}/headroom` | Headroom sidecar root |
| `CAPTURE_ROUTED_EXPERTS` | `off` | Routed-experts routing sidecar: `on` captures routing blob (`src/capture_proxy/app.py:618-635`) |
| `CAPTURE_ROUTED_EXPERTS_SHAPE` | *(unset)* | `LxK` tensor shape for decoding; `on` without valid shape warns and stays off (`app.py:618-635`) |
| `CAPTURE_ROUTED_EXPERTS_DIR` | `{base_path}/routing` | Routing sidecar root (`app.py:618-635`) |
| `CAPTURE_BLOB_STORE` | `on` | Write request/message bodies to `{base_path}/blobs/sha256/` so hashes resolve. `off` keeps hashing but stops writing |
| `CAPTURE_SYNC_REMOTE` | `gdrive:captures` | Sync destination remote/prefix. TOML `sync_remote` table; `--sync-remote` flag (`__main__.py:925-927`) |
| `CAPTURE_SYNC_CMD` | `copy` | Sync command: `copy` (default, never deletes) or `sync` (mirror, DELETES remote files absent locally; requires an explicit instance id). TOML `sync_cmd` table; `--sync-cmd` flag (`__main__.py:928-933`) |
| `CAPTURE_SYNC_MIN_AGE` | `60s` | Minimum age of files to sync; **`0` disables age filtering** (`__main__.py:934-936`; `sync.py:200-202`). TOML `sync_min_age` table; `--sync-min-age` flag |
| `CAPTURE_SYNC_INTERVAL` | `300` | Seconds between sync loop cycles. TOML `sync_interval` table; `--sync-interval` flag |
| `CAPTURE_SYNC_DRY_RUN` | `off` | Dry-run: pass `--dry-run` to rclone without transferring. TOML `sync_dry_run` table; `--sync-dry-run`/`--no-sync-dry-run` flag |
| `CAPTURE_SYNC_RCLONE_OPTS` | *(unset)* | Extra rclone options as a shell-quoted string. TOML `sync_rclone_opts` table; `--sync-rclone-opts` flag |
| `CAPTURE_SYNC_RCLONE_BINARY` | `rclone` | Path to rclone binary. TOML `sync_rclone_binary` table; `--sync-rclone-binary` flag |
| `CAPTURE_MACHINE_ID` | *(hostname)* | Sync instance id; chain: `--sync-machine-id` flag > `CAPTURE_MACHINE_ID` env > config `machine_id` > derived (hostname > `/etc/machine-id`) (`__main__.py:311-316`, `:976`, `:1004-1018`; `sync.py:137-139`). Config key is `machine_id` — there is no `sync_machine_id` TOML table |

**No env override for the sync daemon paths:** `--sync-pid-file` and `--sync-log-file` are
flag-only, defaulting to `~/.cache/capture-proxy/sync.pid` and `~/.cache/capture-proxy/sync.log`
(`__main__.py:318-331` for the flags, `:963-972` for the resolved defaults). No sync PID/log env
variable resolves anywhere in `src/`.

**Headroom eligibility:** covers `chat`, `completion`, `classification`, `image`.
**Excluded:** `embeddings`, `rerank`.

**Config precedence:** CLI flag > env var > config file > default
(`__main__.py:404-420`). The canonical config copy is `config/capture-proxy.toml` at the repo
root; it is byte-identical to the packaged `_DEFAULT_CONFIG_TOML` (`__main__.py:70-82`).

**Signal name vocabulary (measured):** `CAPTURE_HEADROOM` accepts the operator vocabulary
`HEADROOM_SIGNALS` (`src/capture_proxy/names.py:129-136`); the emitted sidecar carries the
authority `SIGNAL_KEYS` (`names.py:118-125`). Four names are identical on both sides; two are
operator shorthand resolved by the total `SIGNAL_NAME_MAP` (`names.py:142-149`):
`loss` → `loss_saturation`, `isoflop` → `growth_factor`. `all` expands to all six operator
names (`app.py:534-537`), not an effective_rank-only subset. The load_balance activation
artifact is metadata-only: a configured-but-failing routing source writes empty layers, which
the authority reports as an error rather than a measurement (`headroom.py:1317-1356`).

---

## model_headroom env vars

model_headroom is configured primarily via CLI flags — see `reference/cli-flags.md`
for the **35** flags (`src/model_headroom/cli.py:38-262`). The acquisition/download path reads
one env var:

| Variable | Default | Purpose |
|----------|---------|---------|
| `HEADROOM_DATA_DIR` | `~/.cache/headroom/datasets/` | Directory for downloaded datasets; used when `--data-dir` is not given. Precedence: `--data-dir` flag > `HEADROOM_DATA_DIR` > default (`src/model_headroom/download.py:29-35`). |

**There is no device-related env var** — `--device {auto,cuda,cpu}` is CLI-only
(`src/model_headroom/cli.py:192-198`).

---

## Cross-references

- `reference/cli-flags.md` — all CLI flags with env var equivalents
- `architecture/contract.md` — headroom sidecar contract, reserved keys
- `guides/capture-proxy.md` — carrier usage guide
- `guides/model-headroom.md` — authority usage guide
