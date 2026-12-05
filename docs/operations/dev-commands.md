# Dev commands — uv, verify env, carrier CLI

**Purpose:** Commands that work in the single root project (one `pyproject.toml`, one
`uv.lock`, three wheel packages at `pyproject.toml:63-64`). The retired per-package chains
and shell bootstrap scripts are gone. Cross-references `operations/verify-chain.md` (chain),
`operations/bootstrap.md` (re-clone), `guides/quickstart.md` (install), and
`reference/env-vars.md` (env vars).

**Last verified:** 2026-12-05 at `2d495ce`. Flags were read from the argparse AST in
`src/capture_proxy/__main__.py`; no suite was executed in the docs wave.

---

## 1. uv commands (single root)

No `[tool.uv]` table exists in `pyproject.toml` at this commit, and no sibling
`.uv-cache/` directory exists on this box: the retired claim
`[tool.uv] cache-dir = "../.uv-cache"` (still preserved as history in the private gate,
`/tmp/opencode/cigolden-sync/AGENTS.md:505`) does not describe this tree. `.uv-cache/` is
only a gitignore rule (`.gitignore:24`). Use uv's default cache; do not copy the retired
`UV_LINK_MODE` / `UV_CACHE_DIR` advice here.

```bash
uv run --locked pytest                                  # whole root suite
uv run --locked pytest tests/test_smoke.py              # smoke subset (498 lines, 9a37a9c)
uv run --locked pytest tests/test_version_consistency.py # version-identity guards
uv run --locked ruff check .                            # lint
uv run --locked ruff format --check .                   # format check (CI: ci.yml:39)
uv run --locked mypy src/                               # typecheck; never `mypy .`
uv lock --check                                         # read-only lock probe
```

**Why `--locked`:** a bare `uv run` may re-lock as a side effect. CI deliberately uses bare
`uv run` (`.github/workflows/ci.yml:36-43`; gap-08 operator decision — not changed here).
The verify env has no `uv` module; `uv` is on PATH at `/home/ubuntu/.local/bin/uv`, so
refresh the env with `VIRTUAL_ENV=/opt/dlami/nvme/sia-hu-verify uv pip install --no-deps -e .`.

**Verify env:** `/opt/dlami/nvme/sia-hu-verify/bin/{ruff,mypy,pytest,python}`; from the repo
root the local equivalents of the commands above are
`ruff check . && ruff format --check . && mypy src/ && pytest` (see `operations/verify-chain.md`).

---

## 2. Install from repo root

```bash
pip install -e .                      # the whole project: all three src/ packages
pip install -e ".[headroom]"          # + torch / numpy / safetensors / transformers
pip install -e ".[dev]"               # + pytest / mypy / ruff / pre-commit
pip install -e ".[dev,headroom,gguf]" # everything declared in pyproject.toml:20-49
```

The old "carrier package only" comment is false: `[tool.hatch.build.targets.wheel].packages`
lists all three packages (`pyproject.toml:63-64`). The `env` extra (`pyproject.toml:36-38`)
is a Kaggle sitecustomize shim, not a runtime dependency.

---

## 3. Preflight and publish (`sia`)

```bash
sia doctor                 # read-only workspace preflight; changes nothing; exit 0/1
sia publish                # push current branch, verify remote ref, never auto-commit
sia publish --dry-run      # show commands, execute none (skip push + verification)
sia publish --allow-dirty  # override dirty-tree refusal (no commit, no force-push)
```

Exit codes: `sia doctor` returns 1 on errors else 0 (`src/sia/doctor.py:240`); there is no
exit-2 site. `sia publish` dispatch/flags are in `src/sia/publish.py:56-61`.

---

## 4. Carrier CLI (capturing only — never scores)

Flags below were measured in `src/capture_proxy/__main__.py:191-325`.

```bash
capture-proxy --ensure-config            # create config if absent; never overwrite
capture-proxy --print-effective-config   # print resolved settings and exit
capture-proxy --daemon                   # start background instance
capture-proxy --status                   # show status
capture-proxy --stop                     # SIGTERM + cleanup
capture-proxy --sync                     # one-shot sync: run rclone once, then exit
capture-proxy --sync-daemon              # start sync loop (rclone every --sync-interval seconds)
capture-proxy --sync-stop                # stop sync daemon loop (SIGTERM + remove sync.pid)
capture-proxy --sync-status              # show sync daemon status (PID, liveness, log path)
```

**Boot sequence (in order):** `capture-proxy --ensure-config` → `capture-proxy --daemon` →
`capture-proxy --sync-daemon`. Omitting `--daemon` or the sync loop leaves capture unarmed
after restart. The retired `bash rclone-sync-captures.sh --daemon` step does not exist:
`CHANGELOG.md:164` records the removal of `rclone-sync-captures.sh`, `bootstrap-capture.sh`
and `bootstrap.sh`; `--sync-daemon` (`__main__.py:243`) is the native replacement.

The canonical config is root `config/capture-proxy.toml` (tracked, 10 lines, restored by
`9a37a9c`). `--ensure-config` writes it only when absent, so local edits survive. The retired
`capture-proxy/config/` path is gone. Re-clone setup: `operations/bootstrap.md`.

**Sync flags:**

| Flag | Effect |
|------|--------|
| `--sync-remote` | Sync destination prefix; final dest `<remote>/<instance-id>` (default `gdrive:captures`) |
| `--sync-cmd` | `copy` (default, never deletes) or `sync` (mirror, DELETES) |
| `--sync-min-age` | Minimum file age; default `60s`, `0` disables |
| `--sync-interval` | Seconds between loop cycles; default 300 |
| `--sync-dry-run` / `--no-sync-dry-run` | Preview rclone actions without transferring |
| `--sync-rclone-opts` | Extra rclone flags, `shlex.split` |
| `--sync-rclone-binary` | rclone binary name or path (default `rclone`) |
| `--sync-machine-id` | Instance-id override; flag > `CAPTURE_MACHINE_ID` env > config > derived |
| `--sync-pid-file` | PID file path (default `~/.cache/capture-proxy/sync.pid`) |
| `--sync-log-file` | Log file path (default `~/.cache/capture-proxy/sync.log`) |

There are no `CAPTURE_SYNC_PID_FILE` / `CAPTURE_SYNC_LOG_FILE` env vars: those two flags
default to the paths above (`__main__.py:318-331`). The machine-id env is
`CAPTURE_MACHINE_ID`, not `CAPTURE_SYNC_MACHINE_ID` (`__main__.py:311`).

---

## 5. Environment variables used in dev

| Var | Purpose |
|-----|---------|
| `CAPTURE_PORT` | Proxy listen port (default 8000) |
| `CAPTURE_HOST` | Bind address (default `127.0.0.1`) |
| `CAPTURE_UPSTREAM_URL` | Target upstream backend |
| `CAPTURE_BACKEND` | Backend type (auto/llamacpp/ollama/node-llama-cpp/vllm/sglang) |
| `CAPTURE_BASE_PATH` | JSONL storage root (default /root/captures) |
| `CAPTURE_HEADROOM` | Headroom sidecar capture (off/all/comma list) |
| `CAPTURE_HEADROOM_WEIGHTS` | Which projections to snapshot |
| `CAPTURE_HEADROOM_MAX_BYTES` | Float32 byte cap per dump |
| `CAPTURE_HEADROOM_INTERVAL` | Sample 1 of every N captures |
| `CAPTURE_HEADROOM_DIR` | Headroom sidecar root |
| `CAPTURE_MODEL_ALIASES` | Public→upstream model map as JSON |
| `CAPTURE_MODEL_TASKS` | Public-model-id → task-type map as JSON |
| `CAPTURE_BLOB_STORE` | Write bodies to content-addressed store |

See `reference/env-vars.md` for the complete list.

---

## 6. Cross-references

- `operations/verify-chain.md` — the four-step chain and publication audit
- `operations/bootstrap.md` — re-clone checklist: hooks, private agents, remotes, verify env
- `guides/quickstart.md` — install and first run
- `reference/env-vars.md` — all env vars
- `reference/file-layout.md` — repo layout
