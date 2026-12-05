# Bootstrap — re-clone checklist for a working sia-hu tree

**Purpose:** The steps a fresh clone needs before the documented commands work. Each step below
exists because a measured incident on 2026-12-05 broke a clone or made a gate lie; the reason is
stated with the command. No step is cargo-cult.

**Measured baseline:** 2026-12-05 at `2d495ce` (version 0.7.05, `pyproject.toml:7`) in worktree
`/tmp/opencode/wt-w4`. This is one unified project — one `pyproject.toml`, one `uv.lock`, three
wheel packages (`pyproject.toml:63-64`) — not the retired two-package router layout. No
package `AGENTS.md` files exist on the public tree (`model_headroom/AGENTS.md` and
`capture-proxy/AGENTS.md` are both absent; measured by `ls`), so do not invent per-package
gates here. Cross-references `operations/verify-chain.md` and `operations/dev-commands.md`.

---

## 1. Remotes: public `origin`, private `gogs`

Measured in this worktree (`git remote -v`):

| Remote | URL | Tree |
|--------|-----|------|
| `origin` | `https://github.com/moeshawky/sia-hu` | public |
| `gogs` | `https://gogs.prankh.libermoe.com/moe/sia-hu/` | private (gates, `.opencode/`, hooks) |

**Incident prevented:** treating a public clone as a complete dev tree, then losing the private
setup (steps 2–3) or leaking private artifacts into a public release.

**Mirror law (policy, measured at ignore-rule level):** the public tree is the shared subset of
the private tree; paths present in both must be byte-identical at sync time, and the private
tree adds `AGENTS.md`, `.opencode/`, `.maat/`, `.codegraph/`, `.githooks/` plus its own
`.gitignore`. The public `.gitignore` excludes the agentic paths at `.gitignore:66-78` (and
`.githooks/` at `:42`, `.codegraph/` at `:45`); the published sdist whitelist is narrower still
(measured 0.7.5 sdist: `src/**`, the root docs set, `tools/README.md`, `.gitignore` and three package docs under `docs/` ride intentionally — see the `publish.yml` audit comments). The sync mechanism clones the public repo to a temp
directory, then replaces `.git` and `.gitignore` — never a rebase, never a push of private
history (private gate copy `/tmp/opencode/cigolden-sync/AGENTS.md:7-23`).

`unverified:` literal byte-identity of the *current* remote refs. Measured at the local
tracking refs, `origin/main` and `gogs/main` have 161 common paths of which 95 have different
blob hashes, and the private side still carries retired nested `capture-proxy/tests/*` paths.
The law is a release-time contract, not a claim about today's unsynced refs. Verify at sync
time with:

```bash
git fetch --all
git diff --name-only origin/main gogs/main -- $(git ls-tree -r --name-only origin/main)
```

At sync time expect empty output; a non-empty list is drift and must be resolved before
publishing (today it is 95 lines).

---

## 2. Hooks: `core.hooksPath` does not clone

```bash
git config --local core.hooksPath .githooks
git archive gogs/master .githooks | tar -x   # private-only: .githooks/post-commit
```

**Incident prevented:** codegraph sync silently dead. `core.hooksPath` is repository-LOCAL
config; a fresh clone does not inherit it (private gate copy
`/tmp/opencode/cigolden-sync/AGENTS.md:45`). Measured here: `git config --local --get
core.hooksPath` is unset and `.githooks/` is absent (`.gitignore:42`), while
`git ls-tree -r --name-only gogs/master .githooks` lists `.githooks/post-commit`. The hook
is non-blocking and exits early when `.codegraph/` is absent; `codegraph init` records the
`codegraph.hookPython` / `codegraph.hookProject` keys it needs (gate `:46-48`; both unset in
this worktree). Without the local config, no hook runs and no error is printed.

---

## 3. Private-line agents: restore `.opencode/` AND the global fallback

```bash
git archive gogs/master .opencode | tar -x
cp .opencode/agents/sia-*.md ~/.config/opencode/agent/
```

**Incident prevented:** subagent dispatch falling back to generic agents. Seven SIA agent
definitions are tracked on `gogs/master` (`sia-contract-guardian`, `sia-designer`,
`sia-documentarian`, `sia-junior-engineer`, `sia-precision`, `sia-reviewer`, `sia-worker`);
`git archive gogs/master .opencode | tar -t` lists all seven. `.opencode/` is gitignored on
the public tree (`.gitignore:73-74`) and gets swept from worktrees, so the definitions are
absent here (measured: no `.opencode/`). The private gate requires dispatch to these
repo-defined agents and forbids generic fallbacks
(`/tmp/opencode/cigolden-sync/AGENTS.md:767-769`). The global copy into
`~/.config/opencode/agent/` is what restored dispatch today: measured seven `sia-*.md` files
there, dated 2026-12-05 12:47. Keep both — the archive restores repo-local truth, the global
copy keeps dispatch alive when a worktree sweeps the directory again.

---

## 4. Canonical config: root `config/capture-proxy.toml`

```bash
capture-proxy --ensure-config     # writes only when absent; never overwrites local edits
capture-proxy --print-effective-config   # CLI > env > file > default; then exit
```

**Incident prevented:** following the retired `capture-proxy/config/` pointer. The canonical
file is root `config/capture-proxy.toml` — tracked, 10 lines, restored by `9a37a9c`. The flag
is idempotent and preserves local edits (`src/capture_proxy/__main__.py:191-199`). The
loopback default `host = "127.0.0.1"` is in the file; do not assume `0.0.0.0`.

---

## 5. Verify env: refresh dist-info after any version bump

```bash
VIRTUAL_ENV=/opt/dlami/nvme/sia-hu-verify uv pip install --no-deps -e .
/opt/dlami/nvme/sia-hu-verify/bin/python -c \
  "import importlib.metadata as m; print(m.version('sia-hu'))"   # expect 0.7.05
```

**Incident prevented (Cunha, real, twice on 2026-12-05):** stale editable metadata. The verify
env at `/opt/dlami/nvme/sia-hu-verify` carries `dist-info` for an older release; after a
version bump, `tests/test_version_consistency.py` reads `importlib.metadata` and reports a
false mismatch (or a false pass against the old version). The stale `sia_hu-0.7.0b2.dist-info`
after `b19ced1` was fixed with `uv pip install --offline --no-deps -e .`
(`/tmp/opencode/g14close-scratchpad.md:76`); the same refresh was required after the 0.7.05
bump (`/tmp/opencode/bump05-scratchpad.md:46`). `--no-deps` is load-bearing: the env already
holds the heavy extras (torch, gguf) and a re-resolve is neither wanted nor needed. `uv` is
NOT a module inside the verify env; use the PATH binary at `/home/ubuntu/.local/bin/uv` with
`VIRTUAL_ENV` pointed at the env. Env binaries: `ruff`, `mypy`, `pytest`, `python`
(verify with `ls /opt/dlami/nvme/sia-hu-verify/bin`).

---

## 6. Verify the restored tree

From the repo root, with the verify env on PATH:

```bash
ruff check . && ruff format --check . && mypy src/ && pytest
git config --local --get core.hooksPath                 # expect: .githooks
test -e config/capture-proxy.toml && echo config-ok
ls ~/.config/opencode/agent/sia-*.md | wc -l            # expect: 7
```

Full chain details and the publication audit live in `operations/verify-chain.md`; command
variants and carrier CLI flags live in `operations/dev-commands.md`.

`unverified:` this checklist was reconstructed from measured incidents and file/flag reads,
not executed end-to-end on a blank clone. The four chain commands and the release mirror
diff need a real re-clone to prove; command above is the exact verification.

---

## 7. Sources

- Remotes / ignore rules: `git remote -v`, `.gitignore:42`, `:45`, `:66-78` (this worktree).
- Hooks and agent definitions: `git ls-tree -r --name-only gogs/master .githooks .opencode`,
  `git archive gogs/master .githooks | tar -t`, `git archive gogs/master .opencode | tar -t`
  (this worktree); rationale `/tmp/opencode/cigolden-sync/AGENTS.md:33-48`, `:767-769`.
- Config: `config/capture-proxy.toml`, `src/capture_proxy/__main__.py:191-199`, commit `9a37a9c`.
- Verify env incidents: `/tmp/opencode/g14close-scratchpad.md:76`,
  `/tmp/opencode/bump05-scratchpad.md:15-16,46`; guards `tests/test_version_consistency.py`.
- Package/list facts: `pyproject.toml:7`, `:25`, `:63-74`, `CHANGELOG.md:164`.
