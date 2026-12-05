# Verify chain — ruff → format → mypy → pytest

**Scope:** One root toolchain: one `pyproject.toml`, one `uv.lock`, three wheel packages
(`src/capture_proxy`, `src/model_headroom`, `src/sia` — `pyproject.toml:63-64`). The retired
per-package chains do not exist in this tree. Cross-references `operations/dev-commands.md`
(uv/verify-env commands), `operations/bootstrap.md` (re-clone checklist), `guides/quickstart.md`
(install), and `reference/file-layout.md` (layout).

**Last verified:** 2026-12-05 at `2d495ce` (version 0.7.05, `pyproject.toml:7`). Every command
and file:line below was read from source; no pytest/mypy/build was executed in the docs wave
(CPU reserved to other lanes). `unverified:` a fresh green chain — re-run §1 to produce one.

---

## 1. The chain

From the repo root, in this order:

```bash
ruff check . && ruff format --check . && mypy src/ && pytest
```

CI runs the same four steps through uv (`.github/workflows/ci.yml:36-43`):
`uv run ruff check .`, `uv run ruff format --check .`, `uv run mypy src/`,
`uv run pytest -q`. CI appends `-q` to pytest; a local bare `pytest` preserves the
`-v --tb=short` counts (`pyproject.toml:111`). CI's bare `uv run` is an operator decision
(gap-08) — do not change it in a docs wave; `uv lock --check` is the read-only lock probe.

**Order is load-bearing:** mypy catches type errors before the suite runs. Do not skip steps.

---

## 2. Step 1 — `ruff check .`

Lints the whole root tree, which includes all three `src/` packages. Root config
(`pyproject.toml:76-91`): `select = E,W,F,I,UP,B,SIM,RUF,S,C4,RET,TC,FA`, `E501` ignored
(the formatter owns line length), `extend-exclude = [".pi", "tools"]`. Test-specific ignores
live at `pyproject.toml:85-91` (`tests/*` allows `S101,S104,S603,S108` — the `S104` allowance
is a config VALUE under test, not a socket bind).

---

## 3. Step 2 — `ruff format --check .`

Checks formatting against the same root config and the same `.pi/`/`tools/` exclusions.
Non-zero exit means a file needs `ruff format`, not a hand-edit.

---

## 4. Step 3 — `mypy src/`

Type-checks `src/` under `strict = true` with `warn_return_any` and `warn_unused_ignores`
(`pyproject.toml:93-98`); mypy is pinned `>=2.4.1` in the dev extra (`pyproject.toml:25`).

**Never `mypy .`:** that sweeps `tests/` and reports pre-existing errors, so a clean
`mypy src/` result is replaced by unrelated noise. The older claim of "20 errors in 4
`tests/` files" is `unverified:` — it was not re-run under the docs wave's CPU constraint.
Verify it with `mypy .` from the repo root in the verify env (expect a non-zero exit and
the error list); compare against the clean `mypy src/`.

A prior measurement recorded 1m20s–3m03s for `mypy src/`; a timeout means *unmeasured*,
not green. Re-time with `time mypy src/`.

---

## 5. Step 4 — `pytest`

Runs the single root suite. Measured config (`pyproject.toml:108-112`):
`testpaths = ["model_headroom/tests", "tests"]`, `pythonpath = ["src"]`,
`addopts = "-v --tb=short"`, `asyncio_mode = "auto"`. There is no nested carrier suite:
`tests/test_smoke.py` (498 lines) and `tests/test_rerank.py` were restored into root `tests/`
by `9a37a9c`; the retired `capture-proxy/tests/` path must not be used.

**Two traps, both measured:**

1. The suite needs an editable install or collection fails with
   `ModuleNotFoundError: model_headroom`. After ANY version bump, the verify env's
   `dist-info` goes stale and version-consistency tests lie; refresh with
   `uv pip install --no-deps -e .` (recorded twice on 2026-12-05 in
   `/tmp/opencode/g14close-scratchpad.md:76` and `/tmp/opencode/bump05-scratchpad.md:46`).
2. `tests/conftest.py:52-60` aborts collection when `pytest-asyncio` is absent, so a
   green-looking partial run cannot hide the async `tests/test_upstream.py` surface.

**Coverage:** `pyproject.toml:114-116` sets
`source = ["capture_proxy", "model_headroom", "sia"]` (all three packages) and omits tests.
The floor is `fail_under = 90` (`pyproject.toml:119-120`, added in `03281ad`): 90, not 92,
because the measured carrier floor is 92% and oscillates ±1pp on a threading-dependent
branch. Plain `pytest` does not enable coverage; use
`pytest --cov=capture_proxy --cov=model_headroom --cov=sia --cov-report=term-missing`.

---

## 6. Publication surface audit (post-sync / pre-release)

**Purpose:** Close C-CAUSE-30c — the public-sync mechanism (clone public temp → replace
`.git` + `.gitignore`) previously had no second gate verifying the resulting tree is clean.
Run after a sync and before any release.

**1. Build and list the sdist:**

```bash
uv build --sdist
tar -tzf dist/*.tar.gz | sort
```

Expected content is exactly the include whitelist at `pyproject.toml:66-74`: `src/**`,
`pyproject.toml`, `README.md`, `LICENSE`, `CHANGELOG.md`, `RELEASE-NOTES.md`. **No `docs/`
ship at all** — the old `publish.yml` comment claiming `docs/capture-proxy/` was "kept by
design" was false and was corrected in this wave.

**2. Fail closed on forbidden names** (mirror of `.github/workflows/publish.yml:47-62`;
keep the tuple in sync with it — these are forbidden names, not files expected to exist):

```bash
python - <<'PY'
import glob, tarfile
tar = tarfile.open(glob.glob('dist/*.tar.gz')[0])
names = tar.getnames()
root = names[0].split('/', 1)[0] + '/' if names else ''
rel = [n[len(root):] if n.startswith(root) else n for n in names]
forbidden = (
    '.annotations/', '.codegraph/', '.githooks/', '.maat/', '.maintenance/',
    '.mcp.json', '.opencode/', '.opencode/agents/', '.pi/', 'AGENTS.md',
    'SESSION-', 'failed_reason.txt', 'next-session.md', 'thoughts.jsonl',
)
leaks = [n for n in rel if n.startswith(forbidden)]
print('LEAK DETECTED' if leaks else 'sdist clean', leaks)
raise SystemExit(1 if leaks else 0)
PY
```

The forbidden token is `.maintenance/` (`.gitignore:70`, `publish.yml:52`), NOT
`docs/maintenance/`: that path was never in the public exclude policy. `capture-proxy/`
was a nested-checkout path retired with the suite restoration (`9a37a9c`); it is not a
forbidden token and is absent from the tree.

**3. Cross-check ignore rules on the public tree:**

```bash
for p in AGENTS.md .githooks/ .maat/ .opencode/ .pi/ .codegraph/; do
  git check-ignore -q "$p" && echo "ignored: $p" || echo "NOT ignored: $p"
done
```

Every line must print `ignored:` (rules at `.gitignore:42`, `:45`, `:66-78`). The old
`git check-ignore ... || echo "public tree clean"` one-liner printed "clean" on a PARTIAL
non-ignore — it cannot be used as a gate.

---

## 7. Single-root reference

| Aspect | Measured value |
|--------|----------------|
| Lint | `ruff check .` (`pyproject.toml:76-91`) |
| Format | `ruff format --check .` (`.github/workflows/ci.yml:39`) |
| Types | `mypy src/` only (`pyproject.toml:93-98`); never `mypy .` |
| Tests | `pytest` from root; `["model_headroom/tests", "tests"]` (`pyproject.toml:109`) |
| Coverage | three sources, `fail_under = 90` (`pyproject.toml:114-120`) |
| Lock | one `uv.lock`; `uv run --locked` avoids re-lock side effects; CI uses bare `uv run` |
| Verify env | `/opt/dlami/nvme/sia-hu-verify` — setup in `operations/bootstrap.md` |

---

## 8. Cross-references

- `operations/dev-commands.md` — uv commands, verify-env refresh, carrier CLI
- `operations/bootstrap.md` — re-clone checklist (hooks, private agents, remotes, verify env)
- `guides/quickstart.md` — install and first run
- `reference/file-layout.md` — repo layout and where `src/` lives
