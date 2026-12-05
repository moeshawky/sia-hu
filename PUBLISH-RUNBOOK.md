# PUBLISH RUNBOOK — sia-hu 0.7.04 (final cut)

**Purpose:** take the release line at `b7f33c4` ("Raise version to 0.7.04 for final release") to PyPI + public GitHub, in order, with verification at each step.
**Ownership:** every step below is **human-executed and never-executed so far** — WS-G was prepare-only (nothing pushed, nothing published), and this compilation ran no publish step. Provenance of each expectation is named; expectations are NOT promises.
**Targets:** GitHub `moeshawky/sia-hu` = PUBLIC (secrets scan mandatory, no agentic artifacts); Gogs `moe/sia-hu` = LOCAL (private tree, agentic artifacts live here). Last-verified inputs: 2026-12-05 at `b7f33c4`.

## Pre-flight (before anything moves)

### P1 — Re-run the chain on the exact commit you intend to tag
```bash
cd /opt/dlami/nvme/sia-hu            # private clone, branch master
git rev-parse HEAD                   # expect b7f33c4d5100c00ac5184cbeef0ed3fea8f8c0e1 (or the lead's push commit on top)
ruff check . && ruff format --check . && mypy src/ && pytest
```
Expected (measured at `b7f33c4`, recorded in that commit's body): exit 0 ×4, `261 files already formatted`, `Success: no issues found in 83 source files`, `1460 passed, 13 skipped in 22.05s`. Any divergence: stop; do not publish a tree that does not reproduce its own record.

### P2 — Version-consistency proof (the bump guard)
```bash
pytest tests/test_version_consistency.py -v        # expect: 5 passed
grep -n 'version = "0.7.04"' pyproject.toml       # expect: line 7
```
Guards every current-claim site (`pyproject.toml:7`, both `version.py` resolvers, `uv.lock` self-entry). History lines (CHANGELOG, the dated Kaggle run record) intentionally still carry 0.7.0b2.

### P3 — Rebuild artifacts at the tag candidate and record NEW hashes
```bash
uv build                                        # same command publish.yml runs (Build step); hatchling backend
sha256sum dist/sia_hu-0.7.4*                      # canonical filenames — 0.7.04 canonicalizes to 0.7.4
```
**Rebuild walked at `b7f33c4` (bump session): `uv build` exit 0. Publish hashes:** wheel `789cceecfbfc0b14249c0edc72fc3e19fae50b189727dd151be7cfb9c2f8d603`, sdist `921c61d1f4349d7cfb6d0f6c4a6c5cb365d10bfbe14d0280586212c37ed73f9e` — same values recorded in `PUBLICATION-MANIFEST.json` (the sdist hash covers the operator-authorized `RELEASE-NOTES.md` include; the wheel is byte-identical to the pre-include build — measured). **The discipline:** `publish.yml` runs `uv build` from the tagged checkout, so any commit after `b7f33c4` re-runs P3 and re-records — the operator's local hashes must match the CI build's or the provenance story splits. (History: `dist/` also holds the `b19ced1`-era RC builds — wheel `9975552d…1e7ffa`, sdist `cc2f0ddc…31f6de` — superseded by the 0.7.4 rebuild and NOT release artifacts.)

## Tag recipe

### T1 — Tag `v0.7.04` on the public release commit (after step G4 below), then push the tag
```bash
git tag -a v0.7.04 -m 'sia-hu 0.7.04 (final)'
git push origin v0.7.04
```
History quirk to expect (`git tag` at `dfa0ed0` shows **only `v0.6.0`**): 0.7.0b1 and 0.7.0b2 were uploaded to PyPI **untagged** (declared at `52d38d8`, no tag — `wsg-scratchpad.md` S1; gap-10). `v0.7.0b3` is the first prerelease anchored in history; adopt tag-before-publish going forward. The `v*` tag is what triggers `publish.yml`.
**History correction measured at final-cut prep (2026-12-05, bump session):** the PUBLIC repo carries tags `v0.4.0`…`v0.7.0b2` (GitHub refs API) — the "untagged" claim above describes the PRIVATE clone's tag state at `dfa0ed0`, not the public repo; the `v0.7.0b2` tag push itself completed publish.yml run `45210106365` (success). No `v0.7.0b3` tag exists: the RC was superseded by this final cut, and `v0.7.04` ships under tag-before-publish.

## Public swap (AGENTS.md § "Syncing to public", temp-clone mechanism)

### G1 — Push the private line first
```bash
git push origin master          # Gogs, LOCAL target: agentic artifacts are fine here
```

### G2 — Temp-clone the public repo and swap in the private content
```bash
git clone https://github.com/moeshawky/sia-hu.git /tmp/release-cut
```
Replace the public worktree contents with the private HEAD **except** the exclusion set the public `.gitignore` already carries (measured: `AGENTS.md`, `.annotations/`, `.maat/`, `.maintenance/`, `.pi/`, `SESSION-*.md`, `next-session.md`, `thoughts.jsonl`, `.mcp.json`, `failed_reason.txt`, `.githooks/`, tool caches, `.venv/`, `dist/`). The public `.gitignore` stops the adds — nothing needs deleting (manifest step 4). This is NOT done by rebasing, and never by pushing private history to the public remote.

### G3 — Review the three-way delta, then stage and verify
```bash
git add -A
git diff --cached --name-only | grep -E 'AGENTS\.md|\.annotations|\.maat|\.maintenance|\.opencode|\.pi/|SESSION-|thoughts\.jsonl|\.mcp\.json|failed_reason|\.githooks'   # expect: NO output
git diff --cached --stat
```
Expected shape (WS-G measured at `b19ced1`; **recompute here — the delta at `b7f33c4`+ is authoritative**): **48 REMOVES** (all under legacy `capture-proxy/`; 36 of the 48 are carrier test files — the suite restoration is deferred, ADR-8), **32 ADDS** (golden fixtures, wave tests, `version.py` resolvers, `capabilities.py`/`profiles.py`, carrier root tests), **72 MODIFIES** (incl. the `.gitignore` swap itself, `uv.lock`, CHANGELOG, README, docs). One flag for the operator: `.codegraphinclude` is tracked public and MODIFIED — keep it or `git rm --cached` it (gap-08 territory).

### G4 — Secrets scan, commit, push
```bash
gitleaks detect --source .          # git-push-gate; PUBLIC target → mandatory
git commit -m 'Release 0.7.04'     # message carries the why
git push origin main
# then T1 above (tag on this public commit)
```

## publish.yml — what to watch, and its known-stale parts

The `v*` tag triggers: `uv build` → `twine check dist/*` → wheel listing → sdist audit → `uv publish` (trusted publishing, environment `pypi`).
**Warn the operator — measured at `dfa0ed0` (gap-08; operator-decision, edits not yet applied):**
- `ci.yml:37-43` runs **bare `uv run`** (re-locks as a side effect; the repo's own rule is `--locked`) — a lock drift would pass unnoticed.
- `publish.yml:41`'s forbidden tuple `('capture-proxy/','docs/maintenance/','SESSION-','AGENTS.md','.pi/','.codegraph/')` is **stale** vs the 13-path public exclusion set (missing `.maat/`, `.opencode/`, `.annotations/`, `.maintenance/`, `.pi/`-adjacent files, `thoughts.jsonl`, `.mcp.json`, `failed_reason.txt`, `next-session.md`, `.githooks/`, `uv.lock`) — structurally moot today (sdist include-whitelist) but it does not enforce the policy it names.
- The wheel step **prints names and asserts nothing**; a wheel that suddenly gains agentic files would pass.
- Expected failures that are NOT release bugs: none — if `twine check` or the sdist audit goes red, the build diverged from the audited shape; stop and diff against the manifest's recorded contents (wheel 90 entries / sdist 96 entries, measured at the `b7f33c4` rebuild incl. the operator-authorized `RELEASE-NOTES.md` sdist include).

## PyPI upload ordering

1. Pre-flight (P1–P3) green on the exact commit → 2. private push (G1) → 3. public swap + scan + push (G2–G4) → 4. tag (T1) → 5. `publish.yml` uploads via `uv publish`.
Version-free check before upload (re-measured live 2026-12-05 in the bump session): the PyPI `releases` dict serves exactly `0.4.0`(yanked), `0.5.0`(yanked), `0.6.0`(yanked), `0.7.0b1`, `0.7.0b2` — **`0.7.4` absent → free** (`0.7.4` is the canonical form in which the operator's literal `0.7.04` publishes; `0.7.0b3` was never uploaded). Re-check the same JSON endpoint if days have passed; NEVER upload a version the index already serves (`0.7.0b2` is taken forever — and post-publish, so is `0.7.4`).

## Post-publish verification (clean environment, public index only)

```bash
pip install --no-cache-dir sia-hu==0.7.04                    # from PUBLIC index, no local dist/
python -c "import importlib.metadata as m; print(m.version('sia-hu'))"   # expect: 0.7.04 — METADATA carries the literal; the index name and dist-info dir show canonical 0.7.4
python -m model_headroom --capabilities-json                   # needs the extras:
pip install --no-cache-dir "sia-hu[headroom,gguf]==0.7.04"    # authority CLI imports huggingface_hub (documented extra gap)
python -m model_headroom --capabilities-json | python -m json.tool | head   # expect: schema_version "1", 7 records
```
Expected (the `b19ced1`-build clean-venv proofs in the manifest's `install_proofs` are the RC-era measured record): same behavior on the final build — base install → carrier imports + metadata + resolvers `(0.7.04, fallback=False)` exit 0; `model-headroom`/`refusal` without extras exit 1 (by design); `[headroom,gguf]` → capabilities payload parses and is byte-identical to the sdist build's. Fresh PyPI propagation can take minutes — a 404 here is a wait, not a failure.

## Rollback (if the upload itself is wrong)

1. **Remove the release from the index:** yank (preferred) or delete the `0.7.4` files from the PyPI project page; a version number **cannot be reused once files existed** — the next attempt must be a version that canonicalizes to something other than `0.7.4` (e.g. `0.7.05`).
2. **Move or delete the tag:** `git tag -d v0.7.04 && git push origin :refs/tags/v0.7.04`; re-tag after the fix.
3. The public commit itself stands (the docs/releases page just stops matching the index until the corrected release lands). Private `master` never rolls back for a publish problem — it is the canon line.

**Labeling:** the rollback branch above is **never-executed** (nothing has been uploaded); it is the procedure, not a record.

*Inputs: PUBLICATION-MANIFEST.json (steps, exclusions, install proofs), AGENTS.md § "Current Repo Setup" (two-tree sync mechanism), wsg-scratchpad.md S1–S7 (PyPI state, version decision, sanitize delta), bump-scratchpad.md (b7f33c4 measurements: chain, artifacts, PyPI free-check, workflow forecast), gap-08/-10 in RELEASE-GAP-LEDGER.json.*
