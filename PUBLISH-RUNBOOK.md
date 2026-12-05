# PUBLISH RUNBOOK — sia-hu 0.7.05

**Purpose:** take the public release line — `c50a18c480b915c7176508cf51eeadf71eb35e3e` (release commit; sdist/wheel surface sealed) and the artifact-rebind tip of `origin/main` that carries `PUBLICATION-MANIFEST.json` — to PyPI + the tag, in order, with verification at each step.
**Ownership:** every step below is **human-executed and never-executed so far** — the W6 lane pushed `main` only (no tag, no publish). Expectations are measured at the release tree; they are NOT promises.
**Targets:** GitHub `moeshawky/sia-hu` = PUBLIC, and **this checkout is the public line** (`origin` = GitHub, `refs/heads/main` = the release line) — the 0.7.04-era temp-clone public swap below is history, not this cut's procedure. Last-verified inputs: 2026-12-05 at the release commit (DOCUMENTARIAN W6 lane).
**Tag:** `v0.7.05` — literal, not canonical; `publish.yml` triggers on `'v*'` (measured filter, `.github/workflows/publish.yml:3-6`), which matches it.

## Pre-flight (before anything moves)

### P1 — Re-run the chain on the exact commit you intend to tag
```bash
cd /opt/dlami/nvme/sia-hu            # public checkout, branch main
git rev-parse HEAD                   # expect the rebind tip on top of c50a18c; ancestry: git merge-base --is-ancestor c50a18c HEAD
ruff check . && ruff format --check . && mypy src/ && python -m pytest -q
```
Expected (measured in this lane at the release tree, verify env `/opt/dlami/nvme/sia-hu-verify` — `importlib.metadata` resolves `0.7.05` there before any run, the Cunha guard): exit 0 ×4 — `All checks passed!`, `288 files already formatted`, `Success: no issues found in 83 source files`, `2232 passed, 14 skipped`. Any divergence: stop; do not publish a tree that does not reproduce its own record. The 14th skip is an environment skip native to the restored carrier suite (`tests/test_taskclass_adversarial.py`); the other 13 are the pre-existing real-model/GGUF skips enumerated in `VERIFICATION-RESULTS.json`.

### P2 — Version-consistency proof (the bump guard)
```bash
python -m pytest tests/test_version_consistency.py -v   # expect: 5 passed
grep -n 'version = "0.7.05"' pyproject.toml            # expect: line 7
```
Guards every current-claim site (`pyproject.toml:7`, both `version.py` resolvers at `0.7.05`, `uv.lock` self-entry `0.7.5` — literal/canonical split raised at `780a7b6`, held). History lines (CHANGELOG, this file's 0.7.04 section) intentionally still carry older versions.

### P3 — Artifacts: built, measured, and what may be claimed
```bash
uv build                                   # already run at c50a18c (exit 0) — same command publish.yml runs
sha256sum dist/sia_hu-0.7.5-*              # canonical filenames — 0.7.05 canonicalizes to 0.7.5
unzip -p dist/sia_hu-0.7.5-py3-none-any.whl '*/METADATA' | grep ^Version   # expect: Version: 0.7.05
```
**Measured at the release commit:** wheel `dist/sia_hu-0.7.5-py3-none-any.whl` — 323,076 B, sha256 `d24d8139c4f8731e967d700abb171fcfb7aa0679ee2ea542e723355e1e2632ab`, 90 entries, METADATA probe `Version: 0.7.05` (literal), `twine check` PASSED. Sdist `dist/sia_hu-0.7.5.tar.gz` — 304,759 B, sha256 `92b5059243f4c8ad258e5fd365ae46c845735e209a61be122b63b25040d485d5` (`local_prebuild`), 96 entries (85 src + the 11-member non-src set), `twine check` PASSED.
**The hash discipline (0.7.4-proven asymmetry):** the WHEEL is reproducible — its 0.7.4 local hash matched the PyPI index digest byte-for-byte — so the wheel hash above is the expected upload identity, confirmed against the index post-publish. The SDIST is **not** reproducible across builder environments (0.7.4: local `921c61d1…f9e` / 299,644 B vs index `da0e7bd0…dd2` / 299,442 B; CI rebuilds via `publish.yml`). Therefore the sdist hash above is bound as `local_prebuild` only; the published sdist identity is rebound post-publish from `https://pypi.org/pypi/sia-hu/0.7.5/json` `.urls[]`. A release note claiming the wheel *filename* says 0.7.05 is a lie — filenames carry `0.7.5`; only METADATA carries the literal. **Post-publish proof (2026-12-05, tag `v0.7.05`):** the index serves `Version: 0.7.5` and BOTH published digests equal the values above byte-for-byte — wheel `d24d8139…2632ab` and sdist `92b50592…485d5` / 304,759 B. The `publish.yml` rebuild (uv 0.13.12, same toolchain) reproduced the sdist; the manifest rebind was a promotion, not a correction.
`dist/` also holds labeled prior-era builds (0.7.4 pair + 0.7.0b3 pair — history, not upload set; see `PUBLICATION-MANIFEST.json` `dist_prior_era_labeling`).

## Tag recipe

### T1 — Tag `v0.7.05` on the tag candidate (tip of `origin/main`), then push the tag
```bash
git tag -a v0.7.05 -m 'sia-hu 0.7.05 (final)' -m 'PEP 440 canonical 0.7.5; index name 0.7.5; METADATA literal 0.7.05'
git push origin v0.7.05
```
Pre-creation free check: `git ls-remote origin refs/tags/v0.7.05` → empty (measured 2026-12-05: public tags stop at `v0.7.04`).

## publish.yml — what to watch
The `v*` tag triggers: `uv build` → `twine check dist/*` → wheel listing → sdist audit → `uv publish` (trusted publishing, environment `pypi`). If `twine check` or the sdist audit goes red, the CI build diverged from the audited shape (wheel 90 / sdist 96 entries, measured at the release commit); stop and diff against the manifest's recorded contents. Remaining known-stale parts (gap-08, operator-decision; the forbid-list item was FIXED at `2d495ce`): `ci.yml` bare `uv run` steps re-lock as a side effect; the publish.yml wheel step prints names and asserts nothing.

## PyPI upload ordering
1. Pre-flight (P1–P3) green on the exact commit → 2. tag (T1; this lane already pushed `main`) → 3. `publish.yml` uploads via `uv publish` → 4. index proof + manifest sdist rebind (below).
**Version-free check (re-measured live 2026-12-05 by this lane):** the PyPI `releases` dict serves exactly `0.4.0`(yanked), `0.5.0`(yanked), `0.6.0`(yanked), `0.7.0b1`, `0.7.0b2`, `0.7.4` — **`0.7.5` absent → free** (`0.7.5` is the canonical form in which the literal `0.7.05` publishes). Re-check the same JSON endpoint if days have passed; NEVER upload a version the index already serves (post-publish, `0.7.5` is taken forever).

## Post-publish verification (clean environment, public index only)
```bash
curl -sf https://pypi.org/pypi/sia-hu/0.7.5/json | jq -r .info.version    # expect: 0.7.5 (404 early = propagation wait, not failure)
curl -s  https://pypi.org/pypi/sia-hu/0.7.5/json | jq -r '.urls[] | "\(.filename) \(.digests.sha256) \(.size)"'   # THE index ground truth: rebind the manifest sdist hash from here; confirm the wheel hash matches
pip install --no-cache-dir sia-hu==0.7.05                                                     # specifier normalizes to 0.7.5
python -c "import importlib.metadata as m; print(m.version('sia-hu'))"                        # expect: 0.7.05 — METADATA literal; index name/dist-info dir show canonical 0.7.5
pip install --no-cache-dir "sia-hu[headroom,gguf]==0.7.05" && python -m model_headroom --capabilities-json | python -m json.tool | head   # expect: schema_version "1", 7 records
```
Expected: base install → carrier imports + metadata + resolvers `(0.7.05, fallback=False)` exit 0; `model-headroom`/`refusal` without extras exit 1 (by design); extras install → capabilities payload parses (the 7-record payload is byte-identical to `CAPABILITY-MATRIX.json`, re-run at the release commit). `RELEASE-NOTES.md`'s install matrix below the 0.7.05 section is the 0.7.0b3-era record — re-run these proofs for the 0.7.5 artifacts before claiming a 0.7.05 install matrix (census C-107).

## Rollback (if the upload itself is wrong)
1. **Remove the release from the index:** yank (preferred) or delete the `0.7.5` files; a version number **cannot be reused once files existed** — the next attempt must canonicalize elsewhere (e.g. `0.7.06`).
2. **Move or delete the tag:** `git tag -d v0.7.05 && git push origin :refs/tags/v0.7.05`; re-tag after the fix.
3. The public commits stand (docs/releases just stop matching the index until the corrected release lands). The private `master` line never rolls back for a publish problem.
**Labeling:** the rollback branch is **never-executed**; procedure, not record.

---

# HISTORY — the 0.7.04 final cut (2026-12-05)

Dated record of the previous cut; anchors are the **private** line and remain true there. Census C-114 measured the anchor below: `b7f33c4d5100c00ac5184cbeef0ed3fea8f8c0e1` ("Raise version to 0.7.04 for final release", parent `749fa3e`) is real but **not an ancestor of public `main`** — the 0.7.04 line was published from the private clone via the temp-clone public swap.

- **Chain at `b7f33c4`:** exit 0 ×4 (`ruff check .`, `ruff format --check .` 261 files, `mypy src/` 83 files, `pytest` 1460 passed, 13 skipped in 22.05s); artifacts wheel `789cceec…d603` / sdist `921c61d1…f9e`, index upload `2026-12-05T08:58:44Z`; the wheel/PyPI byte-identity is the measurement behind the wheel-reproducibility discipline above, and the local-vs-index sdist delta is the measurement behind `local_prebuild`.
- **Tag-history quirk (measured at `dfa0ed0`):** `git tag` on the private clone showed only `v0.6.0` — 0.7.0b1/b2 were shipped to PyPI **untagged** (declared at `52d38d8`; gap-10). The later correction still stands: the PUBLIC repo carries `v0.4.0`…`v0.7.0b2` (GitHub refs API; the `v0.7.0b2` tag push completed publish.yml run `45210106365`), and `v0.7.0b3` was never tagged — the RC was superseded by the final cut. Tag-before-publish has been the practice since.
- **Public swap mechanism (G1–G4, used for that cut):** push private line to gogs → temp-clone the public repo → replace worktree contents except the 13-path exclusion set the public `.gitignore` carries → review the three-way delta (measured at `b19ced1`: 48 removes all under legacy `capture-proxy/`, 32 adds, 72 modifies) → `gitleaks detect --source .` (public target) → commit + push + tag. The remote-role prose in that section ("`git push origin master` # Gogs") predates this checkout's remote layout — today `origin` = GitHub (public), `gogs` = private.
- **Version-free check as measured for that cut:** releases dict ended `0.7.0b2` with `0.7.4` absent → free; `0.7.4` was then uploaded and is now the LIVE serving version.

*Inputs: PUBLICATION-MANIFEST.json (rebind, hashes, probe outputs, CI runs), RELEASE-GAP-LEDGER.json (gap-01/-08/-10/-12/-14), VERIFICATION-RESULTS.json (release_0_7_05 block + dated 0.7.04 history), /tmp/opencode/w6-scratchpad.md (this lane's measurements), and the 0.7.04-era WS-G/bump scratchpads for the history section.*
