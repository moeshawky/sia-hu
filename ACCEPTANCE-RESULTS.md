<!-- INTEGRATION PROVENANCE (DOCUMENTARIAN, 2026-12-05, at dfa0ed0)
Moved from /tmp/opencode/deliverables/ACCEPTANCE-RESULTS.md into the repo root; body preserved verbatim.
Raw evidence stays at the WS-G location: `acceptance_raw.log` and `acceptance_results.jsonl`
live in /tmp/opencode/deliverables/ (the "beside this file" phrasing below refers to that
directory). Working evidence: /tmp/opencode/acceptance/.

HEAD-range note (measured): the run was executed at 64b845e and its Appendix honestly
discloses the tree drift to b19ced1 mid-run; post-drift re-runs were green and the stored
evidence hash stayed bit-identical. The one behavioral change the Appendix anticipated —
EvidenceBundle.from_dict defaulting the three optional provenance keys — landed in dfa0ed0
exactly as described (additive-only; required keys still reject loudly).

Cross-check by the final compilation (2026-12-05): acceptance_results.jsonl carries 31
leg records, ALL PASS — 22 under the 10 matrix steps (steps 4/6/7/8/9/10 carry multiple
legs, e.g. step7 = compare/decide/verify/fixb/verify_tampered) and 9 under the 8 degraded
envs (env D carries loader+cli legs). 31 leg records -> 10 + 8 = 18 verdicts: counts
reconcile at verdict level; the "18/18" scorecard is accurate.

Drift corrections applied by re-measurement at dfa0ed0 (verdicts unaffected):
- Surprise 3 wording: load_gguf_config does NOT require expert_count unconditionally —
  gguf_loader.py:65 defaults it to 1 for _DENSE_ARCHITECTURES = {"qwen3_5_text","qwen35"}
  only; a dense llama-style GGUF (not in that set) takes missing_metadata via
  gguf_loader.py:521-525 -> _read_metadata_int(None). The observation stands; the line
  cite :439-453 is at different coordinates in the same blob (file unchanged since
  aa91aad). Tracked as gap-04 in RELEASE-GAP-LEDGER.json.
- Degraded-G says cross-device delta "~3e-4"; the quoted rank pair (30.4611 vs 30.4612)
  differs by 0.0001 (~1e-4, matching surprise 6). Direction of the finding (tolerance
  compare across devices) is unaffected. Tracked as gap-12.
-->

# WS-F End-to-End Acceptance Matrix — RESULTS
Sia-Hu release candidate @ `64b845e` (clean, read-only). Verify env: `/opt/dlami/nvme/sia-hu-verify/bin/python` (editable install resolves to repo `src/`).
Every exit below is the captured producer status (`>file; echo exit:$?` — never piped). Raw log: `acceptance_raw.log` beside this file. Machine-readable: `acceptance_results.jsonl`.

**Absence probe:** repo `src/` layout (single project; nested package checkouts removed 2026-11-29 per AGENTS.md) — both packages present. Model: mission path `/opt/dlami/models/Qwen2.5-VL-3B-Instruct` is **absent**; real measured path `/opt/dlami/nvme/models/Qwen2.5-VL-3B-Instruct` (7.1G via `du`) used throughout. Mission flag `--weight-pairs` is actually `--weight-pairs-file` (cli.py:85) — used as measured, not as remembered.

**Scorecard: 10/10 steps PASS, 8/8 degraded envs PASS.** Zero product-level failures. All mid-run reds were harness errors, corrected, both runs recorded below.

## Main matrix

| # | command (abridged) | exit | evidence excerpt | verdict |
|---|--------------------|------|------------------|---------|
| 1 | `-m model_headroom --model-path <3B> --output-format json` | 0 | R-03 `effective_rank` **status="computed"**, rank=30.4612, parent_shape=[11008,2048] (real gate_proj); composite=0.42856; coverage_metrics + evidence_state present; documented semantics recorded: default diagnostic ⇒ 0=success, 1=error, 2=decision-grade-not-met (cli.py:603) | PASS |
| 2 | `--capabilities` / `--capabilities-json` | 0 / 0 | JSON parses (`python -m json.tool`); `schema_version=='1'` (string, top key); 7 records; VERIFIED={instrumented_forward, offline_evidence_import}; proof-pointer tests EXIST and **PASSED** (not skipped): `test_capabilities.py::TestOfflineImportProof::test_persisted_bundle_reimports_in_fresh_process` (0.26s), `test_capabilities_real_model.py::test_native_forward_hooks_capture_real_activations` (3.97s, hard-gated on the same model dir) | PASS |
| 3 | same input, `--profile static`, field-diff vs #1 | 0 | `overall_headroom_score` **bit-identical** (`0.4285604673121752`); `coverage_metrics` **bit-identical**; `measurement_profile="static"` + `profile_view` present ONLY in profiled run; gap blocks carry `gap:/evidence:/cause:/action:` lines (format proven in #4/#10 stderr — static run itself had 0 gaps) | PASS |
| 4 | `--profile paired` (no `--intervention-record`) | 0 diag / 2 DG | Diagnostic: `composite_kind="prior_mixed_expectation"` + gap `"R-04 … requires an intervention record"` with evidence/cause/action. Decision-grade: exit 2, `DECISION-GRADE NOT MET`, refusal block names the missing class. Never a silent downgrade | PASS |
| 5 | `run_optimization_probe` (documented route; no CLI budget flag exists) — `max_forward_passes=0` and `max_seconds=0` budgets | 0 | status=`inconclusive`, `budget_exhausted=True`, `stopping_reason` set in BOTH starved cases; negative control (affordable budget) → `completed`, 2 grads — probe discriminates, `completed` never appeared under starvation | PASS |
| 6 | EvidenceStore: real `EvidenceBundle.to_dict` → store → **fresh subprocess** verify/`from_dict` → value-tamper | 0/0/0 | verify green (`verified:true`, hash `18a5506d…`); reimport field-intact; after mutating payload value `2.5→9.9`: `verified:false, reason:"hash mismatch"`, recorded≠actual hashes | PASS |
| 7 | paired CLI `compare → decide --store → verify` on synthetic docs | 0,0,0; tamper 1 | cycle green; **FIX-B**: index entry `parameters={thresholds:{coverage_threshold:0.8,abs_tol,rel_tol}, held_out_keys[5], coverage:1.0, metric_directions}`; after `summary` mutation → verify exit 1, `hash mismatch` + Cause/Action/Exit block | PASS |
| 8 | **CARRIER→AUTHORITY ROUND-TRIP** — HeadroomWriter (in-process, injected tensor_loader, no server) → `load_weight_pairs_from_json` → CLI on real model | 0,0,0 | see claim-proof record below | **PASS** |
| 9 | GGUF trinity via CLI: (i) absent path (ii) garbage bytes (iii) valid GGUF, full metadata, ZERO tensors | 1 / 0 / 0 | (i) `error: --model-path does not exist` + Cause/Action/Exit, no traceback (=file_not_found class); (ii) `warning: … GGUF magic invalid` (=invalid_gguf class), report renders, R-03 **skipped** not scored; (iii) `warning: no GGUF weight samples … tried ffn_gate, ffn_up, ffn_down` — the `[]` path, R-03 skipped, report renders | PASS |
| 10 | report shapes | 0,0,2 | legacy JSON: NO `measurement_profile`/`profile_view` top-level OR in metadata; profiled: both (top-level + metadata mirror); legacy human: `grep -c "MEASUREMENT PROFILE"` = 0; profiled human: section at line 70 (`MEASUREMENT PROFILE: static … decision grade (profile): no`); incomplete-profile decision-grade run: exit 2 + gap blocks with evidence/cause/action per signal | PASS |

## Step 8 — CLAIM-PROOF RECORD (anti-idiocy, full)

```yaml
claim:
  proposition: >
    The carrier's pair-writer, driven in-process over a synthetic eligible
    capture, emits a {capture_id}-weight_pairs.json that model_headroom's
    load_weight_pairs_from_json loads with the documented vocabulary intact,
    and the authority CLI scores that file on the REAL Qwen2.5-VL-3B checkpoint
    producing a valid report — the Iron Law seam (carrier emits, authority
    judges) works end-to-end in the installed system.
  requested_strength: VERIFIED
  scope: this repo @64b845e, verify env, GPU host, one synthetic dense-model capture + the 3B model
evidence:
  operation: |
    (a) HeadroomWriter(weights="all", signals={effective_rank}, injected loader)
        .write_async(UUID capture_id) — emitted sidecar + pair file (exit 0);
    (b) load_weight_pairs_from_json(pair file) (exit 0);
    (c) CLI --weight-pairs-file <carrier file> on the real 3B model (exit 0).
  raw_result: |
    (a) pair: layer model.layers.0.mlp.gate_proj.weight, gradient_status=
        "not_captured", sampling_mode="full_matrix", parent_shape=[4,3],
        truncated=false, expert_id=null;
    (b) 1 pair loaded: weight_shape=(4,3), gradient=None,
        gradient_status='not_captured', gradient_status_raw=None,
        sampling_mode='full_matrix', parent_shape=(4,3), truncated=False;
    (c) R-03 status="computed", rank=1.259, coverage=1.0, state="full",
        parent_shape=[4,3], sampling_mode="full_matrix"; overall=0.4849;
        evidence_state="partial_coverage"; no crash.
  source: /tmp/opencode/acceptance/{step8b_writer,step8_loader,step8_cli}.{out,err,json,.exit}
  freshness: executed 2026-12-05 against HEAD 64b845e, clean tree
proof_adequacy:
  claim_property: emitted artifact is accepted by the authority loader AND consumable by the CLI with documented vocabulary preserved
  measured_property: same — the actual consumer (loader function) and the real entry point (CLI on real model) executed on the real emitted file; producer exit 0 preserved per leg
  proof_type: runtime behavior on the real consumer path (default CLI configuration for leg c)
  entails_claim: true
  rationale: >
    No stub stands between carrier output and authority input: the file on
    disk was written by the carrier, read by the authority loader, then fed to
    the authority CLI. Vocabulary values ('not_captured','full_matrix') are
    asserted at the pair file, the loaded object, and the report data.
innocent_hypothesis:
  statement: the CLI re-derived R-03 from the real checkpoint and ignored the pair file (making the round-trip vacuous)
  distinguishing_probe: >
    Rejected by content — report data shows parent_shape=[4,3],
    singular_values_count=3, coverage=1.0: exactly the carrier's 4x3 synthetic
    pair; the checkpoint's real matrices are 11008x2048 (that path produced
    rank=30.46/coverage=0.023 in step 1 WITHOUT the pair file). The scored
    numbers could not have come from the checkpoint.
falsification:
  attempted: true
  operation: |
    (i) step-1 (same model, NO pair file) yields a structurally different
        R-03 record (rank 30.46, state "sampled", source fixture) — contrast
        proves the pair file is what step 8(c) scored;
    (ii) attempt-1 harness bug (non-UUID capture_id) produced ValidationError
         swallowed by _write_sync: pairs written, sidecar absent, exit still 0
         — observed, fixed, re-run (both runs in raw log);
    (iii) degraded C (truncated file) and D (bogus gradient_status) show the
         seam's failure semantics: named-file error exit 1, and FIX-B
         None+raw-preservation respectively — the seam does not launder junk.
  result: not refuted; all three probes consistent with the claim
verdict: VERIFIED
```

**Orphan-artifact observation (leg a, attempt 1):** pair file is written before sidecar validation; a non-UUID `capture_id` leaves a pair file with no sidecar and exit 0. In production the id is UUID-generated upstream (docstring: validated by `HeadroomRef`), so this is confined to manual/synthetic calls — flagged, not a release blocker.

## Degraded environments

| env | manipulation | exit | actual behavior | verdict |
|-----|--------------|------|-----------------|---------|
| A | `--model-path /nonexistent/model/dir` | 1 | `error: --model-path does not exist` + Cause/Action/Exit block; no traceback flood | PASS |
| B | unroutable HTTP(S)_PROXY + `--acquire --acquire-evidence-repo …` (no `--offline` flag exists; `timeout 100` guard) | 0 | `published evidence: class=unavailable … nothing was fabricated`; names the real cause `<urlopen error [Errno 111] Connection refused>`; completed well under 90s | PASS |
| C | pair file truncated mid-JSON | 1 | `Error loading weight pairs from <file>: JSON is malformed in <file>: …` — names file + flag + format pointer; no silent empty success | PASS |
| D | `gradient_status="definitely_not_a_status"` in pair file | 0,0 | loader: `gradient_status=None`, `gradient_status_raw='definitely_not_a_status'` (FIX-B: never laundered, never crashed); CLI report renders, R-03 computed | PASS |
| E | fresh interpreter, `CAPTURE_HEADROOM` unset, `import capture_proxy.headroom` | 0 | `sys.modules` check: torch/safetensors/numpy all ABSENT; `HeadroomWriter` importable standalone | PASS |
| F | store dir `chmod a-w` before second store | 0 | typed `OSError` surfaced; `index.json` byte-identical after — no partial-write corruption. (Attempt 1 rc=1 was my harness assuming an index file exists before first store) | PASS |
| G | `CUDA_VISIBLE_DEVICES=''` on step-1 command | 0 | completes; `metadata.device='cpu'` honestly reported; R-03 still computed (rank 30.4611 vs GPU 30.4612 — expected cross-device non-bit-identity, ~3e-4) | PASS |
| H | `--profile quantum` | 2 | argparse usage error, valid choices `{static,activity,optimization,paired,historical}` listed. Note: exit 2 is shared with decision-grade-not-met — distinguishable by stderr text | PASS |

## Failures

**None.** No step or degraded env showed a product-level failure at 64b845e.

Harness errors (both runs recorded in `acceptance_raw.log`):
1. step 8 attempt 1: non-UUID synthetic `capture_id` → sidecar absent (rc 0, caught by reading the output, not by trusting it). Re-run with UUID: all green.
2. step 6/7 tamper attempt: whitespace-only mutation is invisible to verify by design (hash covers re-serialized parsed JSON, `evidence_store.py:173-181`) — semantic mutation detects; whitespace does not. Used value mutations. (Behavior noted under surprises.)
3. step 9 iii attempts 1–2: fake GGUFs lacked `expert_count`, taking the `missing_metadata` branch instead of the empty-samples branch; rebuilt mirroring the loader's own test helper — third attempt hit the exact documented `[]` path.
4. degraded F attempt 1: assumed `index.json` exists pre-first-store; corrected (baseline store first).

## Surprises (observations against the release narrative — none blocking)

1. **Provenance asymmetry:** the authority's in-process weight sampling stamps R-03 `source_type="fixture"` (conservative), while a CLI-supplied pair file defaults to `source_type="measured"` unless `--weight-pairs-source-type` overrides. An operator feeding synthetic pairs without the flag over-claims; the override exists and is documented, but the default is the more generous side of the pair.
2. **Verify tamper-semantics:** integrity hash covers the re-serialized parse, so pure-whitespace/key-order edits to a stored artifact do NOT turn verify red (they do not change the parsed content). Semantic tampering is caught (demonstrated twice). Document-level honesty would benefit from a note; behavior itself is coherent.
3. **`load_gguf_config` requires `expert_count` unconditionally** (gguf_loader.py:439-453, `missing_metadata`) — a genuinely dense llama-style GGUF without that field fails metadata read even though the arch is dense. The GGUF sub-path is itself labeled `AVAILABLE_BUT_UNTESTED`, so this is consistent with the registry's honesty, but it is a real constraint the CLI trinity probe surfaced.
4. **Orphan pair file before sidecar validation** (step 8 attempt 1) — pair file is written before the `CapturedHeadroom` pydantic check; a rejected sidecar leaves the weight file behind with exit 0. Production ids are UUIDs upstream; synthetic/manual drivers must pass UUIDs.
5. Mission-sheet drift: model path prefix (`/opt/dlami/models` → `/opt/dlami/nvme/models`) and flag name (`--weight-pairs` → `--weight-pairs-file`). Both caught by reading the system, not the memo.
6. Cross-device numerics: R-03 rank differs at ~1e-4 between cuda and CPU runs of the identical command. Bit-identity holds only within a device (which is what step 3 tested); cross-device consumers must compare with tolerance.

## Gate

18/18 verdicts recorded honestly from captured producer exits + field-level reads (never exit alone — exit 0 was treated as suspicious wherever a field claim was at stake: step 9ii's exit 0 was accepted only after confirming R-03=`skipped`, and step 8's attempt-1 exit 0 was rejected as insufficient). FAILURES-as-INFORMATION clause unused: no product failure occurred at 64b845e.

## Appendix — tree drift during the run (honesty clause)

The mission header pinned `64b845e`. Mid-run, a parallel session (doc-wave) modified the shared working tree and committed `b19ced1` ("Raise version to 0.7.0b3"): version files + `uv.lock` only in the commit; the working tree additionally carries doc-comment edits to `profiles.py`/`safetensors_sampling.py`/`measurement-ontology.md`/`AGENTS.md` and ONE behavioral relaxation: `EvidenceBundle.from_dict` now defaults the three optional provenance keys (`raw[...]` → `raw.get(...)`, additive-only — strictly more tolerant for documents that already carry those keys, as every `to_dict` output does).

Post-drift re-validation (logged `rerun_*` in `acceptance_raw.log`): step 8 authority loader on the carrier pair file → identical vocabulary-landed result, rc 0; full step 6 store→fresh-subprocess-verify cycle → green, and the stored content hash is BIT-IDENTICAL (`18a5506d…`) across the drift, proving the parallel edits did not alter serialized evidence semantics. All 18 matrix verdicts stand; the version-bump commit touches no measured path.

*Artifacts: `/tmp/opencode/deliverables/ACCEPTANCE-RESULTS.md` (this file), `acceptance_raw.log` (all producer exits + command mapping), `acceptance_results.jsonl` (31 records). Working evidence: `/tmp/opencode/acceptance/`. Scratchpad: `/tmp/opencode/wsdf-scratchpad.md`.*
