# Golden seals — byte-identity locks for the frozen report contract

Authority-side documentation. Measured 2026-12-05 at `2d495ce` (version 0.7.05) against
`model_headroom/tests/golden/MANIFEST.json`, `model_headroom/tests/golden/generate_golden.py`,
`model_headroom/tests/test_profile_legacy_golden.py`, and `RELEASE-GAP-LEDGER.json` (gap-12).
No test was run for this document; every claim comes from a source read, a manifest hash
re-derivation, or a payload diff reproduced in the measurement record. In the line references
below, `MANIFEST.json`, `generate_golden.py`, and `test_profile_legacy_golden.py` are the three
files named above.

## 1. What the lock protects

The lock freezes the report wire of eight fixtures G1–G8, generated at the golden base commit
`0dd5f996d8d03eb147f91113d78d3db54c3563b4` (`MANIFEST.json` `golden_base_commit`; enforced by
`test_profile_legacy_golden.py:49`, `:234-269`) before profile code entered the tree. Fixture G1
covers the all-computed MoE path; G2 weight pairs without gradients; G3 all-`measured_zero`
gradients; G4 mixed zero/finite gradients; G5 dense `single_expert` exclusions; G6 no evidence;
G7 invalid arms; G8 synthetic source (`MANIFEST.json` fixture descriptions).

Three tiers, one kill criterion (`test_profile_legacy_golden.py:1-29`, `:332-437`):

| Tier | Guarantee | Site |
|------|-----------|------|
| 1 | Frozen fields re-canonicalize byte-for-byte: `overall_headroom_score`, `coverage_metrics`, `decision_grade`, `recommendations`, frozen metadata fields, and each signal's `status`/`data`/`source_type`/`verification_status` | `:332-370` |
| 2 | No silent new keys; only `measurement_profile`, `profile_view`, and metadata `measured_zero_disclosures` are additive | `:51-56`, `:372-398` |
| 3 | Profiles never recompute legacy: the frozen fields stay equal with a profile set | `:401-420` |

The suite is falsifiable: perturbing `DEFAULT_SIGNAL_WEIGHTS["effective_rank"]` must turn tier 1
red (`test_profile_legacy_golden.py:424-437`). An unfalsifiable lock is not a lock.

Canonicalization drops top-level `timestamp` and per-signal `duration_seconds`, rounds floats to
12 places, and serializes with `json.dumps(sort_keys=True, indent=2)`
(`generate_golden.py:14-16`, `:579-580`; `MANIFEST.json` `canonicalization`). The compute pin is
`device="cpu"`, one intra-op thread, deterministic algorithms — a context manager that restores
the caller's prior torch state, not an import side effect (`generate_golden.py:80-108`), enforced at
`run_fixture_canonical` (`:570-576`) and tier 3 (`test_profile_legacy_golden.py:409-411`).

**Byte identity is a host-dispatch property, not a device property.** `RELEASE-GAP-LEDGER.json`
gap-12 records the elimination matrix: device REFUTED (CUDA visible and hidden both byte-identical,
the fixtures already pin `cpu`), threads REFUTED, wheel REFUTED (PyPI `2.15.0` == local `+cu132`,
same `libtorch_cpu.so` md5), glibc REFUTED; runtime ISA/kernel dispatch CONFIRMED (an AVX2-masked
qemu cell computes a third stable value, rank `3.469072632157`). Measured today by payload diff
between the primary Intel seal and the AMD EPYC 7763 seal: 7 of 8 fixtures differ in last-digit
float32 fields (`coverage_metrics.lower_bound` `0.257522544296` vs `0.257522548172`; rank
`3.46907139152` vs `3.469071805066`), while G6 has zero diff paths — it computes no floats and is
host-invariant by construction. Pinning the device removed one drift channel; it did not make the
bytes universal.

## 2. How seals are keyed

A full environment fingerprint has six fields, read from `/etc/os-release`, `/proc/cpuinfo`,
`platform.machine()`, `torch.backends.cpu.get_cpu_capability()`, and `torch.__version__`
(`generate_golden.py:110-143`):

| Field | Example value (primary seal) |
|-------|------------------------------|
| `os_id` | `ubuntu` |
| `os_version_id` | `26.04` |
| `machine` | `x86_64` |
| `cpu_model` | `Intel(R) Xeon(R) Platinum 8559C` |
| `torch_cpu_capability` | `AVX512` |
| `torch_version` | `2.15.0+cu132` |

`python_version` is deliberately absent: no drift channel was observed (CI 3.12 and 3.13 run the
same locked packages), and the fail-closed dump still carries it for a future re-pin
(`:113-119`). `seal_id` is `sha256(json.dumps(fingerprint, sort_keys=True))[:16]`
(`:146-149`). All five seal ids in `MANIFEST.json` re-derive from their stored `environment`
objects; all 64 fixture hashes on disk match their manifest `sha256` entries.

A family match key has five fields: `cpu_vendor`, `os_id`, `os_version_id`,
`torch_cpu_capability`, `torch_version` (`generate_golden.py:162-168`). `cpu_vendor` is derived
case-insensitively from `cpu_model`; a model naming neither vendor yields `OTHER`
(`:171-184`). `machine` is excluded from the family key — every census member was x86_64, and an
unlicensed architecture cannot cross-lock (`:187-204`). `family_id` is
`"fam-" + sha256(json.dumps(match, sort_keys=True))[:16]`; it accepts either a full fingerprint
or a bare match dict, so registry entries are re-derivable and tamper-checkable (`:207-219`). All
three family ids in `MANIFEST.json` re-derive from their stored `match` fields.

Resolution order is exact SKU first, family second (`test_profile_legacy_golden.py:89-114`):

1. `seal_id(fingerprint)` hits a `seals[].id` → `exact`. Hosts green before the registry layer
   stay green on the same bytes.
2. Otherwise `family_id(fingerprint)` hits a `families[].id` → `family`. This changes *which*
   committed bytes a host is checked against, never how tightly.
3. Neither hits → `(None, None)` → fail closed with a dump.

Family entries own no golden bytes. Each is an additive pointer at a canonical seal's fixture
files and hashes, with a complete match key, an `evidence` line, and a re-derivable id; the
registry-integrity test rejects duplicate ids, id-namespace overlap, missing match fields,
`cpu_vendor == "OTHER"`, and any pointer whose file or hash differs from its canonical seal
(`test_profile_legacy_golden.py:271-329`).

Measured registry (`MANIFEST.json` `seals[]`, `families[]`):

| Seal id | CPU / capability | Role |
|---------|------------------|------|
| `1fd0a3dcce3666d3` | Intel Xeon Platinum 8559C / AVX512 | primary, dev host, root fixture files |
| `8fd0922b25a0b472` | Intel Xeon Platinum 8573C / AVX512 | CI run `47519482705` |
| `3c1a1b52d87c506a` | Intel Xeon 6975P-C / AVX512 | CI run `47520351563` |
| `be5f8b8ac42d44c3` | AMD EPYC 9V74 / AVX512 | CI run `47505736907` |
| `ec095dae8aefb95b` | AMD EPYC 7763 / AVX2 | CI run `47505235753` |

| Family id | Match (ubuntu 26.04, torch `2.15.0+cu132`) | Canonical seal |
|-----------|--------------------------------------------|----------------|
| `fam-57f368463bca8a78` | AMD / AVX512 | `ec095dae8aefb95b` |
| `fam-664295a401c8046b` | AMD / AVX2 | `ec095dae8aefb95b` |
| `fam-6df17331a80f74c0` | INTEL / AVX512 | `1fd0a3dcce3666d3` |

Two classes are deliberately left unlicensed: **Intel AVX2** and **ARM**. No Intel/AVX2 family
was ever observed, so none was written; an ARM-class model yields `cpu_vendor == "OTHER"`, which
the registry structurally refuses to license (`test_profile_legacy_golden.py:307-310`). Both fail
closed by design — an unlicensed class is a missing measurement, not a missing feature.

## 3. What happens on an unsealed host

There are two fail-closed arms, both with a byte-exact payload dump and neither with tolerance:

| Condition | Failure | Site |
|-----------|---------|------|
| No exact seal and no family match | `GOLDEN SEAL MISSING (fail-closed)` | `test_profile_legacy_golden.py:117-132` |
| Family matched, payload not byte-identical | `GOLDEN SEAL FAMILY MISMATCH (fail-closed)` | `:135-152` |

`_assert_golden_drift` routes a diff list to the family-mismatch arm when resolution was
`family`; an exact-seal diff stays a plain legacy-drift assertion (`:155-161`). The dump is
`payload_gz_b64`: gzip (level 9) of the serialized canonical fixture, then base64
(`generate_golden.py:222-230`). A red run carrying a dump is the system **working** — it is the
protocol for recording a new content class. Decorative locks (a green run that never compared the
bytes) are the failure mode this machinery exists to prevent.

Convergence procedure for an unsealed host:

1. Copy `payload_gz_b64` and the `fingerprint=` JSON from the CI log verbatim. Extract the token
   mechanically from the raw log; do not hand-copy a wrapped base64 line (the convergence
   scratchpad records a corruption of exactly that kind).
2. Decode: `printf '%s' '<payload_gz_b64>' | base64 -d | gunzip > fixture.json`. This command was
   round-trip verified against a manifest fixture (decoded JSON equals the source file).
3. Check the fingerprint fields and compare the decoded payload to the expected fixture. If the
   same fingerprint already has a family match, the failure is a content-class change, not a new
   environment.
4. Append evidence, never tolerance: run `model_headroom/tests/golden/generate_golden.py` on that
   host to write its seal directory and manifest events (`generate_golden.py:625-767`), or commit
   the exact-SKU seal entry with `id`, `environment`, `sealed_at`, `head`, `reason`, and all eight
   hashed fixtures. Add a family entry only when an equality matrix licenses it. Do not widen a
   comparison or add a numeric tolerance (`RELEASE-GAP-LEDGER.json` gap-12 `suggested_next`).
5. Re-verify the seal ids, fixture hashes, and the golden suite before the registry is trusted.

Worked example using today's real values. An unsealed CI leg reports the fingerprint
`{"cpu_model": "Intel(R) Xeon(R) Platinum 8370C CPU @ 2.80GHz", "machine": "x86_64", "os_id":
"ubuntu", "os_version_id": "26.04", "torch_cpu_capability": "AVX512", "torch_version":
"2.15.0+cu132"}` (the SKU drawn by run `47520848407`, recorded in
`/tmp/opencode/sealconverge-scratchpad.md`). Its `seal_id` is `bdf9cfcf920b909f` — absent from
`seals[]`, so no exact match. Its `family_id` is `fam-a09ec17d47ea549d` — present as the
INTEL/AVX512 family, so the payload is compared byte-for-byte against canonical seal
`1fd0a3dcce3666d3`; G1's expected hash there is
`cb8c9478d91df3471d07e01ec6951d4f485e8e016d5d35d9f9821e6afe846a48`. The 8370C dumps from that
run matched that class byte-for-byte (convergence scratchpad), so the family entry licenses it
without a new per-SKU seal; the later CI run `47522470545` was green with zero seal events. By
contrast, an Intel AVX2 host derives `fam-24b797beb32c3eff`, which is not in `families[]`: it fails
`GOLDEN SEAL MISSING` with a dump. An ARM-class host reports `cpu_vendor: OTHER` and also fails
missing, by construction.

## 4. Regeneration events (why every hash transition is on record)

The generator writes one event per fixture per run with `fixture`, `seal`, `old_sha256`, and
`new_sha256` (`generate_golden.py:693-700`) and appends new events to the previous list, never
dropping or rewriting it (`:755-759`). The provenance test requires those four fields on every
event (`test_profile_legacy_golden.py:261-268`).

`MANIFEST.json` holds 64 events: eight for each of the five seals and eight for each of the three
family ids. The breakdown, verified against the manifest:

- Two **real hash transitions**, both on the primary seal `1fd0a3dcce3666d3`: G3
  `04b162534b34…` → `dfaecc773a7a…`, G4 `6b7c5c39d976…` → `64454b32c129…`. Gap-12 records that
  these capture only the additive allowlisted `measured_zero_disclosures`; the frozen fields did
  not change. G1, G2, G5, G6, G7, and G8 kept their hashes.
- The other four environment seals were first recorded with `old_sha256: "none"` — new locks,
  not rewrites. Their payloads matched the primary or the AMD class byte-for-byte.
- The 24 family events carry `kind: "registry-family-consolidation"` and `old_sha256 ==
  new_sha256`, with reason "additive family pointer at canonical seal …; golden content
  unchanged". The families layer added matching breadth, not new bytes.

Every transition is on record so a reader can answer *which bytes moved, under which seal, and
why* without trusting a narrative. Supporting guards: the primary seal lives at the golden root
and every other environment gets its own directory, so no averaged compromise is possible
(`generate_golden.py:652-656`); every fixture is generated twice and any byte difference aborts
the run (`:673-680`); the generator refuses to run when `model_headroom` resolves outside its own
tree, so goldens cannot carry foreign provenance (`:583-605`).

## 5. The termination lesson

Per-SKU sealing against the unbounded GitHub free-runner fleet never converges. Each new CI leg
re-homed to another SKU: `8779b86` (EPYC 7763), `ef3373b` (EPYC 9V74), `d895b6a` (Xeon 8573C),
`6e18b53` (Xeon 6975P-C), and `e4230b4` added EPYC 9V45 and Xeon 8370C — five seals from an
eight-environment census, with the next leg always able to draw a sixth. All commit subjects are
verified on `origin/main`; the pin itself is `8c77673` "Pin golden locks to CPU; regenerate
fixtures for CI determinism".

The fleet's own fail-closed dumps became the census. Run `47520848407` drew two unsealed SKUs;
16 default-path payloads (G1–G8 from each) were mechanically extracted and round-trip verified
(`/tmp/opencode/sealconverge-scratchpad.md`). The equality matrix over eight environments × eight
fixtures showed zero intra-vendor divergence and 7/8 cross-vendor divergence (only host-invariant
G6 matched across vendors). Content-classes equal vendor-family-classes exactly — measured, not
assumed. `e4230b4` therefore added the three additive family entries, kept exact-SKU precedence,
and terminated the per-SKU chase; a later CI run (`47522470545`) was green with zero golden-seal
events in its logs.

The posture did not soften: an unlicensed environment still fails `GOLDEN SEAL MISSING`, and a
licensed family with byte-different content fails `GOLDEN SEAL FAMILY MISMATCH`. Both dump the
payload, and those dumps are what license the next registry entry. Do not answer a red seal run
with a tolerance band: a lock that accepts drift is decorative, and decorative locks are the
failure mode this system exists to prevent. Full elimination matrix, run ids, and convergence
provenance live in `RELEASE-GAP-LEDGER.json` gap-12 and `MANIFEST.json` `evidence`/`reason`
strings; `regeneration_events` is the on-disk hash trail.
