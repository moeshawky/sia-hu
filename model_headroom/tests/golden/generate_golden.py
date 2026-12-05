"""WS-C W0 golden-lock fixture generator.

Builds the eight deterministic golden fixtures of the WS-C design (§4.2) and
serializes each through the report wire format. Goldens are generated at the
golden base commit in a dedicated git worktree, never from a tree that already
carries profile code (the Sable failure mode: self-fulfilling goldens).

Provenance guards, both enforced at runtime:
- the generator asserts ``model_headroom`` resolves inside the tree the
  generator itself runs from (the worktree), aborting otherwise;
- every fixture is built, run, and canonicalized TWICE; any byte difference
  aborts the whole generation (determinism proof, design §4.2.4).

Canonicalization (design OQ-8): floats rounded to 12 decimals; top-level
``timestamp`` and per-signal ``duration_seconds`` dropped;
``json.dumps(..., sort_keys=True, indent=2)``.

Compute pin (CI repair 2026-12-05, run 47501799942): golden values are frozen
for device=cpu, one intra-op thread, and deterministic algorithms
(``cpu_determinism``). Byte identity is additionally keyed per environment
class: MANIFEST.json carries ``seals`` (id, environment fingerprint, file
hashes), a ``compute_pin``, and ``regeneration_events``. Regeneration at HEAD
is legitimate for a pin/manifest repair when the frozen fields are unchanged
and every hash transition is recorded; the base-commit guard still forbids
generating goldens from foreign trees.

Seal registry granularity (convergence 2026-12-05, run 47520848407): the
per-SKU seal chase against the unbounded GitHub free-runner fleet ended with
a measured decision — the fleet census proved payload content-classes coincide
with vendor families, so MANIFEST.json may additively carry ``families``
(match key ``cpu_vendor`` + os_id + os_version_id + torch_cpu_capability +
torch_version, pointing at a canonical per-family seal directory). Exact-SKU
seals keep precedence; families are evidence-licensed breadth, not tolerance,
and any payload outside a licensed family or byte-different inside one still
fails closed with a dump.

The module is import-safe: importing it defines builders and helpers only;
generation runs under ``main()``. The regression suite
(``model_headroom/tests/test_profile_legacy_golden.py``) loads it via
importlib to reuse the exact fixture builders and canonicalizer.
"""

from __future__ import annotations

import argparse
import base64
import contextlib
import gzip
import hashlib
import json
import platform
import shutil
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

import torch

from model_headroom.acquire.activations import FFNChannelStats
from model_headroom.analysis.orchestrator import run_analysis
from model_headroom.device import resolve_device
from model_headroom.models.types import (
    ExpertActivationData,
    ExpertWeights,
    GradientProvenance,
    GradientWeightPair,
    IsoFLOPPoint,
    LossDataPoint,
)
from model_headroom.reporting.json_report import generate_json_report

GENERATOR_VERSION = 1
FLOAT_PLACES = 12

# The frozen compute pin of the golden lock (CI repair 2026-12-05, run
# 47501799942): every golden value is produced with device="cpu", exactly one
# intra-op thread, and torch deterministic algorithms enabled. The pin is a
# context manager, not an import side effect, so importing this module (the
# regression suite and four sibling profile tests do) changes no caller's
# global torch state.
COMPUTE_PIN_DEVICE = "cpu"
COMPUTE_PIN_THREADS = 1


@contextlib.contextmanager
def cpu_determinism() -> Iterator[None]:
    """Pin torch to the golden compute environment for one block of work.

    Sets single intra-op threading and deterministic algorithms, restoring the
    previous settings on exit. This removes threading as a drift channel; the
    residual cross-host channel (runtime SIMD dispatch) is handled by the
    environment-keyed seals in MANIFEST.json, not here.
    """
    prev_threads = torch.get_num_threads()
    prev_deterministic = torch.are_deterministic_algorithms_enabled()
    torch.set_num_threads(COMPUTE_PIN_THREADS)
    torch.use_deterministic_algorithms(True)
    try:
        yield
    finally:
        torch.use_deterministic_algorithms(prev_deterministic)
        torch.set_num_threads(prev_threads)


def environment_fingerprint() -> dict[str, str]:
    """Identify the environment class a golden seal is valid for.

    Dimensions (each one measured necessary or measured harmless on the
    2026-12-05 CI drift): OS image (os_id + os_version_id), CPU ISA surface
    (machine, cpu_model, torch_cpu_capability), and torch build
    (torch_version). python_version is deliberately absent: no python-version
    drift channel was observed (CI 3.12 and 3.13 run the same locked
    packages), and the fingerprint dump in the suite's fail-closed message
    carries it for a future re-pin.
    """
    os_release: dict[str, str] = {}
    try:
        for line in Path("/etc/os-release").read_text().splitlines():
            key, _, value = line.partition("=")
            os_release[key] = value.strip('"')
    except OSError:
        pass
    cpu_model = "unknown"
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                cpu_model = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    return {
        "os_id": os_release.get("ID", "unknown"),
        "os_version_id": os_release.get("VERSION_ID", "unknown"),
        "machine": platform.machine(),
        "cpu_model": cpu_model,
        "torch_cpu_capability": torch.backends.cpu.get_cpu_capability(),
        "torch_version": torch.__version__,
    }


def seal_id(fingerprint: dict[str, str]) -> str:
    """Short stable id for an environment fingerprint (sha256 prefix)."""
    payload = json.dumps(fingerprint, sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


# Vendor-family granularity (convergence 2026-12-05, run 47520848407). The
# equality matrix over every fail-closed dump ever produced by the fleet
# (8 environments x 8 fixtures, scratchpad /tmp/opencode/sealconverge-
# scratchpad.md) shows payload content-classes coincide exactly with vendor
# families: all observed AMD SKUs compute byte-identical fixtures (across
# AVX2 and AVX512 capability strings AND SKU generations), all observed Intel
# SKUs agree with the primary seal, and the two classes differ on every
# computed fixture. A family entry therefore licenses breadth the evidence
# already proves — never tolerance: anything outside a licensed family, or
# byte-different inside one, still fails closed with a payload dump.
FAMILY_MATCH_FIELDS = (
    "cpu_vendor",
    "os_id",
    "os_version_id",
    "torch_cpu_capability",
    "torch_version",
)


def cpu_vendor(cpu_model: str) -> str:
    """Vendor family token derived from a /proc/cpuinfo model name.

    One clean deterministic function, case-insensitive because the fleet
    census contains the same Intel SKU reported both as "Intel(R) Xeon(R)..."
    and "INTEL(R) XEON(R)...". A model naming neither vendor yields "OTHER",
    which matches no licensed family and keeps the fail-closed posture.
    """
    upper = cpu_model.upper()
    if "AMD" in upper:
        return "AMD"
    if "INTEL" in upper:
        return "INTEL"
    return "OTHER"


def family_fingerprint(fingerprint: dict[str, str]) -> dict[str, str]:
    """Family match key derived from a full environment fingerprint.

    Replaces cpu_model with its derived cpu_vendor and keeps every dimension
    on which the census observed class structure (OS image, torch CPU
    capability, torch build). ``machine`` is absent: every census member is
    x86_64, and any other architecture reports a cpu_vendor no licensed
    family matches, so it fails closed rather than cross-locks.
    """
    match = {
        key: value
        for key, value in fingerprint.items()
        if key in FAMILY_MATCH_FIELDS and key != "cpu_vendor"
    }
    match["cpu_vendor"] = cpu_vendor(fingerprint.get("cpu_model", "unknown"))
    for key in FAMILY_MATCH_FIELDS:
        match.setdefault(key, "unknown")
    return match


def family_id(fingerprint: dict[str, str]) -> str:
    """Stable id for a family match key (``fam-`` prefix + sha256 prefix).

    Accepts a full environment fingerprint (cpu_vendor derived) or a bare
    match dict (registry entries), so a family id in MANIFEST.json is
    re-derivable from its stored match fields and tamper-checkable.
    """
    if "cpu_model" in fingerprint:
        match = family_fingerprint(fingerprint)
    else:
        match = {key: fingerprint.get(key, "unknown") for key in FAMILY_MATCH_FIELDS}
    payload = json.dumps(match, sort_keys=True)
    return "fam-" + hashlib.sha256(payload.encode()).hexdigest()[:16]


def payload_dump(canonical: dict[str, Any]) -> str:
    """Compact, log-safe dump of one canonicalized fixture payload.

    Used by the regression suite's fail-closed message so a host with no
    committed seal records its own byte-exact payload in the CI log; gzip keeps
    the per-fixture line count small enough for one annotation-free log block.
    """
    text = _serialize_golden(canonical)
    return base64.b64encode(gzip.compress(text.encode(), compresslevel=9)).decode()


MODEL_NAME = "golden-lock-test"
MODEL_PATH = "/tmp/golden-lock-model"
DATASET_HASH = "golden-lock-dataset-sha256-0dd5f99"

# Frozen numeric field set of the golden contract (design §4.1, tier 1).
FROZEN_TOP_LEVEL_FIELDS = (
    "overall_headroom_score",
    "decision_grade",
    "recommendations",
)
FROZEN_METADATA_FIELDS = (
    "evidence_state",
    "composite_kind",
    "composite_prior",
    "composite_applicable_weight",
    "composite_measured_weight",
    "decision_grade_gaps",
)


def _matrix(rows: int, cols: int, *, phase: int = 0) -> torch.Tensor:
    """Deterministic 2-D float32 pattern.

    Pure integer-mod arithmetic mapped into [0.25, 0.75]: no RNG, no
    transcendentals, so the same inputs produce byte-identical tensors on any
    platform. Used for weights, gradients, and expert matrices alike.
    """
    i = torch.arange(rows, dtype=torch.float32).unsqueeze(1)
    j = torch.arange(cols, dtype=torch.float32).unsqueeze(0)
    pattern = ((i * 31 + j * 17 + phase * 7) % 101) / 101.0
    return pattern * 0.5 + 0.25


def _zero_matrix(rows: int, cols: int) -> torch.Tensor:
    return torch.zeros(rows, cols, dtype=torch.float32)


def _inf_matrix(rows: int, cols: int) -> torch.Tensor:
    return torch.full((rows, cols), float("inf"), dtype=torch.float32)


def _gradient_provenance() -> GradientProvenance:
    # model_revision MUST equal MODEL_NAME: the decision-grade identity gate
    # (scoring.py) rejects a provenance revision that names a different model.
    return GradientProvenance(
        model_revision=MODEL_NAME,
        dataset_hash=DATASET_HASH,
        dataset_type="golden-lock-synthetic",
        token_count=1_000_000,
        batch_count=100,
        loss_function="cross_entropy",
        source_type="measured",
        verification_status="verified",
    )


def _common_kwargs() -> dict[str, Any]:
    """Provenance stamps shared by every evidence-bearing fixture
    (design §4.2.2: unstamped runs freeze a degenerate coverage-0.0 baseline)."""
    return {
        "model_name": MODEL_NAME,
        "model_path": MODEL_PATH,
        "architecture": "moe",
        "device": "cpu",
        "effective_rank_sampling_mode": "full_matrix",
        "weight_pairs_source_type": "measured",
        "weight_pairs_verification_status": "verified",
        "gradient_provenance": _gradient_provenance(),
    }


def _channel_stats(layer_name: str, *, dead_channels: int) -> FFNChannelStats:
    """Eight-channel stats; the first ``dead_channels`` channels are exactly
    dead (max == 0 and min == 0), the rest carry deterministic activity."""
    channels = 8
    active = channels - dead_channels
    idx = [float(i) for i in range(active)]
    return FFNChannelStats(
        layer_name=layer_name,
        branch="down",
        channels=channels,
        tokens_observed=64,
        rms=tuple([0.0] * dead_channels + [0.4 + 0.05 * v for v in idx]),
        mean=tuple([0.0] * dead_channels + [0.02 * v - 0.05 for v in idx]),
        abs_mean=tuple([0.0] * dead_channels + [0.3 + 0.04 * v for v in idx]),
        nonzero_fraction=tuple([0.0] * dead_channels + [0.9] * active),
        min=tuple([0.0] * dead_channels + [-0.5 - 0.03 * v for v in idx]),
        max=tuple([0.0] * dead_channels + [0.6 + 0.03 * v for v in idx]),
    )


def _g1_full_evidence_moe() -> dict[str, Any]:
    """All-computed path: every signal computed from measured, verified,
    full-matrix evidence with complete gradient provenance."""
    loss_curve = [
        LossDataPoint(tokens_trained=100_000_000 * (k + 1), validation_loss=loss)
        for k, loss in enumerate(
            [3.0, 2.4, 1.9, 1.5, 1.2, 1.0, 0.9, 0.8998, 0.8997, 0.8996]
        )
    ]
    isoflop_points = [
        IsoFLOPPoint(compute_flops=1e18, model_params=10_000_000, measured_loss=2.0),
        IsoFLOPPoint(compute_flops=1e19, model_params=100_000_000, measured_loss=1.5),
        IsoFLOPPoint(compute_flops=1e20, model_params=1_000_000_000, measured_loss=1.2),
        IsoFLOPPoint(
            compute_flops=1e21, model_params=10_000_000_000, measured_loss=1.0
        ),
    ]
    weight_pairs = [
        GradientWeightPair(
            gradient=_matrix(16, 16, phase=k) * 0.01 * (k + 1),
            weight=_matrix(16, 16, phase=k + 100),
            layer_name=f"layer_{k}",
        )
        for k in range(5)
    ]
    return {
        **_common_kwargs(),
        "loss_curve": loss_curve,
        "isoflop_points": isoflop_points,
        "weight_pairs": weight_pairs,
        "mlp_channel_stats": [
            _channel_stats("layers.0.mlp", dead_channels=2),
            _channel_stats("layers.1.mlp", dead_channels=1),
        ],
        "mlp_source_type": "measured",
        "mlp_verification_status": "verified",
        "training_source_type": "measured",
        "training_verification_status": "verified",
        "activation_data": ExpertActivationData(
            metadata={
                "num_experts": 4,
                "num_experts_architectural": 4,
                "num_layers": 1,
            },
            layers={"0": {"0": 25, "1": 25, "2": 25, "3": 25}},
        ),
        "expert_weight_sets": [
            ExpertWeights(
                expert_weights=[_matrix(32, 64, phase=p) for p in (0, 37, 74)],
                layer_name="layer_0",
            )
        ],
    }


def _g2_weights_only() -> dict[str, Any]:
    """Weight pairs without gradients: R-04 no_gradient arm, R-03 computed."""
    weight_pairs = [
        GradientWeightPair(
            gradient=None,
            weight=_matrix(16, 16, phase=k + 100),
            layer_name=f"layer_{k}",
        )
        for k in range(3)
    ]
    return {**_common_kwargs(), "weight_pairs": weight_pairs}


def _g3_all_measured_zero() -> dict[str, Any]:
    """The F3 case: every gradient measured and exactly zero. R-04 status is
    measured_zero on every layer; today the composite treats it as neutral and
    coverage stays 0.0 — the golden freezes that baseline."""
    weight_pairs = [
        GradientWeightPair(
            gradient=_zero_matrix(16, 16),
            weight=_matrix(16, 16, phase=k + 100),
            layer_name=f"layer_{k}",
        )
        for k in range(4)
    ]
    return {**_common_kwargs(), "weight_pairs": weight_pairs}


def _g4_mixed_zero() -> dict[str, Any]:
    """Composition-asymmetry case: one measured-zero layer among three finite
    ones. Zeros already count here (is_high_pressure=False passes the
    ``is not None`` filter) — the golden freezes that arithmetic."""
    weight_pairs = [
        GradientWeightPair(
            gradient=_zero_matrix(16, 16)
            if k == 0
            else _matrix(16, 16, phase=k) * 0.02,
            weight=_matrix(16, 16, phase=k + 100),
            layer_name=f"layer_{k}",
        )
        for k in range(4)
    ]
    return {**_common_kwargs(), "weight_pairs": weight_pairs}


def _g5_dense() -> dict[str, Any]:
    """Dense architecture: R-06/R-07 take the single_expert exclusion arm."""
    weight_pairs = [
        GradientWeightPair(
            gradient=_matrix(16, 16, phase=k) * 0.02,
            weight=_matrix(16, 16, phase=k + 100),
            layer_name=f"layer_{k}",
        )
        for k in range(2)
    ]
    return {**_common_kwargs(), "architecture": "dense", "weight_pairs": weight_pairs}


def _g6_empty() -> dict[str, Any]:
    """No evidence at all: all seven signals skipped, insufficient_evidence."""
    return {
        "model_name": MODEL_NAME,
        "model_path": MODEL_PATH,
        "architecture": "moe",
        "device": "cpu",
    }


def _g7_invalid_arms() -> dict[str, Any]:
    """Three unusable arms in one signal: nonfinite gradient, zero weight,
    missing gradient. Distinct element statuses promote to SignalResult
    status 'error' (orchestrator list-promotion rule)."""
    weight_pairs = [
        GradientWeightPair(
            gradient=_inf_matrix(16, 16),
            weight=_matrix(16, 16, phase=100),
            layer_name="layer_inf",
        ),
        GradientWeightPair(
            gradient=_matrix(16, 16, phase=3) * 0.02,
            weight=_zero_matrix(16, 16),
            layer_name="layer_zero_weight",
        ),
        GradientWeightPair(
            gradient=None,
            weight=_matrix(16, 16, phase=102),
            layer_name="layer_no_gradient",
        ),
    ]
    return {**_common_kwargs(), "weight_pairs": weight_pairs}


def _g8_synthetics_source() -> dict[str, Any]:
    """Synthetic, unverified weight pairs with no gradient provenance: the
    unverified-computed gap path plus the gradient-provenance-incomplete gap."""
    weight_pairs = [
        GradientWeightPair(
            gradient=_matrix(16, 16, phase=k) * 0.02,
            weight=_matrix(16, 16, phase=k + 100),
            layer_name=f"layer_{k}",
        )
        for k in range(2)
    ]
    kwargs = _common_kwargs()
    kwargs.pop("gradient_provenance")
    kwargs["weight_pairs_source_type"] = "synthetic"
    kwargs["weight_pairs_verification_status"] = "unverified"
    return {**kwargs, "weight_pairs": weight_pairs}


FIXTURE_BUILDERS: dict[str, Callable[[], dict[str, Any]]] = {
    "G1": _g1_full_evidence_moe,
    "G2": _g2_weights_only,
    "G3": _g3_all_measured_zero,
    "G4": _g4_mixed_zero,
    "G5": _g5_dense,
    "G6": _g6_empty,
    "G7": _g7_invalid_arms,
    "G8": _g8_synthetics_source,
}

FIXTURE_FILENAMES: dict[str, str] = {
    "G1": "G1_full_evidence_moe.golden.json",
    "G2": "G2_weights_only.golden.json",
    "G3": "G3_all_measured_zero.golden.json",
    "G4": "G4_mixed_zero.golden.json",
    "G5": "G5_dense.golden.json",
    "G6": "G6_empty.golden.json",
    "G7": "G7_invalid_arms.golden.json",
    "G8": "G8_synthetic_source.golden.json",
}

FIXTURE_DESCRIPTIONS: dict[str, str] = {
    "G1": "all-computed MoE path: loss+isoFLOP+weight pairs+channel stats+routing+experts",
    "G2": "weight pairs without gradients: R-04 no_gradient arm",
    "G3": "all measured_zero gradients (F3 case): R-04 status measured_zero",
    "G4": "mixed zero+finite gradients: R-04 computed with zeros participating",
    "G5": "dense architecture: R-06/R-07 single_expert exclusion arms",
    "G6": "no evidence: all signals skipped, insufficient_evidence",
    "G7": "invalid arms: inf gradient + zero weight + missing gradient",
    "G8": "synthetic unverified source without gradient provenance: gap paths",
}


def build_fixture_kwargs(name: str) -> dict[str, Any]:
    """Return a fresh kwargs dict for one fixture (public for the suite)."""
    try:
        builder = FIXTURE_BUILDERS[name]
    except KeyError:
        msg = f"unknown fixture {name!r}; valid: {sorted(FIXTURE_BUILDERS)}"
        raise ValueError(msg) from None
    return builder()


def golden_filename(name: str) -> str:
    try:
        return FIXTURE_FILENAMES[name]
    except KeyError:
        msg = f"unknown fixture {name!r}; valid: {sorted(FIXTURE_FILENAMES)}"
        raise ValueError(msg) from None


def _canonical_floats(obj: Any) -> Any:
    if isinstance(obj, float):
        return round(obj, FLOAT_PLACES)
    if isinstance(obj, dict):
        return {key: _canonical_floats(value) for key, value in obj.items()}
    if isinstance(obj, list):
        return [_canonical_floats(value) for value in obj]
    return obj


def report_to_golden_dict(report: Any) -> dict[str, Any]:
    """Canonical wire dict of a report: timestamp and duration_seconds dropped,
    floats rounded to FLOAT_PLACES. Deterministic given the report."""
    wire: dict[str, Any] = json.loads(generate_json_report(report))
    wire.pop("timestamp", None)
    for signal in wire.get("signals", []):
        signal.pop("duration_seconds", None)
    return _canonical_floats(wire)


def run_fixture_canonical(name: str, **overrides: Any) -> dict[str, Any]:
    """Build, run, and canonicalize one fixture under the golden compute pin.

    The device override is forced last: no caller can re-point golden compute
    off CPU (resolve_device must agree the pin resolves). Single-threaded,
    deterministic-algorithms execution is applied for the duration of the run.
    """
    kwargs = build_fixture_kwargs(name)
    kwargs.update(overrides)
    kwargs["device"] = COMPUTE_PIN_DEVICE
    if resolve_device(COMPUTE_PIN_DEVICE) != COMPUTE_PIN_DEVICE:
        msg = "golden compute pin: resolve_device('cpu') regressed"
        raise RuntimeError(msg)
    with cpu_determinism():
        report = run_analysis(**kwargs)
    return report_to_golden_dict(report)


def _serialize_golden(golden: dict[str, Any]) -> str:
    return json.dumps(golden, sort_keys=True, indent=2) + "\n"


def _assert_worktree_provenance() -> tuple[Path, str]:
    """Prove the code under generation is the tree this script runs from.

    The generator is executed inside the golden worktree with PYTHONPATH set
    to that worktree's src/. If model_headroom resolves anywhere else (e.g.
    the editable-install main tree), the goldens would carry foreign provenance
    — abort rather than stamp a lie into the MANIFEST.

    Returns (repo_root, resolved model_headroom __file__).
    """
    import model_headroom

    repo_root = Path(__file__).resolve().parents[3]
    resolved = Path(model_headroom.__file__).resolve()
    expected_src = repo_root / "src"
    if expected_src not in resolved.parents:
        msg = (
            f"model_headroom resolved to {resolved}, which is not under the "
            f"generator's own tree ({expected_src}); refusing to generate "
            "goldens with foreign provenance"
        )
        raise SystemExit(msg)
    return repo_root, str(resolved)


def _git_head(repo_root: Path) -> str:
    git_bin = shutil.which("git")
    if git_bin is None:
        msg = f"git not found on PATH; cannot stamp golden provenance for {repo_root}"
        raise SystemExit(msg)
    result = subprocess.run(
        [git_bin, "-C", str(repo_root), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        msg = f"git rev-parse failed in {repo_root}: {result.stderr.strip()}"
        raise SystemExit(msg)
    return result.stdout.strip()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate WS-C golden fixtures")
    parser.add_argument(
        "--out",
        default=str(Path(__file__).resolve().parent),
        help="Output directory for golden files and MANIFEST.json",
    )
    parser.add_argument(
        "--reason",
        default="regeneration",
        help="Reason string recorded in MANIFEST.json regeneration_events",
    )
    args = parser.parse_args(argv)

    repo_root, resolved_model_headroom = _assert_worktree_provenance()
    head_sha = _git_head(repo_root)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = out_dir / "MANIFEST.json"
    previous: dict[str, Any] = {}
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text())

    fingerprint = environment_fingerprint()
    seal = seal_id(fingerprint)
    primary_seal: str = str(previous.get("primary_seal", seal))
    # A seal for the primary environment lives in the golden root; any other
    # environment class gets its own directory, so multi-host byte-identity is
    # a set of independently tamper-sealed locks, never an averaged compromise.
    seal_dir = out_dir if seal == primary_seal else out_dir / "seals" / seal
    seal_dir.mkdir(parents=True, exist_ok=True)

    def previous_hashes(name: str) -> str:
        for entry in previous.get("seals", []):
            if entry.get("id") == seal:
                for fixture in entry.get("fixtures", []):
                    if fixture.get("name") == name:
                        return str(fixture.get("sha256"))
        for fixture in previous.get("fixtures", []):
            if fixture.get("name") == name and seal_dir == out_dir:
                return str(fixture.get("sha256"))
        return "none"

    fixtures: list[dict[str, Any]] = []
    events: list[dict[str, Any]] = []
    now = datetime.now(UTC).isoformat()
    for name, filename in FIXTURE_FILENAMES.items():
        first = _serialize_golden(run_fixture_canonical(name))
        second = _serialize_golden(run_fixture_canonical(name))
        if first != second:
            msg = (
                f"fixture {name} is non-deterministic: two runs differ; "
                "aborting generation (design §4.2.4 determinism proof)"
            )
            raise SystemExit(msg)
        (seal_dir / filename).write_text(first)
        digest = hashlib.sha256(first.encode()).hexdigest()
        fixtures.append(
            {
                "name": name,
                "file": (
                    filename if seal_dir == out_dir else f"seals/{seal}/{filename}"
                ),
                "sha256": digest,
                "description": FIXTURE_DESCRIPTIONS[name],
            }
        )
        events.append(
            {
                "fixture": name,
                "seal": seal,
                "old_sha256": previous_hashes(name),
                "new_sha256": digest,
            }
        )

    seals = [entry for entry in previous.get("seals", []) if entry.get("id") != seal]
    seals.append(
        {
            "id": seal,
            "environment": fingerprint,
            "sealed_at": now,
            "head": head_sha,
            "reason": args.reason,
            "fixtures": fixtures,
        }
    )
    seals.sort(key=lambda entry: str(entry["id"]))

    manifest: dict[str, Any] = {
        "golden_base_commit": previous.get("golden_base_commit", head_sha),
        "golden_base_commit_short": str(previous.get("golden_base_commit", head_sha))[
            :7
        ],
        "generated_at": now,
        "generator_version": GENERATOR_VERSION,
        "generator": {
            "executable": sys.executable,
            "script": str(Path(__file__).resolve()),
            "args": sys.argv[1:],
            "cwd": str(Path.cwd()),
            "command": " ".join(
                [sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]]
            ),
            "worktree_repo_root": str(repo_root),
            "resolved_model_headroom": resolved_model_headroom,
        },
        "environment": previous.get(
            "environment",
            {
                "python": platform.python_version(),
                "torch": torch.__version__,
                "platform": platform.platform(),
                "verify_env": "/opt/dlami/nvme/sia-hu-verify",
            },
        ),
        "canonicalization": {
            "float_places": FLOAT_PLACES,
            "dropped_keys": ["timestamp", "duration_seconds"],
            "serialization": "json.dumps(sort_keys=True, indent=2)",
        },
        "compute_pin": {
            "device": COMPUTE_PIN_DEVICE,
            "threads": COMPUTE_PIN_THREADS,
            "deterministic_algorithms": True,
        },
        "primary_seal": primary_seal,
        "seals": seals,
        # The family registry is pointer bookkeeping over committed seal
        # content; regeneration never silently drops or rewrites it (a
        # consolidation is its own recorded event, see the convergence note
        # in the module docstring).
        "families": previous.get("families", []),
        "regeneration_events": previous.get("regeneration_events", []) + events,
        "fixtures": fixtures if seal == primary_seal else previous.get("fixtures", []),
    }
    manifest_path.write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n")
    print(
        f"sealed {len(fixtures)} golden fixtures at {head_sha[:7]} "
        f"-> {seal_dir} (seal {seal})"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
