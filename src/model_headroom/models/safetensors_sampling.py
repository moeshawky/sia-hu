"""Bounded deterministic sampling of safetensors weight tensors for the R-03 effective-rank analyzer.

Mirrors the GGUF sampler contract in :mod:`model_headroom.models.ternary_sampling`:
the same (model_path, tensor_name, max_rows, seed) yields the same rows, the full
column dimension is preserved, the row count is capped, and one tensor is read at
a time so a multi-shard checkpoint is never materialised in RAM.

Row selection is bounded by construction: row indices are drawn first, then only
those rows are read back through ``get_slice`` contiguous-run reads, so the read
path scales with the sample, not the population. A documented full-read fallback
covers sliced-read unavailability and heavily scattered selections. :class:`WeightSamplingRecord`
declares, per tensor, the population, the selection method, the sample size, and
the declared peak read cost, so a budget claim can be checked against the mechanism.

Weights read from a safetensors checkpoint are the checkpoint's own tensors. They
are weight evidence only — no gradient is manufactured, exactly as on the GGUF
path — so the caller decides the provenance the report carries.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

_INDEX_FILENAME = "model.safetensors.index.json"

_SELECTION_METHOD = (
    "row indices drawn without replacement via numpy.random.default_rng(seed)"
    ".choice over arange(population_rows), sorted ascending; the seed is "
    "caller-supplied (default 42) and is not derived from tensor content"
)

_LIMITATIONS = (
    "row sample, not token-conditioned",
    "the column dimension is never reduced; only rows are sampled",
    "weight evidence only — no gradient is manufactured",
)

# safetensors dtype string -> bytes per element.
_DTYPE_ITEMSIZE = {
    "F64": 8,
    "F32": 4,
    "F16": 2,
    "BF16": 2,
    "I64": 8,
    "I32": 4,
    "I16": 2,
    "I8": 1,
    "U8": 1,
    "BOOL": 1,
}


@dataclass(frozen=True)
class WeightSamplingRecord:
    """Declared sampling metadata for one tensor read by the bounded sampler.

    Attributes:
        population_rows: Row count of the full parent tensor.
        population_cols: Column count of the full parent tensor.
        selection_method: How the sampled rows were chosen (the truth, read off
            the sampler code, including how the seed is used).
        sample_size: Number of rows actually sampled (``min(max_rows, rows)``).
        peak_bytes: Declared upper bound on the transient bytes the read path
            allocates. For the sliced-read path this is ``2 * sample_size *
            population_cols * itemsize`` (every run's chunk materialisation
            plus one concatenation copy — conservative for a single run, where
            the sample IS the chunk and no concat copy exists) plus
            ``sample_size * population_cols * 4`` for the float32 conversion
            copy whenever the checkpoint dtype is not ``F32`` or the target
            device is not ``cpu``: ``Tensor.to`` returns self only when both
            match, so a BF16/F16 read or a device move materialises a float32
            copy while the chunks are still live (the 2026-12-05 G14 round-2
            audit measured the sliced path at 2x its pre-fix declaration for
            BF16). For the full-read fallback it is
            ``(population_rows + sample_size) * population_cols * itemsize``
            (whole-tensor read plus gathered sample, both in checkpoint dtype);
            when a dtype or device conversion runs, the float32 sample copy
            rides on top of that term. It is a declared formula, not a
            measurement, and an upper bound where a term over-counts.
        peak_bytes_source: Provenance of ``peak_bytes`` — ``"declared"`` when it
            comes from the formula above, ``"measured"`` only if a caller
            measured it externally.
        limitations: Honest limits of what a row sample can and cannot show.
    """

    population_rows: int
    population_cols: int
    selection_method: str
    sample_size: int
    peak_bytes: int
    peak_bytes_source: str
    limitations: tuple[str, ...]


def find_checkpoint_dir(model_path: str | Path) -> Path | None:
    """Locate the directory holding a safetensors checkpoint's shards.

    Input:
        model_path: Path to a checkpoint directory, or to a parent of one.
    Output (found): The shallowest directory under model_path that holds a
        safetensors index or shard files.
    Output (not found): None.
    Invariants:
        - Never raises for a missing, empty, or unreadable path.
        - Shallowest match wins, so a checkpoint's own directory beats a nested
          copy of it.
    """
    root = Path(model_path)
    if not root.is_dir():
        return None
    if _holds_safetensors(root):
        return root
    candidates = sorted(
        (p for p in root.rglob("*") if p.is_dir() and _holds_safetensors(p)),
        key=lambda p: (len(p.parts), str(p)),
    )
    return candidates[0] if candidates else None


def _holds_safetensors(directory: Path) -> bool:
    """Report whether a directory holds a safetensors index or any shard."""
    if (directory / _INDEX_FILENAME).exists():
        return True
    return any(directory.glob("*.safetensors"))


def safetensors_weight_map(model_path: str | Path) -> dict[str, str]:
    """Map every tensor name in a safetensors checkpoint to the shard that holds it.

    Reads the checkpoint's ``model.safetensors.index.json`` when present. A
    checkpoint written as loose shards without an index falls back to reading each
    shard's key list.

    Input:
        model_path: Path to a checkpoint directory, or to a parent of one.
    Output: Mapping of tensor name to shard file name. Empty when the checkpoint
        cannot be read or holds no tensors.
    Invariants:
        - Never raises for a missing, empty, or malformed checkpoint.
        - Shard names are file names relative to the checkpoint directory.
    """
    directory = find_checkpoint_dir(model_path)
    if directory is None:
        return {}

    index_path = directory / _INDEX_FILENAME
    if index_path.exists():
        try:
            data = json.loads(index_path.read_text())
        except (OSError, ValueError):
            return {}
        raw = data.get("weight_map") if isinstance(data, dict) else None
        if isinstance(raw, dict):
            return {str(name): str(shard) for name, shard in raw.items()}
        return {}

    weight_map: dict[str, str] = {}
    for shard in sorted(directory.glob("*.safetensors")):
        for name in _shard_tensor_names(shard):
            weight_map[name] = shard.name
    return weight_map


def _shard_tensor_names(shard_path: Path) -> list[str]:
    """List the tensor names held by a safetensors shard.

    Input:
        shard_path: Path to a .safetensors file.
    Output: The shard's tensor names, or an empty list when the shard cannot be
        read or safetensors is not installed.
    """
    try:
        from safetensors import safe_open
    except ImportError:
        return []
    try:
        with safe_open(str(shard_path), framework="pt") as handle:
            names = handle.keys()
            return list(names)
    except Exception:
        return []


def _dtype_itemsize(dtype_name: str) -> int | None:
    """Return bytes per element for a safetensors dtype string, or None if unknown."""
    return _DTYPE_ITEMSIZE.get(dtype_name)


def _contiguous_runs(chosen: np.ndarray) -> list[tuple[int, int]]:
    """Group sorted row indices into half-open ``[start, end)`` contiguous runs.

    Input:
        chosen: Non-empty, ascending-sorted row indices.
    Output: Half-open ``(start, end)`` pairs covering exactly the chosen rows, in
        ascending order. Consecutive indices merge into one run.
    """
    runs: list[tuple[int, int]] = []
    start = int(chosen[0])
    prev = start
    for value in chosen[1:]:
        value = int(value)
        if value == prev + 1:
            prev = value
        else:
            runs.append((start, prev + 1))
            start = value
            prev = value
    runs.append((start, prev + 1))
    return runs


def _draw_rows(rows: int, max_rows: int, seed: int) -> np.ndarray:
    """Draw the ascending-sorted row indices shared by both read paths.

    Input:
        rows: Row count of the parent tensor.
        max_rows: Upper bound on sampled rows.
        seed: Deterministic RNG seed.
    Output: ``min(max_rows, rows)`` ascending-sorted unique row indices, or an
        empty array when the cap is non-positive.
    """
    n_take = min(int(max_rows), rows)
    if n_take <= 0:
        return np.empty(0, dtype=np.int64)
    rng = np.random.default_rng(seed)
    candidates = np.arange(rows, dtype=np.int64)
    chosen = rng.choice(candidates, size=n_take, replace=False)
    return np.sort(chosen)


def _record(
    rows: int,
    cols: int,
    n_take: int,
    itemsize: int,
    peak_bytes: int,
) -> WeightSamplingRecord:
    """Build the declared sampling record for one tensor."""
    return WeightSamplingRecord(
        population_rows=rows,
        population_cols=cols,
        selection_method=_SELECTION_METHOD,
        sample_size=n_take,
        peak_bytes=peak_bytes,
        peak_bytes_source="declared",
        limitations=_LIMITATIONS,
    )


def _sample_via_full_read(
    handle: Any,  # safetensors handle; its type is only importable behind the function-local optional import
    tensor_name: str,
    max_rows: int,
    seed: int,
    device: str,
) -> tuple[torch.Tensor, tuple[int, int], WeightSamplingRecord] | None:
    """Read the whole tensor and gather the sampled rows — the documented slow path.

    Used when sliced reads are unavailable or the selection is too scattered to
    be cheaper than one full read. Reproduces the original full-read mechanism
    exactly, so the sampled rows are identical for the same seed.

    Input:
        handle: An open safetensors handle for the shard holding the tensor.
        tensor_name: Name of the tensor to read.
        max_rows: Upper bound on sampled rows.
        seed: Deterministic RNG seed.
        device: Device the sampled rows are returned on.
    Output: ``(sample, parent_shape, record)`` or None when the tensor is absent,
        unreadable, not 2-D, or empty.
    """
    tensor: torch.Tensor = handle.get_tensor(tensor_name)
    if tensor.ndim != 2:
        return None
    rows = int(tensor.shape[0])
    cols = int(tensor.shape[1])
    if rows <= 0 or cols <= 0:
        return None

    chosen = _draw_rows(rows, max_rows, seed)
    n_take = int(chosen.shape[0])
    if n_take <= 0:
        return None

    index = torch.from_numpy(chosen)
    sample: torch.Tensor = tensor.index_select(0, index).to(
        device=device, dtype=torch.float32
    )
    itemsize = tensor.element_size()
    peak_bytes = (rows + n_take) * cols * itemsize
    return sample, (rows, cols), _record(rows, cols, n_take, itemsize, peak_bytes)


def _sample_one_tensor(
    directory: Path,
    shard: str,
    tensor_name: str,
    max_rows: int,
    seed: int,
    device: str,
) -> tuple[torch.Tensor, tuple[int, int], WeightSamplingRecord] | None:
    """Sample one tensor, preferring bounded sliced reads over a full read.

    Input:
        directory: Checkpoint directory holding the shard.
        shard: Shard file name (relative to ``directory``) holding the tensor.
        tensor_name: Name of the tensor to sample.
        max_rows: Upper bound on sampled rows.
        seed: Deterministic RNG seed.
        device: Device the sampled rows are returned on.
    Output: ``(sample, parent_shape, record)`` or None when the tensor is absent,
        unreadable, not 2-D, or empty.
    Invariants:
        - The sliced-read path reads only the sampled rows via ``get_slice``.
        - The full-read fallback triggers when ``get_slice`` is unavailable or
          raises, when the selection is too scattered (run count > rows/2), or
          when the dtype itemsize is unknown.
        - Both paths draw identical row indices for the same seed, so the sampled
          rows are identical.
    """
    try:
        from safetensors import safe_open
    except ImportError:
        return None

    try:
        with safe_open(str(directory / shard), framework="pt") as handle:
            get_slice = getattr(handle, "get_slice", None)
            if get_slice is None:
                return _sample_via_full_read(
                    handle, tensor_name, max_rows, seed, device
                )

            try:
                tensor_slice = get_slice(tensor_name)
                shape = tensor_slice.get_shape()
                dtype_name = tensor_slice.get_dtype()
            except Exception:
                return _sample_via_full_read(
                    handle, tensor_name, max_rows, seed, device
                )

            if len(shape) != 2:
                return None
            rows = int(shape[0])
            cols = int(shape[1])
            if rows <= 0 or cols <= 0:
                return None

            chosen = _draw_rows(rows, max_rows, seed)
            n_take = int(chosen.shape[0])
            if n_take <= 0:
                return None

            itemsize = _dtype_itemsize(str(dtype_name))
            runs = _contiguous_runs(chosen)
            if itemsize is None or len(runs) * 2 > rows:
                return _sample_via_full_read(
                    handle, tensor_name, max_rows, seed, device
                )

            chunks: list[torch.Tensor] = [
                tensor_slice[start:end] for start, end in runs
            ]
            sample: torch.Tensor = (
                chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim=0)
            )
            sample = sample.to(device=device, dtype=torch.float32)
            # G14 round-2 E-1: .to() returns self only when dtype and device
            # already match, so a non-F32 file or a non-cpu device leaves a
            # float32 copy (n_take * cols * 4 B) live while the chunks are.
            conversion_bytes = (
                n_take * cols * 4 if str(dtype_name) != "F32" or device != "cpu" else 0
            )
            peak_bytes = 2 * n_take * cols * itemsize + conversion_bytes
            return (
                sample,
                (rows, cols),
                _record(rows, cols, n_take, itemsize, peak_bytes),
            )
    except Exception:
        return None


def sample_safetensors_weights_with_records(
    model_path: str | Path,
    tensor_names: list[str],
    max_rows: int = 256,
    seed: int = 42,
    device: str = "cpu",
) -> list[tuple[str, torch.Tensor, tuple[int, int], WeightSamplingRecord]]:
    """Sample deterministic rows and return a declared record per tensor.

    This is the metadata-bearing sibling of
    :func:`sample_safetensors_weight_for_effective_rank`. It returns the same
    ``(layer_name, weight_tensor, parent_shape)`` tuple contents with a
    :class:`WeightSamplingRecord` appended, so a caller that needs the sampling
    provenance can read it without breaking tuple-unpacking consumers of the
    original function.

    Input:
        model_path: Path to a checkpoint directory, or to a parent of one.
        tensor_names: Full tensor names to sample.
        max_rows: Upper bound on sampled rows per tensor (default 256).
        seed: Deterministic RNG seed (same seed -> same rows).
        device: Device the sampled rows are returned on.
    Output:
        List of ``(layer_name, weight_tensor, parent_shape, record)`` tuples, one
        per tensor found. Tensors that are absent, unreadable, or not 2-D are
        skipped.
    Invariants:
        - Output weight is 2-D float32; ``parent_shape`` is the full shape.
        - Same ``(model_path, tensor_name, max_rows, seed)`` -> same rows.
        - The column dimension is never reduced; only rows are sampled.
    """
    directory = find_checkpoint_dir(model_path)
    if directory is None:
        return []

    weight_map = safetensors_weight_map(directory)
    if not weight_map:
        return []

    results: list[tuple[str, torch.Tensor, tuple[int, int], WeightSamplingRecord]] = []
    for tensor_name in tensor_names:
        shard = weight_map.get(tensor_name)
        if shard is None:
            continue
        sampled = _sample_one_tensor(
            directory, shard, tensor_name, max_rows, seed, device
        )
        if sampled is None:
            continue
        tensor, parent_shape, record = sampled
        results.append((tensor_name, tensor, parent_shape, record))

    return results


def sample_safetensors_weight_for_effective_rank(
    model_path: str | Path,
    tensor_names: list[str],
    max_rows: int = 256,
    seed: int = 42,
    device: str = "cpu",
) -> list[tuple[str, torch.Tensor, tuple[int, int]]]:
    """Sample deterministic rows from safetensors weight tensors for R-03 effective rank.

    Reads one tensor at a time (never the whole checkpoint). Each returned weight
    is a 2-D float32 tensor of shape [sampled_rows, cols]; parent_shape is the full
    [rows, cols] tensor shape used for coverage computation.

    Input:
        model_path: Path to a checkpoint directory, or to a parent of one.
        tensor_names: Full tensor names to sample (e.g.
            ["model.layers.0.mlp.gate_proj.weight"]).
        max_rows: Upper bound on sampled rows per tensor (default 256).
        seed: Deterministic RNG seed (same seed -> same rows).
        device: Device the sampled rows are returned on.
    Output:
        List of (layer_name, weight_tensor, parent_shape) tuples, one per tensor
        found. Tensors that are absent, unreadable, or not 2-D are skipped.
    Invariants:
        - Output is 2-D float32.
        - Same (model_path, tensor_name, max_rows, seed) -> same rows.
        - The column dimension is never reduced; only rows are sampled.
    """
    return [
        (name, tensor, parent_shape)
        for name, tensor, parent_shape, _record in sample_safetensors_weights_with_records(
            model_path, tensor_names, max_rows=max_rows, seed=seed, device=device
        )
    ]
