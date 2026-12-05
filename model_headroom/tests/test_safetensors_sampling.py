"""Tests for the safetensors weight sampler used by the R-03 effective-rank path.

GAP-1 (2026-11-12 Ornith handoff): the shipped CLI could only sample GGUF
weights, so R-03 was always skipped for a HuggingFace/safetensors checkpoint.
These tests pin the sampler contract the GGUF sampler already had — seeded row
selection, full column dimension, capped row count, and the full parent shape.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import torch

if TYPE_CHECKING:
    from pathlib import Path


def _write_checkpoint(
    directory: Path, tensors: dict[str, torch.Tensor], with_index: bool = False
) -> Path:
    """Write a safetensors checkpoint, optionally with a shard index."""
    from safetensors.torch import save_file

    directory.mkdir(parents=True, exist_ok=True)
    if with_index:
        shard = "model-00001-of-00002.safetensors"
        save_file(tensors, str(directory / shard))
        (directory / "model.safetensors.index.json").write_text(
            json.dumps(
                {
                    "metadata": {"total_size": 1},
                    "weight_map": dict.fromkeys(tensors, shard),
                }
            )
        )
    else:
        save_file(tensors, str(directory / "model.safetensors"))
    return directory


class TestSafetensorsWeightMap:
    def test_reads_index_file(self, tmp_path: Path) -> None:
        from model_headroom.models.safetensors_sampling import safetensors_weight_map

        _write_checkpoint(
            tmp_path / "ckpt",
            {"model.layers.0.mlp.gate_proj.weight": torch.ones(4, 2)},
            with_index=True,
        )
        weight_map = safetensors_weight_map(tmp_path / "ckpt")
        assert weight_map == {
            "model.layers.0.mlp.gate_proj.weight": "model-00001-of-00002.safetensors"
        }

    def test_falls_back_to_loose_shards(self, tmp_path: Path) -> None:
        from model_headroom.models.safetensors_sampling import safetensors_weight_map

        _write_checkpoint(
            tmp_path / "ckpt", {"model.layers.0.mlp.gate_proj.weight": torch.ones(4, 2)}
        )
        weight_map = safetensors_weight_map(tmp_path / "ckpt")
        assert weight_map == {
            "model.layers.0.mlp.gate_proj.weight": "model.safetensors"
        }

    def test_missing_directory_is_empty(self, tmp_path: Path) -> None:
        from model_headroom.models.safetensors_sampling import safetensors_weight_map

        assert safetensors_weight_map(tmp_path / "nope") == {}

    def test_directory_without_safetensors_is_empty(self, tmp_path: Path) -> None:
        from model_headroom.models.safetensors_sampling import safetensors_weight_map

        (tmp_path / "empty").mkdir()
        assert safetensors_weight_map(tmp_path / "empty") == {}


class TestFindCheckpointDir:
    def test_prefers_the_shallowest_match(self, tmp_path: Path) -> None:
        from model_headroom.models.safetensors_sampling import find_checkpoint_dir

        _write_checkpoint(
            tmp_path / "outer" / "inner",
            {"model.layers.0.mlp.gate_proj.weight": torch.ones(2, 2)},
        )
        found = find_checkpoint_dir(tmp_path / "outer")
        assert found == tmp_path / "outer" / "inner"

    def test_none_when_no_checkpoint(self, tmp_path: Path) -> None:
        from model_headroom.models.safetensors_sampling import find_checkpoint_dir

        (tmp_path / "empty").mkdir()
        assert find_checkpoint_dir(tmp_path / "empty") is None


class TestSampleSafetensorsWeight:
    def _checkpoint(self, tmp_path: Path) -> Path:
        generator = torch.Generator().manual_seed(7)
        weight = torch.randn(64, 12, generator=generator)
        return _write_checkpoint(
            tmp_path / "ckpt", {"model.layers.0.mlp.gate_proj.weight": weight}
        )

    def test_returns_parent_shape_and_capped_rows(self, tmp_path: Path) -> None:
        from model_headroom.models.safetensors_sampling import (
            sample_safetensors_weight_for_effective_rank,
        )

        checkpoint = self._checkpoint(tmp_path)
        results = sample_safetensors_weight_for_effective_rank(
            checkpoint, ["model.layers.0.mlp.gate_proj.weight"], max_rows=8
        )
        assert len(results) == 1
        name, sample, parent_shape = results[0]
        assert name == "model.layers.0.mlp.gate_proj.weight"
        assert parent_shape == (64, 12)
        assert tuple(sample.shape) == (8, 12)
        assert sample.dtype == torch.float32

    def test_preserves_the_full_column_dimension(self, tmp_path: Path) -> None:
        from model_headroom.models.safetensors_sampling import (
            sample_safetensors_weight_for_effective_rank,
        )

        checkpoint = self._checkpoint(tmp_path)
        _, sample, parent_shape = sample_safetensors_weight_for_effective_rank(
            checkpoint, ["model.layers.0.mlp.gate_proj.weight"], max_rows=4
        )[0]
        assert sample.shape[1] == parent_shape[1]

    def test_rows_below_the_cap_are_not_truncated(self, tmp_path: Path) -> None:
        from model_headroom.models.safetensors_sampling import (
            sample_safetensors_weight_for_effective_rank,
        )

        checkpoint = self._checkpoint(tmp_path)
        _, sample, parent_shape = sample_safetensors_weight_for_effective_rank(
            checkpoint, ["model.layers.0.mlp.gate_proj.weight"], max_rows=256
        )[0]
        assert tuple(sample.shape) == parent_shape

    def test_same_seed_selects_the_same_rows(self, tmp_path: Path) -> None:
        from model_headroom.models.safetensors_sampling import (
            sample_safetensors_weight_for_effective_rank,
        )

        checkpoint = self._checkpoint(tmp_path)
        first = sample_safetensors_weight_for_effective_rank(
            checkpoint, ["model.layers.0.mlp.gate_proj.weight"], max_rows=8, seed=42
        )[0][1]
        second = sample_safetensors_weight_for_effective_rank(
            checkpoint, ["model.layers.0.mlp.gate_proj.weight"], max_rows=8, seed=42
        )[0][1]
        assert torch.equal(first, second)

    def test_different_seed_selects_different_rows(self, tmp_path: Path) -> None:
        from model_headroom.models.safetensors_sampling import (
            sample_safetensors_weight_for_effective_rank,
        )

        checkpoint = self._checkpoint(tmp_path)
        first = sample_safetensors_weight_for_effective_rank(
            checkpoint, ["model.layers.0.mlp.gate_proj.weight"], max_rows=8, seed=42
        )[0][1]
        second = sample_safetensors_weight_for_effective_rank(
            checkpoint, ["model.layers.0.mlp.gate_proj.weight"], max_rows=8, seed=43
        )[0][1]
        assert not torch.equal(first, second)

    def test_sampled_rows_match_the_source_tensor(self, tmp_path: Path) -> None:
        from model_headroom.models.safetensors_sampling import (
            sample_safetensors_weight_for_effective_rank,
        )

        generator = torch.Generator().manual_seed(7)
        weight = torch.randn(64, 12, generator=generator)
        checkpoint = _write_checkpoint(
            tmp_path / "ckpt", {"model.layers.0.mlp.gate_proj.weight": weight}
        )
        sample = sample_safetensors_weight_for_effective_rank(
            checkpoint, ["model.layers.0.mlp.gate_proj.weight"], max_rows=8, seed=42
        )[0][1]
        for row in sample:
            assert any(torch.equal(row, source) for source in weight)

    def test_unknown_tensor_is_skipped(self, tmp_path: Path) -> None:
        from model_headroom.models.safetensors_sampling import (
            sample_safetensors_weight_for_effective_rank,
        )

        checkpoint = self._checkpoint(tmp_path)
        assert (
            sample_safetensors_weight_for_effective_rank(
                checkpoint, ["model.layers.9.mlp.gate_proj.weight"]
            )
            == []
        )

    def test_non_2d_tensor_is_skipped(self, tmp_path: Path) -> None:
        from model_headroom.models.safetensors_sampling import (
            sample_safetensors_weight_for_effective_rank,
        )

        checkpoint = _write_checkpoint(
            tmp_path / "ckpt", {"model.layers.0.norm.weight": torch.ones(12)}
        )
        assert (
            sample_safetensors_weight_for_effective_rank(
                checkpoint, ["model.layers.0.norm.weight"]
            )
            == []
        )

    def test_missing_checkpoint_returns_empty(self, tmp_path: Path) -> None:
        from model_headroom.models.safetensors_sampling import (
            sample_safetensors_weight_for_effective_rank,
        )

        assert (
            sample_safetensors_weight_for_effective_rank(
                tmp_path / "nope", ["model.layers.0.mlp.gate_proj.weight"]
            )
            == []
        )


class TestSafetensorsSamplerWithoutDependency:
    def test_import_error_is_reported_not_raised(
        self, tmp_path: Path, monkeypatch: Any
    ) -> None:
        import sys

        from model_headroom.models import safetensors_sampling

        monkeypatch.setitem(sys.modules, "safetensors", None)
        assert (
            safetensors_sampling.sample_safetensors_weight_for_effective_rank(
                tmp_path, ["model.layers.0.mlp.gate_proj.weight"]
            )
            == []
        )


class TestBoundedSamplingRecords:
    """FIX-E1: the bounded sampler declares sampling provenance and peak cost."""

    _NAME = "model.layers.0.mlp.gate_proj.weight"

    def _checkpoint(self, tmp_path: Path) -> Path:
        generator = torch.Generator().manual_seed(7)
        weight = torch.randn(64, 12, generator=generator)
        return _write_checkpoint(tmp_path / "ckpt", {self._NAME: weight})

    def test_record_fields_are_populated(self, tmp_path: Path) -> None:
        from model_headroom.models.safetensors_sampling import (
            sample_safetensors_weights_with_records,
        )

        checkpoint = self._checkpoint(tmp_path)
        name, sample, parent, record = sample_safetensors_weights_with_records(
            checkpoint, [self._NAME], max_rows=8, seed=42
        )[0]
        assert name == self._NAME
        assert parent == (64, 12)
        assert tuple(sample.shape) == (8, 12)
        assert record.population_rows == 64
        assert record.population_cols == 12
        assert record.sample_size == 8
        assert record.peak_bytes_source == "declared"
        assert record.selection_method
        assert "seed" in record.selection_method
        assert record.limitations
        assert len(record.limitations) >= 1

    def test_bounded_peak_bytes_is_the_sliced_read_formula(
        self, tmp_path: Path
    ) -> None:
        from model_headroom.models.safetensors_sampling import (
            sample_safetensors_weights_with_records,
        )

        checkpoint = self._checkpoint(tmp_path)
        _, _, _, record = sample_safetensors_weights_with_records(
            checkpoint, [self._NAME], max_rows=8, seed=42
        )[0]
        # bounded peak = 2 * sample_size * cols * itemsize (f32 -> 4 bytes)
        assert record.peak_bytes == 2 * 8 * 12 * 4

    def test_records_sibling_matches_the_tuple_api(self, tmp_path: Path) -> None:
        from model_headroom.models.safetensors_sampling import (
            sample_safetensors_weight_for_effective_rank,
            sample_safetensors_weights_with_records,
        )

        checkpoint = self._checkpoint(tmp_path)
        names = [self._NAME]
        tuple_results = sample_safetensors_weight_for_effective_rank(
            checkpoint, names, max_rows=8, seed=42
        )
        record_results = sample_safetensors_weights_with_records(
            checkpoint, names, max_rows=8, seed=42
        )
        assert len(tuple_results) == len(record_results) == 1
        t_name, t_sample, t_parent = tuple_results[0]
        r_name, r_sample, r_parent, _record = record_results[0]
        assert t_name == r_name
        assert t_parent == r_parent
        assert torch.equal(t_sample, r_sample)


class TestBoundedFallbackEquivalence:
    """FIX-E1: bounded sliced reads and the full-read fallback agree for a seed."""

    _NAME = "model.layers.0.mlp.gate_proj.weight"

    def _checkpoint(self, tmp_path: Path) -> Path:
        generator = torch.Generator().manual_seed(7)
        weight = torch.randn(64, 12, generator=generator)
        return _write_checkpoint(tmp_path / "ckpt", {self._NAME: weight})

    def test_bounded_and_fallback_samples_are_identical(
        self, tmp_path: Path, monkeypatch: Any
    ) -> None:
        from model_headroom.models import safetensors_sampling

        checkpoint = self._checkpoint(tmp_path)
        names = [self._NAME]

        _, bounded, _ = (
            safetensors_sampling.sample_safetensors_weight_for_effective_rank(
                checkpoint, names, max_rows=8, seed=42
            )[0]
        )

        # Force the documented full-read fallback by hiding the dtype itemsize.
        monkeypatch.setattr(safetensors_sampling, "_dtype_itemsize", lambda _name: None)
        _, fallback, _ = (
            safetensors_sampling.sample_safetensors_weight_for_effective_rank(
                checkpoint, names, max_rows=8, seed=42
            )[0]
        )

        assert torch.equal(bounded, fallback)

    def test_fallback_declares_the_full_read_peak(
        self, tmp_path: Path, monkeypatch: Any
    ) -> None:
        from model_headroom.models import safetensors_sampling

        checkpoint = self._checkpoint(tmp_path)
        names = [self._NAME]
        monkeypatch.setattr(safetensors_sampling, "_dtype_itemsize", lambda _name: None)
        _, _, _, record = safetensors_sampling.sample_safetensors_weights_with_records(
            checkpoint, names, max_rows=8, seed=42
        )[0]
        # fallback peak = (rows + n_take) * cols * itemsize; itemsize via
        # tensor.element_size() == 4 for f32, independent of the hidden map.
        assert record.peak_bytes == (64 + 8) * 12 * 4
        assert record.peak_bytes_source == "declared"


class TestSlicedPeakConversionAccounting:
    """G14 round-2 E-1: the sliced peak declares the float32 conversion copy.

    Pre-fix the sliced formula ``2 * n * cols * itemsize`` under-declared for
    every dtype narrower than float32 (measured BF16 live transient was 2x the
    declaration; /tmp/opencode/g14close-scratchpad.md). The fixed formula adds
    ``n * cols * 4`` whenever ``Tensor.to`` must copy — i.e. checkpoint dtype is
    not F32 or the target device is not cpu — and keeps the F32/cpu case exact.
    """

    _NAME = "model.layers.0.mlp.gate_proj.weight"

    def _checkpoint(self, tmp_path: Path, dtype: torch.dtype) -> Path:
        generator = torch.Generator().manual_seed(7)
        weight = torch.randn(64, 12, generator=generator).to(dtype)
        return _write_checkpoint(tmp_path / "ckpt", {self._NAME: weight})

    def _live_transient(self, directory: Path, max_rows: int, device: str) -> int:
        """Bytes live at the .to() instant, replaying the sliced path verbatim.

        Mirrors safetensors_sampling.py :358-364 on the real shard and the same
        seed: every chunk, the concat copy, and the conversion output stay live
        together (the ``chunks`` local is bound through ``.to()`` in the source);
        storages are deduplicated because ``Tensor.to`` returns self when the
        dtype and device already match.
        """
        from safetensors import safe_open

        from model_headroom.models import safetensors_sampling as ss

        with safe_open(str(directory / "model.safetensors"), framework="pt") as handle:
            tensor_slice = handle.get_slice(self._NAME)
            rows, _cols = tensor_slice.get_shape()
            chosen = ss._draw_rows(rows, max_rows, 42)
            runs = ss._contiguous_runs(chosen)
            chunks = [tensor_slice[start:end] for start, end in runs]
            live: dict[int, int] = {}
            for chunk in chunks:
                live[chunk.data_ptr()] = int(chunk.numel()) * int(chunk.element_size())
            cat = chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim=0)
            live.setdefault(cat.data_ptr(), int(cat.numel()) * int(cat.element_size()))
            out = cat.to(device=device, dtype=torch.float32)
            live[out.data_ptr()] = int(out.numel()) * int(out.element_size())
            return sum(live.values())

    def test_bf16_peak_formula_covers_the_live_transient(self, tmp_path: Path) -> None:
        from model_headroom.models.safetensors_sampling import (
            sample_safetensors_weights_with_records,
        )

        checkpoint = self._checkpoint(tmp_path, torch.bfloat16)
        _, _, _, record = sample_safetensors_weights_with_records(
            checkpoint, [self._NAME], max_rows=8, seed=42
        )[0]
        # chunk working set (2 * 8 * 12 * 2 B) plus the float32 copy (8 * 12 * 4 B)
        assert record.peak_bytes == 2 * 8 * 12 * 2 + 8 * 12 * 4
        assert record.peak_bytes >= self._live_transient(checkpoint, 8, "cpu")

    def test_f16_peak_formula_includes_the_conversion_copy(
        self, tmp_path: Path
    ) -> None:
        from model_headroom.models.safetensors_sampling import (
            sample_safetensors_weights_with_records,
        )

        checkpoint = self._checkpoint(tmp_path, torch.float16)
        _, _, _, record = sample_safetensors_weights_with_records(
            checkpoint, [self._NAME], max_rows=8, seed=42
        )[0]
        assert record.peak_bytes == 2 * 8 * 12 * 2 + 8 * 12 * 4

    def test_f32_cpu_peak_stays_exact_without_a_conversion_copy(
        self, tmp_path: Path
    ) -> None:
        from model_headroom.models.safetensors_sampling import (
            sample_safetensors_weights_with_records,
        )

        checkpoint = self._checkpoint(tmp_path, torch.float32)
        _, _, _, record = sample_safetensors_weights_with_records(
            checkpoint, [self._NAME], max_rows=8, seed=42
        )[0]
        # F32 onto cpu: Tensor.to returns self, so the declared peak is exactly
        # the chunk working set — the pre-fix value, unchanged.
        assert record.peak_bytes == 2 * 8 * 12 * 4
        assert record.peak_bytes == self._live_transient(checkpoint, 8, "cpu")

    def test_f32_off_cpu_peak_includes_the_device_copy(self, tmp_path: Path) -> None:
        from model_headroom.models.safetensors_sampling import (
            sample_safetensors_weights_with_records,
        )

        checkpoint = self._checkpoint(tmp_path, torch.float32)
        _, _, _, record = sample_safetensors_weights_with_records(
            checkpoint, [self._NAME], max_rows=8, seed=42, device="meta"
        )[0]
        # A device move copies even at matching dtype: working set + float32-size copy.
        assert record.peak_bytes == 2 * 8 * 12 * 4 + 8 * 12 * 4
