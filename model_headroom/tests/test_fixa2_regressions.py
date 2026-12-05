"""FIX-A2 regression: five-state gradient taxonomy across R-04, R-08, R-09
and the loader gradient_status policy.

Arms per signal: absent / measured_zero / measured_nonzero / nonfinite /
unsupported. Plus loader known-key propagation and garbage-key tolerance.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import torch

from model_headroom.models.loader import (
    load_weight_pairs_diagnostic,
    load_weight_pairs_from_json,
)
from model_headroom.models.types import GradientWeightPair
from model_headroom.signals.grad_weight_ratio import analyze_grad_weight_ratios
from model_headroom.signals.gradient_coherence import compute_gradient_coherence
from model_headroom.signals.gradient_effective_rank import (
    analyze_gradient_effective_ranks_for_pairs,
    compute_gradient_effective_rank,
)


class TestR04FiveStateTaxonomy:
    def test_absent_gradient_is_no_gradient(self) -> None:
        out = analyze_grad_weight_ratios(
            [GradientWeightPair(gradient=None, weight=torch.ones(4, 4), layer_name="l")]
        )
        assert out[0].signal_status == "no_gradient"
        assert out[0].ratio is None

    def test_measured_zero_is_measured_zero_with_ratio_zero(self) -> None:
        out = analyze_grad_weight_ratios(
            [
                GradientWeightPair(
                    gradient=torch.zeros(4, 4), weight=torch.ones(4, 4), layer_name="l"
                )
            ]
        )
        assert out[0].signal_status == "measured_zero"
        assert out[0].ratio == 0.0
        assert math.isfinite(out[0].ratio or 0.0)

    def test_zero_is_distinct_from_absent(self) -> None:
        zero = analyze_grad_weight_ratios(
            [
                GradientWeightPair(
                    gradient=torch.zeros(4, 4), weight=torch.ones(4, 4), layer_name="l"
                )
            ]
        )[0]
        absent = analyze_grad_weight_ratios(
            [GradientWeightPair(gradient=None, weight=torch.ones(4, 4), layer_name="l")]
        )[0]
        assert zero.signal_status != absent.signal_status
        assert zero.signal_status == "measured_zero"
        assert absent.signal_status == "no_gradient"

    def test_measured_nonzero_is_computed(self) -> None:
        pairs = [
            GradientWeightPair(
                gradient=torch.ones(4, 4) * 0.5,
                weight=torch.ones(4, 4),
                layer_name=f"l{i}",
            )
            for i in range(3)
        ]
        out = analyze_grad_weight_ratios(pairs)
        assert all(r.signal_status == "computed" for r in out)
        assert all(r.ratio is not None and r.ratio >= 0.0 for r in out)

    def test_nonfinite_gradient_is_invalid_evidence(self) -> None:
        out = analyze_grad_weight_ratios(
            [
                GradientWeightPair(
                    gradient=torch.full((4, 4), float("nan")),
                    weight=torch.ones(4, 4),
                    layer_name="l",
                )
            ]
        )
        assert out[0].signal_status == "invalid_evidence"
        assert out[0].ratio is None

    def test_nonfinite_weight_is_invalid_evidence(self) -> None:
        out = analyze_grad_weight_ratios(
            [
                GradientWeightPair(
                    gradient=torch.ones(4, 4),
                    weight=torch.full((4, 4), float("inf")),
                    layer_name="l",
                )
            ]
        )
        assert out[0].signal_status == "invalid_evidence"
        assert out[0].ratio is None

    def test_computed_ratio_invariant_all_finite_nonneg(self) -> None:
        pairs = [
            GradientWeightPair(
                gradient=torch.full((4, 4), float("nan")),
                weight=torch.ones(4, 4),
                layer_name="nan_g",
            ),
            GradientWeightPair(
                gradient=torch.ones(4, 4),
                weight=torch.full((4, 4), float("nan")),
                layer_name="nan_w",
            ),
            GradientWeightPair(
                gradient=torch.zeros(4, 4), weight=torch.ones(4, 4), layer_name="zero"
            ),
        ]
        out = analyze_grad_weight_ratios(pairs)
        for r in out:
            if r.signal_status == "computed":
                assert r.ratio is not None
                assert math.isfinite(r.ratio)
                assert r.ratio >= 0.0

    def test_zero_participates_in_statistics(self) -> None:
        # Two computed ratios (0.5, 1.0) and one measured zero: the zero
        # is a real measurement (ratio 0.0) and must be retained as a
        # scoreable data point, not dropped from the statistics input.
        pairs = [
            GradientWeightPair(
                gradient=torch.ones(4, 4) * 0.5,
                weight=torch.ones(4, 4),
                layer_name="a",
            ),
            GradientWeightPair(
                gradient=torch.ones(4, 4), weight=torch.ones(4, 4), layer_name="b"
            ),
            GradientWeightPair(
                gradient=torch.zeros(4, 4), weight=torch.ones(4, 4), layer_name="c"
            ),
        ]
        out = analyze_grad_weight_ratios(pairs)
        assert out[2].signal_status == "measured_zero"
        assert out[2].ratio == 0.0
        # The measured zero keeps its 0.0 ratio (a real data point); only
        # "computed" entries receive z-scores in the update pass.
        assert out[2].z_score == 0.0
        assert out[0].signal_status == "computed"
        assert out[1].signal_status == "computed"


class TestR08FiveStateTaxonomy:
    def test_insufficient_is_insufficient_data(self) -> None:
        rep = compute_gradient_coherence([torch.randn(4, 4)])
        assert rep.signal_status == "insufficient_data"

    def test_measured_nonzero_is_computed(self) -> None:
        rep = compute_gradient_coherence([torch.randn(4, 4) for _ in range(3)])
        assert rep.signal_status == "computed"
        assert -1.0 <= rep.mean_cosine_similarity <= 1.0

    def test_nonfinite_is_invalid_evidence(self) -> None:
        rep = compute_gradient_coherence(
            [torch.full((4, 4), float("nan")), torch.randn(4, 4)]
        )
        assert rep.signal_status == "invalid_evidence"
        assert not math.isnan(rep.mean_cosine_similarity)

    def test_inf_is_invalid_evidence(self) -> None:
        rep = compute_gradient_coherence(
            [torch.full((4, 4), float("inf")), torch.randn(4, 4)]
        )
        assert rep.signal_status == "invalid_evidence"

    def test_cross_layer_is_error(self) -> None:
        rep = compute_gradient_coherence(
            [torch.randn(4, 4), torch.randn(4, 4)], layer_names=["a", "b"]
        )
        assert rep.signal_status == "error"


class TestR09FiveStateTaxonomy:
    def test_absent_is_explicit_no_gradient_record(self) -> None:
        pairs = [
            GradientWeightPair(gradient=None, weight=torch.ones(4, 4), layer_name="a"),
            GradientWeightPair(
                gradient=torch.randn(4, 4), weight=torch.ones(4, 4), layer_name="b"
            ),
        ]
        out = analyze_gradient_effective_ranks_for_pairs(pairs)
        assert len(out) == 2
        assert out[0][0] == "a"
        assert out[0][1].signal_status == "no_gradient"

    def test_measured_zero_is_measured_zero(self) -> None:
        out = compute_gradient_effective_rank(torch.zeros(4, 4))
        assert out.signal_status == "measured_zero"
        assert out.rank == 1.0

    def test_measured_nonzero_is_computed(self) -> None:
        out = compute_gradient_effective_rank(torch.randn(8, 8))
        assert out.signal_status == "computed"
        assert out.rank >= 1.0

    def test_nonfinite_is_invalid_evidence(self) -> None:
        out = compute_gradient_effective_rank(torch.full((4, 4), float("nan")))
        assert out.signal_status == "invalid_evidence"

    def test_scalar_is_no_gradient(self) -> None:
        out = compute_gradient_effective_rank(torch.tensor(0.5))
        assert out.signal_status == "no_gradient"

    def test_none_tensor_is_no_gradient(self) -> None:
        out = compute_gradient_effective_rank(None)
        assert out.signal_status == "no_gradient"

    def test_zero_distinct_from_absent(self) -> None:
        zero = compute_gradient_effective_rank(torch.zeros(4, 4))
        absent = compute_gradient_effective_rank(None)
        assert zero.signal_status != absent.signal_status


class TestLoaderGradientStatus:
    def _write(self, td: str, name: str, payload: dict[str, object]) -> str:
        p = Path(td) / name
        p.write_text(json.dumps(payload))
        return str(p)

    def test_known_key_captured_is_carried(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as td:
            path = self._write(
                td,
                "g.json",
                {
                    "pairs": [
                        {
                            "gradient": [[1.0, 0.0], [0.0, 1.0]],
                            "weight": [[1.0, 0.0], [0.0, 1.0]],
                            "layer_name": "l",
                            "gradient_status": "captured",
                        }
                    ]
                },
            )
            pairs = load_weight_pairs_from_json(path)
            assert pairs is not None
            assert pairs[0].gradient_status == "captured"

    def test_known_key_not_captured_is_carried(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as td:
            path = self._write(
                td,
                "g.json",
                {
                    "pairs": [
                        {
                            "gradient": None,
                            "weight": [[1.0, 0.0], [0.0, 1.0]],
                            "layer_name": "l",
                            "gradient_status": "not_captured",
                        }
                    ]
                },
            )
            pairs = load_weight_pairs_from_json(path)
            assert pairs is not None
            assert pairs[0].gradient_status == "not_captured"

    def test_garbage_key_loads_as_none_not_crash(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as td:
            path = self._write(
                td,
                "g.json",
                {
                    "pairs": [
                        {
                            "gradient": None,
                            "weight": [[1.0, 0.0], [0.0, 1.0]],
                            "layer_name": "l",
                            "gradient_status": "quantum",
                        }
                    ]
                },
            )
            pairs = load_weight_pairs_from_json(path)
            assert pairs is not None
            assert pairs[0].gradient_status is None

    def test_missing_key_loads_as_none(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as td:
            path = self._write(
                td,
                "g.json",
                {
                    "pairs": [
                        {
                            "gradient": None,
                            "weight": [[1.0, 0.0], [0.0, 1.0]],
                            "layer_name": "l",
                        }
                    ]
                },
            )
            pairs = load_weight_pairs_from_json(path)
            assert pairs is not None
            assert pairs[0].gradient_status is None

    def test_diagnostic_loader_also_carries_known_key(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as td:
            path = self._write(
                td,
                "g.json",
                {
                    "pairs": [
                        {
                            "gradient": [[1.0, 0.0], [0.0, 1.0]],
                            "weight": [[1.0, 0.0], [0.0, 1.0]],
                            "layer_name": "l",
                            "gradient_status": "captured",
                        }
                    ]
                },
            )
            outcome = load_weight_pairs_diagnostic(path)
            assert outcome.error is None
            assert outcome.data is not None
            assert outcome.data[0].gradient_status == "captured"
