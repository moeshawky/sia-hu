"""WS-D VERIFIED proof: instrumented_forward via native transformers hooks.

Runs the existing acquire machinery (``capture_ffn_channel_stats`` — native
torch forward hooks, streaming per-channel statistics) against the real
Qwen2.5-VL-3B-Instruct checkpoint: one real tokenized forward, hooks on every
FFN container the model exposes. Skips cleanly when the model directory is
absent, per the convention of ``test_integration_real_models.py``.

GPU is optional: the test runs on cuda when available and on cpu otherwise —
CPU acceptance is honest and the device used is recorded in the run output.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

MODEL_DIR = Path("/opt/dlami/nvme/models/Qwen2.5-VL-3B-Instruct")
PROMPT = "The capital of France is"


def test_native_forward_hooks_capture_real_activations() -> None:
    if not MODEL_DIR.exists():
        pytest.skip(f"Model not found: {MODEL_DIR}")

    import torch
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    from model_headroom.acquire.activations import (
        capture_ffn_channel_stats,
        tokenize_prompt,
    )

    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    inputs = tokenize_prompt(tokenizer, PROMPT)
    input_ids = inputs["input_ids"]
    assert input_ids.ndim == 2
    assert input_ids.shape[1] > 0

    config = json.loads((MODEL_DIR / "config.json").read_text())
    hidden_size = int(config["hidden_size"])
    intermediate_size = int(config["intermediate_size"])

    model = AutoModelForImageTextToText.from_pretrained(MODEL_DIR, dtype=torch.bfloat16)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    model.eval()
    try:
        stats = capture_ffn_channel_stats(model, inputs)
    finally:
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    containers = {key.rsplit(":", 1)[0] for key in stats}
    branches = {key.rsplit(":", 1)[1] for key in stats}
    assert len(containers) >= 2
    assert branches == {"gate", "up", "down"}

    for key, stat in stats.items():
        branch = key.rsplit(":", 1)[1]
        expected_channels = (
            intermediate_size if branch in ("gate", "up") else hidden_size
        )
        assert stat.channels == expected_channels
        assert stat.tokens_observed == int(input_ids.shape[1])
        assert len(stat.rms) == expected_channels
        assert all(value == value and abs(value) != float("inf") for value in stat.rms)
    assert any(stat.rms[0] > 0 for stat in stats.values())

    print(
        f"instrumented_forward proof: device={device} "
        f"containers={len(containers)} measurement_points={len(stats)} "
        f"tokens={int(input_ids.shape[1])}"
    )
