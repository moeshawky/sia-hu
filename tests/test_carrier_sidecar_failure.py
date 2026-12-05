from __future__ import annotations

import logging
import uuid
from typing import TYPE_CHECKING

import capture_proxy.headroom as headroom_mod
import capture_proxy.routing as routing_mod
from capture_proxy.headroom import HeadroomWriter
from capture_proxy.routing import RoutedExpertsWriter

if TYPE_CHECKING:
    from pathlib import Path

    import pytest


def _raise_oserror(*args: object, **kwargs: object) -> None:
    raise OSError(28, "No space left on device")


async def test_headroom_write_async_logs_and_returns_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(headroom_mod, "_headroom_write_warned", False)
    writer = HeadroomWriter(
        tmp_path / "headroom", signals=frozenset({"effective_rank"})
    )
    monkeypatch.setattr(writer, "_write_sync", _raise_oserror)
    with caplog.at_level(logging.WARNING, logger="capture_proxy.headroom"):
        out = await writer.write_async(
            capture_id=str(uuid.uuid4()),
            parent_raw=tmp_path / "raw.jsonl",
            model="m",
            model_path=tmp_path / "model",
            created_at="2026-11-29T00:00:00+00:00",
        )
    assert out is None
    assert any("headroom write failed" in r.message for r in caplog.records)


async def test_routing_write_async_logs_and_returns_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(routing_mod, "_routed_experts_write_warned", False)
    writer = RoutedExpertsWriter(tmp_path / "routing", num_layers=2, topk=2)
    monkeypatch.setattr(writer, "_write_sync", _raise_oserror)
    with caplog.at_level(logging.WARNING, logger="capture_proxy.routing"):
        out = await writer.write_async(
            capture_id=str(uuid.uuid4()),
            session_id="s",
            turn_id="t",
            model="m",
            created_at="2026-11-29T00:00:00+00:00",
            raw_base64="AAAA",
        )
    assert out is None
    assert any("routed experts write failed" in r.message for r in caplog.records)
