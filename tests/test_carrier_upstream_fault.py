from __future__ import annotations

import glob
import json
from typing import TYPE_CHECKING, ClassVar
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from fastapi.testclient import TestClient

from capture_proxy.app import CaptureProxyApp
from capture_proxy.runtime import RuntimeSnapshot
from capture_proxy.upstream import UpstreamClient

if TYPE_CHECKING:
    from pathlib import Path


class _FakeSnapshot:
    run_id = "run_test"
    settings: ClassVar[dict[str, object]] = {"backend": "ollama"}


def _patch_runtime(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        RuntimeSnapshot,
        "get",
        classmethod(
            lambda cls, capture_base_path, backend="llamacpp", *, force=False: (
                _FakeSnapshot()
            )
        ),
    )


def _build_app(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[TestClient, UpstreamClient]:
    monkeypatch.setenv("CAPTURE_BASE_PATH", str(tmp_path / "captures"))
    _patch_runtime(monkeypatch)
    proxy = CaptureProxyApp({})
    client = UpstreamClient(upstream_url="http://127.0.0.1:11434")
    client._client = MagicMock()
    proxy._upstream_client = client
    return TestClient(proxy.app), client


def _arm_request_failure(client: UpstreamClient, exc: Exception) -> None:
    client._client.request = AsyncMock(side_effect=exc)
    client._client.send = AsyncMock(side_effect=exc)
    client._client.build_request = MagicMock(return_value=MagicMock())


def _read_errors_record(tmp_path: Path) -> dict[str, object]:
    files = glob.glob(
        str(tmp_path / "captures" / "errors" / "**" / "*.jsonl"), recursive=True
    )
    assert files, "no errors/ capture record written"
    with open(files[0]) as fh:
        record: dict[str, object] = json.loads(fh.readline())
    return record


@pytest.mark.parametrize(
    "exc", [httpx.ConnectError("boom"), httpx.TimeoutException("slow")]
)
async def test_proxy_sync_propagates_request_error(exc: Exception) -> None:
    client = UpstreamClient()
    _arm_request_failure(client, exc)
    with pytest.raises(httpx.RequestError):
        await client.proxy(
            method="POST", path="/v1/chat/completions", headers={}, stream=False
        )


@pytest.mark.parametrize(
    "exc", [httpx.ConnectError("boom"), httpx.TimeoutException("slow")]
)
async def test_proxy_stream_propagates_request_error(exc: Exception) -> None:
    client = UpstreamClient()
    _arm_request_failure(client, exc)
    with pytest.raises(httpx.RequestError):
        await client.proxy(
            method="POST", path="/v1/chat/completions", headers={}, stream=True
        )


@pytest.mark.parametrize(
    "exc", [httpx.ConnectError("boom"), httpx.TimeoutException("slow")]
)
@pytest.mark.parametrize("stream", [False, True])
def test_chat_returns_502_when_upstream_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, exc: Exception, stream: bool
) -> None:
    c, client = _build_app(tmp_path, monkeypatch)
    _arm_request_failure(client, exc)
    resp = c.post(
        "/v1/chat/completions",
        json={
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": stream,
        },
    )
    assert resp.status_code == 502
    assert resp.json() == {"error": "upstream unavailable"}
    if stream:
        assert "text/event-stream" not in resp.headers.get("content-type", "")
    record = _read_errors_record(tmp_path)
    assert record["upstream_status"] == 502
    assert record["error_body"] == str(exc)
