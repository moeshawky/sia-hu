from __future__ import annotations

import threading
import time
from typing import TYPE_CHECKING

from capture_proxy.runtime import RuntimeSnapshot

if TYPE_CHECKING:
    import pytest


def _clear_cache() -> None:
    RuntimeSnapshot._cache.clear()
    RuntimeSnapshot._cache_built_at.clear()


def _install_counting_builder(
    monkeypatch: pytest.MonkeyPatch,
    calls: list[tuple[str, str]],
    sleep: float = 0.0,
) -> None:
    def _fake_init(
        self: RuntimeSnapshot, capture_base_path: str, backend: str = "llamacpp"
    ) -> None:
        calls.append((capture_base_path, backend))
        if sleep:
            time.sleep(sleep)
        self.settings = {}
        self.run_id = "run_test"

    monkeypatch.setattr(RuntimeSnapshot, "__init__", _fake_init)


def test_concurrent_cold_callers_build_once(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_cache()
    calls: list[tuple[str, str]] = []
    _install_counting_builder(monkeypatch, calls, sleep=0.15)
    n = 3
    barrier = threading.Barrier(n)
    key = "/tmp/cold-key-concurrent"

    def worker() -> None:
        barrier.wait()
        RuntimeSnapshot.get(key, "llamacpp")

    threads = [threading.Thread(target=worker) for _ in range(n)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(calls) == 1


def test_within_ttl_no_rebuild(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_cache()
    calls: list[tuple[str, str]] = []
    _install_counting_builder(monkeypatch, calls)
    key = "/tmp/ttl-within"
    RuntimeSnapshot.get(key, "llamacpp")
    RuntimeSnapshot.get(key, "llamacpp")
    assert len(calls) == 1


def test_past_ttl_rebuilds(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_cache()
    calls: list[tuple[str, str]] = []
    _install_counting_builder(monkeypatch, calls)
    monkeypatch.setattr(RuntimeSnapshot, "_CACHE_TTL_SECONDS", 0.0)
    key = "/tmp/ttl-past"
    RuntimeSnapshot.get(key, "llamacpp")
    RuntimeSnapshot.get(key, "llamacpp")
    assert len(calls) == 2


def test_force_rebuilds_immediately(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_cache()
    calls: list[tuple[str, str]] = []
    _install_counting_builder(monkeypatch, calls)
    key = "/tmp/ttl-force"
    RuntimeSnapshot.get(key, "llamacpp")
    RuntimeSnapshot.get(key, "llamacpp", force=True)
    assert len(calls) == 2
