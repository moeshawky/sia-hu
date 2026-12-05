"""Shared fixtures for the root ``tests/`` suite (capture-proxy sync).

Provides a stub ``rclone`` on PATH that records its argv to a file and exits 0
(or a configurable exit code), so sync tests never touch the real network or
rclone binary, plus the capture-root isolation fixture and the pytest-asyncio
collection guard ported from the retired ``capture-proxy/tests/conftest.py``
(6f4b5fa).
"""

from __future__ import annotations

import importlib.util
import os
import stat
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def _isolate_capture_base(tmp_path_factory: pytest.TempPathFactory) -> None:
    """Point every test's capture root at a throwaway directory.

    ``CaptureProxyApp`` writes ``schema.json`` and the blob store under
    ``CAPTURE_BASE_PATH`` at construction time, defaulting to
    ``/root/captures``. On a machine where the proxy is actually running,
    a test that constructs the app without setting that variable writes
    into the operator's LIVE capture corpus. That is how a stray
    ``schema.json`` appeared in a running corpus during this work.

    Tests that care set their own ``CAPTURE_BASE_PATH`` via
    ``patch.dict``/``monkeypatch``, which overrides this. A test asserting
    the *default* must ``delenv`` it explicitly — relying on ambient env
    being unset was fragile regardless.
    """
    isolated = tmp_path_factory.mktemp("capture-base")
    previous = os.environ.get("CAPTURE_BASE_PATH")
    os.environ["CAPTURE_BASE_PATH"] = str(isolated)
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop("CAPTURE_BASE_PATH", None)
        else:
            os.environ["CAPTURE_BASE_PATH"] = previous


def pytest_collection_modifyitems(config: pytest.Config) -> None:
    """Fail loudly when pytest-asyncio is absent.

    tests/test_upstream.py is the only file exercising the async UpstreamClient
    surface. Without pytest-asyncio every async test errors at collection and
    the rest of the suite reports green while upstream.py executes zero lines.
    """
    if importlib.util.find_spec("pytest_asyncio") is None:
        pytest.exit(
            "pytest-asyncio is not installed; tests/test_upstream.py would be "
            "collected as errors and upstream.py coverage would silently drop "
            "to zero.",
            returncode=1,
        )


@pytest.fixture
def stub_rclone(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Create a stub ``rclone`` on PATH that records argv and exits 0.

    Returns the path to the recorded-argv file. Each invocation appends one
    line (the argv as a space-joined string) to that file.
    """
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    record_file = bin_dir / "rclone.argv"
    stub = bin_dir / "rclone"
    stub.write_text(
        '#!/bin/sh\necho "$0 $*" >> "' + str(record_file) + '"\nexit 0\n',
        encoding="utf-8",
    )
    stub.chmod(stat.S_IRUSR | stat.S_IWUSR | stat.S_IXUSR)
    monkeypatch.setenv("PATH", str(bin_dir) + os.pathsep + os.environ.get("PATH", ""))
    return record_file


@pytest.fixture
def failing_rclone(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Stub ``rclone`` that records argv and exits non-zero (1)."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    record_file = bin_dir / "rclone.argv"
    stub = bin_dir / "rclone"
    stub.write_text(
        '#!/bin/sh\necho "$0 $*" >> "' + str(record_file) + '"\nexit 1\n',
        encoding="utf-8",
    )
    stub.chmod(stat.S_IRUSR | stat.S_IWUSR | stat.S_IXUSR)
    monkeypatch.setenv("PATH", str(bin_dir) + os.pathsep + os.environ.get("PATH", ""))
    return record_file


def read_argv(record_file: Path) -> list[list[str]]:
    """Return the list of argv invocations captured by the stub rclone."""
    if not record_file.is_file():
        return []
    return [
        line.split(" ")
        for line in record_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def run_sync(args: list[str], monkeypatch: pytest.MonkeyPatch) -> int:
    """Invoke ``capture_proxy.__main__.main`` with the given args and return
    its exit code, isolating env so tests don't leak into each other."""
    from capture_proxy.__main__ import main

    return main(args=args)
