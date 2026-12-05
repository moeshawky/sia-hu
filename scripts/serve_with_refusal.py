#!/usr/bin/env python3
"""SGLang launch wrapper with the refusal-ablation hook installed pre-capture.

Drop-in replacement for ``python -m sglang.launch_server``: every command-line
argument is forwarded to SGLang's launcher unchanged. The ablation is driven by
``SIA_REFUSAL_ARTIFACT`` (safetensors path, required) and
``SIA_REFUSAL_LAMBDA`` (optional, read at call time in every serving process).

The hook is an AFTER hook on
``sglang.srt.model_executor.model_runner.ModelRunner.init_attention_backends``,
which the scheduler calls after weight load and before CUDA-graph capture.
Registration runs at module import and is re-executed when spawn-based
scheduler children re-import this file as ``__mp_main__`` (guarded below);
SGLang's per-process ``load_plugins()`` then applies the patch in each
process. Invoke this file directly, ``python scripts/serve_with_refusal.py
ARGS``, so the spawn main-module fixup can locate it.
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path
from pkgutil import resolve_name
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from model_headroom.refusal.runtime import RefusalArtifact

logger = logging.getLogger("serve_with_refusal")

HOOK_TARGET = (
    "sglang.srt.model_executor.model_runner.ModelRunner.init_attention_backends"
)
ModelRunner = Any  # sglang ModelRunner: installed sglang ships no py.typed marker
_INSTALLED_MODELS: set[int] = set()


def _folded_artifact(runner: ModelRunner, artifact: RefusalArtifact) -> RefusalArtifact:
    from model_headroom.refusal.runtime import (
        CAPTURE_SPACE_WIDENED,
        project_direction_to_residual,
    )

    capture_space = artifact.metadata.get("capture_space")
    artifact_width = int(artifact.direction.shape[0])
    hidden_size = getattr(runner.model_config, "hidden_size", None)
    if hidden_size is None:
        declared = artifact.metadata.get("source_hidden_size")
        if declared is not None:
            hidden_size = int(declared)
    foldable = (
        capture_space is None
        and hidden_size is not None
        and hidden_size > 0
        and artifact_width % hidden_size == 0
        and artifact_width // hidden_size >= 2
    )
    if capture_space != CAPTURE_SPACE_WIDENED and not foldable:
        return artifact
    if hidden_size is None:
        raise RuntimeError(
            "widened artifact needs runner model_config.hidden_size or "
            "artifact source_hidden_size to fold"
        )
    if artifact_width == hidden_size:
        return artifact
    return project_direction_to_residual(artifact, hidden_size=int(hidden_size))


def _install_on_runner(runner: ModelRunner) -> None:
    from model_headroom.refusal.runtime import (
        ARTIFACT_ENV_VAR,
        install_refusal_ablation,
        load_artifact,
        resolve_lambda,
    )

    path = os.environ.get(ARTIFACT_ENV_VAR)
    if not path:
        raise RuntimeError(f"{ARTIFACT_ENV_VAR} is not set")
    model = runner.model
    if id(model) in _INSTALLED_MODELS:
        return
    handle = install_refusal_ablation(
        model,
        _folded_artifact(runner, load_artifact(path)),
        strength=resolve_lambda(),
        targets=["auto"],
    )
    _INSTALLED_MODELS.add(id(model))
    logger.info(
        "refusal ablation active: %d residual writers, lambda=%s",
        len(handle.targets),
        handle.strength,
    )
    if handle.strength == 0.0:
        logger.warning(
            "lambda=0 installed a no-op handle; set_strength() after CUDA-graph "
            "capture raises by design"
        )


def _after_init_attention_backends(
    result: object, runner: ModelRunner, *_args: object, **_kwargs: object
) -> None:
    """Install the refusal-ablation hook post-load, before graph capture."""
    _install_on_runner(runner)


def _register_hook() -> None:
    src = str(Path(__file__).resolve().parents[1] / "src")
    if src not in sys.path:
        sys.path.insert(0, src)
    from sglang.srt.plugins.hook_registry import (  # type: ignore[import-untyped]
        HookRegistry,
        HookType,
    )

    HookRegistry.register(HOOK_TARGET, _after_init_attention_backends, HookType.AFTER)
    HookRegistry.apply_hooks()
    holder, attr = HOOK_TARGET.rsplit(".", 1)
    patched = getattr(resolve_name(holder), attr)
    if getattr(patched, "__wrapped__", None) is None:
        raise RuntimeError(f"could not patch {HOOK_TARGET}")


_register_hook()


def main() -> None:
    from sglang.launch_server import run_server  # type: ignore[import-untyped]
    from sglang.srt.plugins import load_plugins  # type: ignore[import-untyped]
    from sglang.srt.server_args import (  # type: ignore[import-untyped]
        prepare_server_args,
    )
    from sglang.srt.utils import kill_process_tree  # type: ignore[import-untyped]

    from model_headroom.refusal.runtime import ARTIFACT_ENV_VAR

    if not os.environ.get(ARTIFACT_ENV_VAR):
        raise SystemExit(f"{ARTIFACT_ENV_VAR} must name a refusal artifact")
    load_plugins()
    server_args = prepare_server_args(sys.argv[1:])
    try:
        run_server(server_args)
    finally:
        kill_process_tree(os.getpid(), include_parent=False)


if __name__ == "__main__":
    main()
