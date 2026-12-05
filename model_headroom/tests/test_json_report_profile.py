"""WS-C W3 json_report tests: conditional additive keys, legacy key set fixed."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

from model_headroom.analysis.orchestrator import run_analysis
from model_headroom.reporting.json_report import generate_json_report

GOLDEN_DIR = Path(__file__).resolve().parent / "golden"


def _load_generator() -> Any:
    spec = importlib.util.spec_from_file_location(
        "wsc_generate_golden", GOLDEN_DIR / "generate_golden.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


gen = _load_generator()

PROFILE_KEYS = {"measurement_profile", "profile_view"}


def _wire(name: str, **overrides: Any) -> dict[str, Any]:
    kwargs = gen.build_fixture_kwargs(name)
    kwargs.update(overrides)
    payload = json.loads(generate_json_report(run_analysis(**kwargs)))
    for signal in payload["signals"]:
        signal.pop("duration_seconds", None)
    return payload


def test_default_run_key_set_is_pre_profile_exact() -> None:
    payload = _wire("G6")
    assert not PROFILE_KEYS & set(payload)
    assert "measurement_profile" not in payload["metadata"]
    assert "profile_view" not in payload["metadata"]
    assert "measured_zero_disclosures" not in payload["metadata"]


def test_profile_run_adds_both_conditional_keys() -> None:
    plain = _wire("G1")
    profiled = _wire("G1", profile="static")
    assert set(profiled) - set(plain) == PROFILE_KEYS
    assert profiled["measurement_profile"] == "static"
    assert profiled["profile_view"]["profile"] == "static"
    frozen_fields = (
        "overall_headroom_score",
        "coverage_metrics",
        "decision_grade",
        "recommendations",
        "signals",
        "analysis_mode",
    )
    for field in frozen_fields:
        assert profiled[field] == plain[field], f"profile run moved frozen {field}"


def test_disclosure_is_metadata_only_on_default_path() -> None:
    plain = _wire("G3")
    assert "measured_zero_disclosures" in plain["metadata"]
    assert not PROFILE_KEYS & set(plain)
    g4 = _wire("G4")
    assert "measured_zero_disclosures" in g4["metadata"]
    g1 = _wire("G1")
    assert "measured_zero_disclosures" not in g1["metadata"]
