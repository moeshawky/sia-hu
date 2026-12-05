"""WS-C W3 CLI tests: --profile / --intervention-record wiring and exits."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

import model_headroom.cli as cli_mod
from model_headroom.analysis.intervention_record import InterventionRecord
from model_headroom.analysis.orchestrator import run_analysis as real_run_analysis
from model_headroom.cli import main

if TYPE_CHECKING:
    from collections.abc import Callable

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

BASE_ARGS = ["--model-name", "cli-profile-test", "--model-path"]


@pytest.fixture
def model_file(tmp_path: Path) -> Path:
    return tmp_path


def _capture_run(
    monkeypatch: pytest.MonkeyPatch, report_factory: Callable[..., Any]
) -> dict[str, Any]:
    captured: dict[str, Any] = {}

    def fake_run_analysis(**kwargs: Any) -> Any:
        captured.update(kwargs)
        return report_factory(**kwargs)

    monkeypatch.setattr(cli_mod, "run_analysis", fake_run_analysis)
    return captured


def test_profile_and_record_forwarded_to_run_analysis(
    monkeypatch: pytest.MonkeyPatch, model_file: Path, tmp_path: Path
) -> None:
    captured = _capture_run(
        monkeypatch,
        lambda **_kw: real_run_analysis(**gen.build_fixture_kwargs("G1")),
    )
    record_path = tmp_path / "record.json"
    InterventionRecord(
        intervention_id="cli-w3",
        intervention_type="lora",
        checkpoint_hash="sha256:test",
        architecture="moe",
        runtime_versions={},
        affected_parameters=[],
    ).save(record_path)
    rc = main(
        [
            *BASE_ARGS,
            str(model_file),
            "--profile",
            "paired",
            "--intervention-record",
            str(record_path),
        ]
    )
    assert rc == 0
    assert captured["profile"] == "paired"
    record = captured["intervention_record"]
    assert isinstance(record, InterventionRecord)
    assert record.intervention_id == "cli-w3"


def test_default_invocation_passes_none_stamps(
    monkeypatch: pytest.MonkeyPatch, model_file: Path
) -> None:
    captured = _capture_run(
        monkeypatch,
        lambda **_kw: real_run_analysis(**gen.build_fixture_kwargs("G6")),
    )
    rc = main([*BASE_ARGS, str(model_file)])
    assert rc == 0
    assert captured["profile"] is None
    assert captured["intervention_record"] is None


def test_invalid_profile_is_argparse_usage_error(model_file: Path) -> None:
    with pytest.raises(SystemExit) as excinfo:
        main([*BASE_ARGS, str(model_file), "--profile", "quantum"])
    assert excinfo.value.code == 2


def test_missing_intervention_record_exits_1(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    missing = tmp_path / "nowhere.json"
    rc = main(
        [
            *BASE_ARGS,
            str(tmp_path),
            "--profile",
            "paired",
            "--intervention-record",
            str(missing),
        ]
    )
    assert rc == 1
    err = capsys.readouterr().err
    assert "intervention record" in err
    assert "--intervention-record" in err
    assert str(missing) in err


def test_malformed_intervention_record_exits_1(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    bad = tmp_path / "record.json"
    bad.write_text('{"not": "a record"}')
    rc = main(
        [
            *BASE_ARGS,
            str(tmp_path),
            "--intervention-record",
            str(bad),
        ]
    )
    assert rc == 1
    assert "intervention record" in capsys.readouterr().err


def test_decision_grade_with_profile_appends_gap_blocks(
    monkeypatch: pytest.MonkeyPatch,
    model_file: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    g3_kwargs = gen.build_fixture_kwargs("G3")
    captured = _capture_run(
        monkeypatch,
        lambda **_kw: real_run_analysis(
            **g3_kwargs, profile="historical", analysis_mode="decision_grade"
        ),
    )
    rc = main(
        [
            *BASE_ARGS,
            str(model_file),
            "--analysis-mode",
            "decision_grade",
            "--profile",
            "historical",
        ]
    )
    assert rc == 2
    assert captured["profile"] == "historical"
    err = capsys.readouterr().err
    assert "DECISION-GRADE NOT MET:" in err
    assert "gap:" in err
    assert "class mismatch" in err, "historical measured_zero mismatch gap must render"


def test_human_profile_section_is_additive(
    monkeypatch: pytest.MonkeyPatch,
    model_file: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    g1_kwargs = gen.build_fixture_kwargs("G1")
    _capture_run(monkeypatch, lambda **_kw: real_run_analysis(**g1_kwargs))
    rc = main([*BASE_ARGS, str(model_file)])
    assert rc == 0
    plain = capsys.readouterr().out
    assert "MEASUREMENT PROFILE" not in plain
    captured = _capture_run(
        monkeypatch,
        lambda **_kw: real_run_analysis(**g1_kwargs, profile="static"),
    )
    rc = main([*BASE_ARGS, str(model_file), "--profile", "static"])
    assert rc == 0
    assert captured["profile"] == "static"
    profiled = capsys.readouterr().out
    assert "MEASUREMENT PROFILE: static" in profiled
    assert "in scope: effective_rank, specialization" in profiled
    for plain_line in plain.splitlines():
        if plain_line.strip().startswith("Time:"):
            continue
        assert plain_line in profiled, "profile section must be additive, not mutating"


def test_json_output_carries_profile_keys_end_to_end(
    monkeypatch: pytest.MonkeyPatch,
    model_file: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    g1_kwargs = gen.build_fixture_kwargs("G1")
    _capture_run(
        monkeypatch,
        lambda **_kw: real_run_analysis(**g1_kwargs, profile="optimization"),
    )
    rc = main(
        [
            *BASE_ARGS,
            str(model_file),
            "--profile",
            "optimization",
            "--output-format",
            "json",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["measurement_profile"] == "optimization"
    assert isinstance(payload["profile_view"], dict)
    assert payload["profile_view"]["in_scope_signals"] == [
        "loss_saturation",
        "growth_factor",
        "grad_weight_ratio",
    ]
