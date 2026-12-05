import json
import shutil
from pathlib import Path

import pandas as pd
import pytest

from aife.cli import main
from tests.conftest import ROOT


def run(config: Path, *args: str) -> None:
    main(["--config", str(config), *map(str, args)])


@pytest.fixture
def config(tmp_path: Path) -> Path:
    text = (ROOT / "configs" / "sample.toml").read_text()
    text = text.replace('cache = "data/sample/llm-responses.jsonl"', f'cache = "{tmp_path / "responses.jsonl"}"')
    text = text.replace("epochs = 100", "epochs = 3").replace("firms = 600", "firms = 300")
    text = text.replace("forecast_firms = 150", "forecast_firms = 50").replace("resamples = 500", "resamples = 50")
    shutil.copy(ROOT / "data" / "sample" / "llm-responses.jsonl", tmp_path / "responses.jsonl")
    (tmp_path / "sample.toml").write_text(text)
    return tmp_path / "sample.toml"


def test_sample_pipeline_end_to_end(config: Path, tmp_path: Path) -> None:
    s, wdc = tmp_path / "out", ROOT / "data" / "sample"
    run(
        config,
        "corpus",
        "--input",
        f"2023={wdc / 'wdc-2023-12-jobposting.nq.gz'}",
        "--input",
        f"2024={wdc / 'wdc-2024-12-jobposting.nq.gz'}",
        "--out",
        s / "postings.csv",
    )
    run(config, "canonicalize", "--postings", s / "postings.csv", "--out", s / "crosswalk.csv")
    run(
        config,
        "extract",
        "--postings",
        s / "postings.csv",
        "--crosswalk",
        s / "crosswalk.csv",
        "--linked",
        s / "linked.csv",
        "--out",
        s / "longest.csv",
    )
    run(config, "teacher", "--postings", s / "longest.csv", "--out", s / "teacher.csv")
    for kind, extra in (("calibration", []), ("evaluation", ["--exclude", s / "gold-calibration.csv"])):
        run(
            config, "gold-draw", "--set", kind, "--postings", s / "longest.csv", "--out", s / f"gold-{kind}.csv", *extra
        )
        run(
            config,
            "simulate-coders",
            "--gold",
            s / f"gold-{kind}.csv",
            "--teacher",
            s / "teacher.csv",
            "--out",
            s / f"coded-{kind}.csv",
        )
        run(config, "gold-agree", "--coded", s / f"coded-{kind}.csv", "--out", s / f"consensus-{kind}.csv")
    run(
        config,
        "calibrate",
        "--teacher",
        s / "teacher.csv",
        "--consensus",
        s / "consensus-calibration.csv",
        "--out",
        s / "isotonic.json",
    )
    run(
        config,
        "student-train",
        "--postings",
        s / "longest.csv",
        "--teacher",
        s / "teacher.csv",
        "--calibration",
        s / "isotonic.json",
        "--out",
        s / "student",
    )
    run(
        config,
        "student-score",
        "--postings",
        s / "linked.csv",
        "--model",
        s / "student",
        "--out",
        s / "scores.csv",
        "--embeddings",
        s / "embeddings.npy",
    )
    run(
        config,
        "evaluate",
        "--gold",
        s / "consensus-evaluation.csv",
        "--postings",
        s / "longest.csv",
        "--teacher",
        s / "teacher.csv",
        "--student",
        s / "scores.csv",
        "--full",
        s / "scores.csv",
        "--out",
        s / "evaluation.csv",
    )
    run(config, "panel", "--postings", s / "linked.csv", "--scores", s / "scores.csv", "--out", s / "panel.csv")

    crosswalk = pd.read_csv(s / "crosswalk.csv")
    assert len(crosswalk) == 65
    assert (crosswalk.firm == "UNKNOWN").sum() == 26
    assert len(pd.read_csv(s / "longest.csv")) == len(pd.read_csv(s / "teacher.csv")) == 38
    assert len(pd.read_csv(s / "scores.csv")) == len(pd.read_csv(s / "linked.csv")) == 103
    assert set(pd.read_csv(s / "evaluation.csv").method) >= {"KW-Dict", "Teacher", "Full pipeline"}
    assert pd.read_csv(s / "panel.csv").groupby(["firm", "year"]).size().max() == 1


def test_validation_and_theory_commands(config: Path, tmp_path: Path) -> None:
    out = tmp_path / "validation"
    run(config, "validate-estimators", "--out", out)
    validation = pd.read_csv(out / "estimator-validation.csv").set_index("estimator")
    assert validation.loc["TWFE, eq. (5)", "coef"] == pytest.approx(-0.12, abs=0.02)
    assert len(json.loads((out / "causal.json").read_text())["bound"]) == 3
    run(config, "validate-forecast", "--causal", out / "causal.json", "--out", out / "forecast")
    assert len(pd.read_csv(out / "forecast" / "table14-16-accuracy-coverage.csv")) == 15
    warnings = pd.read_csv(out / "forecast" / "early-warnings.csv")
    assert (warnings.displacement_lo <= warnings.displacement_hi).all()
    run(config, "theory", "--out", tmp_path / "theory")
    assert len(pd.read_csv(tmp_path / "theory" / "simulation_results.csv")) == 91


def test_estimate_command_on_a_simulated_panel(config: Path, tmp_path: Path) -> None:
    from aife import simulate

    postings, df = simulate.iv_postings(-0.2, firms=200)
    df = df.assign(aife_lag1=df.groupby("firm").aife.shift())
    for share in ("share_routine", "share_creative"):
        df[f"{share}_lag1"] = df.groupby("firm")[share].shift()
    df.dropna().to_csv(tmp_path / "panel.csv", index=False)
    postings.to_csv(tmp_path / "occupations.csv", index=False)
    run(
        config,
        "estimate",
        "--panel",
        tmp_path / "panel.csv",
        "--occupations",
        tmp_path / "occupations.csv",
        "--out",
        tmp_path / "est",
    )
    causal = json.loads((tmp_path / "est" / "causal.json").read_text())
    assert causal["beta_iv"] == pytest.approx(-0.2, abs=0.12)
    assert (tmp_path / "est" / "table9-event-study.csv").exists()
