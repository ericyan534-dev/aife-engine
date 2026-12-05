"""Command-line entry point: one subcommand per pipeline stage (see docs/PIPELINE.md)."""

from __future__ import annotations

import argparse
import json
import logging
import tomllib
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

log = logging.getLogger("aife")
Command = Callable[[argparse.Namespace, dict[str, Any]], None]
COMMANDS: dict[str, tuple[Command, list[tuple[str, dict[str, Any]]]]] = {}


def command(name: str, *args: tuple[str, dict[str, Any]]) -> Callable[[Command], Command]:
    def register(fn: Command) -> Command:
        COMMANDS[name] = (fn, list(args))
        return fn

    return register


def arg(flag: str, **kwargs: Any) -> tuple[str, dict[str, Any]]:
    return flag, {"type": Path, "required": True, **kwargs}


def read(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, keep_default_na=False, na_values=[""])


def write(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    log.info("wrote %s (%d rows)", path, len(df))


def teacher(config: dict[str, Any]) -> Any:
    from aife.llm import LLMConfig, Teacher

    llm = config.get("llm", {})
    return Teacher(
        LLMConfig(**{k: v for k, v in llm.items() if k != "cache"}), Path(llm.get("cache", "llm-cache.jsonl"))
    )


def text(df: pd.DataFrame) -> pd.Series:
    return (df.title.fillna("") + "\n" + df.description.fillna("")).str.strip()


# --- Section 4.1 ----------------------------------------------------------------------------------


@command(
    "corpus",
    (
        "--input",
        {
            "required": True,
            "action": "append",
            "metavar": "YEAR=PATH",
            "help": "WDC release year and N-Quads file; repeat per file",
        },
    ),
    arg("--out"),
)
def _corpus(a: argparse.Namespace, _: dict[str, Any]) -> None:
    from aife import corpus

    pairs = [(int(y), Path(p)) for y, p in (item.split("=", 1) for item in a.input)]
    write(corpus.build(pairs), a.out)


@command("canonicalize", arg("--postings"), arg("--out"))
def _canonicalize(a: argparse.Namespace, config: dict[str, Any]) -> None:
    from aife import corpus

    names = sorted(n for n in read(a.postings).organization.dropna().unique() if n)
    write(corpus.canonicalize(names, teacher(config)), a.out)


@command("extract", arg("--postings"), arg("--crosswalk"), arg("--linked"), arg("--out"))
def _extract(a: argparse.Namespace, _: dict[str, Any]) -> None:
    from aife import corpus

    linked = corpus.link(read(a.postings), read(a.crosswalk))
    write(linked, a.linked)
    write(corpus.longest(linked), a.out)


# --- Sections 4.2-4.4 -----------------------------------------------------------------------------


@command("teacher", arg("--postings"), arg("--out"))
def _teacher(a: argparse.Namespace, config: dict[str, Any]) -> None:
    from aife.llm import prompt
    from aife.teacher import label, render

    postings, client = read(a.postings), teacher(config)
    texts = [
        render(prompt(p), t, d)
        for p in ("aife_score", "task_category")
        for t, d in zip(postings.title.fillna(""), postings.description, strict=True)
    ]
    log.info("estimated cost of uncached calls: $%.2f", client.estimate_usd(texts))
    labels = label(postings, client)
    log.info("%d of %d postings labelled; spent $%.2f", len(labels), len(postings), client.spent_usd)
    write(labels, a.out)


@command(
    "gold-draw",
    arg("--postings"),
    arg("--out"),
    ("--set", {"choices": ["calibration", "evaluation"], "required": True}),
    ("--exclude", {"type": Path, "action": "append", "default": []}),
)
def _gold_draw(a: argparse.Namespace, config: dict[str, Any]) -> None:
    from aife.calibrate import draw

    spec = config["gold"][a.set]
    exclude = frozenset(p for f in a.exclude for p in read(f).posting_id)
    write(draw(read(a.postings), spec["years"], spec["per_year"], config["gold"]["seed"], exclude), a.out)


@command("simulate-coders", arg("--gold"), arg("--teacher"), arg("--out"))
def _simulate_coders(a: argparse.Namespace, config: dict[str, Any]) -> None:
    from aife.simulate import coders

    write(coders(read(a.gold), read(a.teacher), config["gold"]["seed"]), a.out)


@command("gold-agree", arg("--coded"), arg("--out"))
def _gold_agree(a: argparse.Namespace, _: dict[str, Any]) -> None:
    from aife.calibrate import consensus

    labels, stats = consensus(read(a.coded))
    write(labels, a.out)
    a.out.with_suffix(".json").write_text(json.dumps(stats, indent=2))
    log.info("agreement: %s", stats)


@command("calibrate", arg("--teacher"), arg("--consensus"), arg("--out"))
def _calibrate(a: argparse.Namespace, _: dict[str, Any]) -> None:
    from aife.calibrate import fit

    gold = read(a.consensus).merge(read(a.teacher), on="posting_id")
    fit(gold.teacher_score.to_numpy(float), gold.human_score.to_numpy(float), a.out)
    log.info("isotonic map fitted on %d postings -> %s", len(gold), a.out)


@command(
    "student-train",
    arg("--postings"),
    arg("--teacher"),
    arg("--out"),
    ("--calibration", {"type": Path, "help": "isotonic map from `aife calibrate`; omit to train on raw scores"}),
)
def _student_train(a: argparse.Namespace, config: dict[str, Any]) -> None:
    from aife.calibrate import apply
    from aife.student import StudentConfig, train

    df = read(a.postings).merge(read(a.teacher), on="posting_id")
    raw = df.teacher_score.to_numpy(float)
    df = df.assign(text=text(df), label=apply(raw, a.calibration) if a.calibration else raw)
    log.info("student metrics: %s", train(df, StudentConfig(**config.get("student", {})), a.out))


@command("student-score", arg("--postings"), arg("--model"), arg("--out"), arg("--embeddings"))
def _student_score(a: argparse.Namespace, _: dict[str, Any]) -> None:
    from aife.student import score

    postings = read(a.postings)
    scores, embeddings = score(postings.assign(text=text(postings)), a.model)
    write(scores, a.out)
    np.save(a.embeddings, embeddings)


# --- Section 4.6 ----------------------------------------------------------------------------------


@command("evaluate", arg("--gold"), arg("--postings"), arg("--teacher"), arg("--student"), arg("--full"), arg("--out"))
def _evaluate(a: argparse.Namespace, config: dict[str, Any]) -> None:
    from aife import evaluate
    from aife.corpus import economies

    spec = config["evaluate"]
    gold = read(a.gold).merge(read(a.postings), on=["posting_id", "year"])
    for name, path, column in (
        ("teacher", a.teacher, "teacher_score"),
        ("student", a.student, "student_score"),
        ("full", a.full, "student_score"),
    ):
        gold = gold.merge(read(path)[["posting_id", column]].rename(columns={column: name}), on="posting_id")
    gold = gold.assign(
        economy=gold.country.map(economies().economy).fillna("unknown"), language=gold.language.fillna("")
    )
    methods = {
        "KW-Dict": evaluate.keyword_scores(text(gold), evaluate.lexicon(), spec["k"]),
        "Teacher": gold.teacher.to_numpy(float),
        "Student without calibration": gold.student.to_numpy(float),
        "Full pipeline": gold.full.to_numpy(float),
    }
    write(evaluate.score_table(gold, methods, "Full pipeline", spec["resamples"], spec["seed"]), a.out)
    write(evaluate.strata_table(gold, methods), a.out.with_name(a.out.stem + "-strata.csv"))
    y = gold.human_score.to_numpy(float)
    if min((y >= 5).sum(), (y < 5).sum()) >= 10:
        tfidf = evaluate.tfidf_scores(text(gold), y, spec["seed"], spec["tfidf_test_size"])
        test = gold.iloc[tfidf.pop("index")]
        sub = {"Full pipeline": test.full.to_numpy(float), **tfidf}
        write(
            evaluate.score_table(test.reset_index(drop=True), sub, "Full pipeline", spec["resamples"], spec["seed"]),
            a.out.with_name(a.out.stem + "-tfidf.csv"),
        )
    else:
        log.info("TF-IDF baseline skipped: the gold set needs ten postings on each side of AIFE 5")


# --- Sections 4.5, 4.7 and 5 ---------------------------------------------------------------------


@command(
    "panel",
    arg("--postings"),
    arg("--scores"),
    arg("--out"),
    ("--firms", {"type": Path, "help": "firm attributes: firm, naics, founded, revenue, employees"}),
)
def _panel(a: argparse.Namespace, config: dict[str, Any]) -> None:
    from aife import panel

    scored = read(a.postings).merge(read(a.scores), on="posting_id")
    scored = scored.rename(columns={"student_score": "score", "student_task": "task"})
    full = panel.build(scored, read(a.firms) if a.firms else None)
    write(full, a.out)
    descriptives = panel.describe(full)
    write(descriptives, a.out.with_name("descriptives.csv"))
    panel.figure(descriptives, a.out.with_name("figure5-6-descriptives.png"))
    write(panel.restrict(full, **config.get("sample", {})), a.out.with_name("estimation-sample.csv"))


@command(
    "estimate",
    arg("--panel"),
    arg("--out"),
    ("--occupations", {"type": Path, "help": "occupation-coded postings: firm, year, soc, score"}),
)
def _estimate(a: argparse.Namespace, config: dict[str, Any]) -> None:
    from aife import econ

    spec, df = config["estimation"], read(a.panel)
    a.out.mkdir(parents=True, exist_ok=True)
    write(econ.table8(df), a.out / "table8-twfe.csv")
    events = {o: econ.event_study(df, o, spec["percentile"]) for o in ("share_routine", "share_creative")}
    write(pd.concat(e.assign(outcome=o) for o, e in events.items()), a.out / "table9-event-study.csv")
    write(econ.robustness(df), a.out / "robustness.csv")
    write(econ.threshold_sweep(df, "share_routine", spec["thresholds"]), a.out / "threshold-sweep.csv")
    result: dict[str, object] = {"bound": bound(events["share_routine"])}
    if a.occupations:
        df = df.merge(econ.bartik(read(a.occupations), tuple(spec["pre_years"])), on=["firm", "year"])
        iv = pd.DataFrame([econ.shift_share_iv(df, o) for o in ("share_routine", "share_creative")])
        write(iv, a.out / "table10-iv.csv")
        result["beta_iv"] = float(iv.coef.iloc[0])
    (a.out / "causal.json").write_text(json.dumps(result, indent=2))


def bound(event_study: pd.DataFrame) -> list[float]:
    """Upper end of the 99% interval of |displacement| at event times 1-3 (equation 15)."""
    post = event_study.set_index("k").loc[[1, 2, 3]]
    return list((post.twfe.abs() + 2.576 * post.twfe_se).astype(float))


@command("validate-estimators", arg("--out"))
def _validate_estimators(a: argparse.Namespace, config: dict[str, Any]) -> None:
    from aife import econ, simulate

    spec = config["validation"]
    beta, effects, beta_iv = spec["twfe_beta"], {int(k): v for k, v in spec["event_effects"].items()}, spec["iv_beta"]
    rows = [
        econ.estimate_row(
            econ.twfe(simulate.twfe_panel(beta, spec["firms"]), "share_routine"),
            "aife_lag1",
            estimator="TWFE, eq. (5)",
            planted=beta,
        )
    ]
    es = econ.event_study(simulate.staggered_panel(effects, spec["firms"]), "share_routine")
    for r in es.itertuples():
        rows += [
            {"estimator": f"event study k={r.k}", "planted": effects.get(r.k, 0.0), "coef": r.twfe, "se": r.twfe_se},
            {"estimator": f"Callaway-Sant'Anna k={r.k}", "planted": effects.get(r.k, 0.0), "coef": r.cs, "se": r.cs_se},
        ]
    postings, iv_panel = simulate.iv_postings(beta_iv, spec["firms"] // 2)
    iv_panel = iv_panel.merge(econ.bartik(postings, (2012, 2015)), on=["firm", "year"])
    iv = econ.shift_share_iv(iv_panel, "share_routine")
    rows.append(iv | {"estimator": "shift-share 2SLS, eq. (7)-(9)", "planted": beta_iv})
    write(pd.DataFrame(rows)[["estimator", "planted", "coef", "se", "kp_f"]], a.out / "estimator-validation.csv")
    (a.out / "causal.json").write_text(json.dumps({"beta_iv": iv["coef"], "bound": bound(es)}, indent=2))


# --- Section 6 ------------------------------------------------------------------------------------


def run_forecast(
    panel: pd.DataFrame, postings: pd.DataFrame, embeddings: np.ndarray, causal: Path, config: dict[str, Any], out: Path
) -> None:
    from aife import forecast

    spec = forecast.ForecastConfig(**config.get("forecast", {}))
    effects = json.loads(causal.read_text())
    panel = panel.merge(forecast.slis(postings, embeddings, spec.pca_k), on=["firm", "year"], how="left")
    out.mkdir(parents=True, exist_ok=True)
    write(forecast.granger(panel), out / "table13-granger.csv")
    run = config["backtest"]
    result = forecast.backtest(panel, spec, effects["beta_iv"], effects["bound"], run["first_test"], run["windows"])
    write(result, out / "backtest-predictions.csv")
    write(forecast.summarise(result, spec.decay), out / "table14-16-accuracy-coverage.csv")
    write(forecast.early_warnings(result, spec.decay, effects["beta_iv"]), out / "early-warnings.csv")


@command(
    "forecast", arg("--panel"), arg("--postings"), arg("--scores"), arg("--embeddings"), arg("--causal"), arg("--out")
)
def _forecast(a: argparse.Namespace, config: dict[str, Any]) -> None:
    postings = read(a.postings).merge(read(a.scores), on="posting_id").rename(columns={"student_score": "score"})
    run_forecast(read(a.panel), postings, np.load(a.embeddings), a.causal, config, a.out)


@command("validate-forecast", arg("--causal"), arg("--out"))
def _validate_forecast(a: argparse.Namespace, config: dict[str, Any]) -> None:
    from aife import panel, simulate

    postings, embeddings = simulate.forecast_panel(config["validation"]["forecast_firms"])
    firm_year = panel.build(postings.assign(task="Routine", country="US"))
    firm_year["naics"] = firm_year.firm.map(postings.groupby("firm").naics.first())
    run_forecast(firm_year, postings, embeddings, a.causal, config, a.out)


# --- Theory ---------------------------------------------------------------------------------------


@command("theory", arg("--out"))
def _theory(a: argparse.Namespace, _: dict[str, Any]) -> None:
    from aife import theory

    a.out.mkdir(parents=True, exist_ok=True)
    results = theory.simulate()
    write(results, a.out / "simulation_results.csv")
    theory.figure(results, theory.Params(), a.out / "simulation-panels.png")
    write(theory.sensitivity((1.0, 2.0, 3.0), a.out / "growth-sensitivity.png"), a.out / "growth-sensitivity.csv")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="aife", description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/paper.toml"))
    sub = parser.add_subparsers(dest="command", required=True)
    for name, (_, options) in COMMANDS.items():
        p = sub.add_parser(name)
        for flag, kwargs in options:
            p.add_argument(flag, **kwargs)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    config = tomllib.loads(args.config.read_text()) if args.config.exists() else {}
    COMMANDS[args.command][0](args, config)
