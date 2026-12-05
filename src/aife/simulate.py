"""Simulated panels with planted effects, used only to validate the estimators and the forecaster."""

from __future__ import annotations

import numpy as np
import pandas as pd

from aife.panel import add_lags

YEARS = list(range(2015, 2025))


def _frame(rng: np.random.Generator, firms: int) -> pd.DataFrame:
    df = pd.DataFrame([(f"firm{i:05d}", t) for i in range(firms) for t in YEARS], columns=["firm", "year"])
    i = df.firm.str[4:].astype(int).to_numpy()
    df["naics"] = np.array(["31", "44", "51", "52", "54", "62"])[i % 6]
    df["country"] = np.array(["US", "DE", "IN", "BR"])[i % 4]
    df["income"] = np.where(df.country.isin(["US", "DE"]), "HIC", "LMIC")
    df["n_postings"] = rng.poisson(np.exp(rng.normal(3, 0.6, firms)))[i] + 5
    df["log_postings"] = np.log(df.n_postings)
    df["log_age"] = np.log1p(rng.integers(1, 60, firms)[i] + df.year - 2015)
    df["large"] = df.n_postings >= df.groupby("year").n_postings.transform("median")
    df["share_creative"] = rng.uniform(0.1, 0.3, len(df))
    df["share_complex"] = 1 - df.share_creative - 0.4
    return df


def twfe_panel(beta: float, firms: int = 1500, seed: int = 0) -> pd.DataFrame:
    """Routine share responds to lagged AIFE with slope ``beta``; AIFE correlates with firm effects."""
    rng = np.random.default_rng(seed)
    df = _frame(rng, firms)
    firm_effect = rng.normal(0, 0.05, firms)[df.firm.str[4:].astype(int)]
    df["aife"] = np.clip(0.2 + 2 * firm_effect + 0.02 * (df.year - 2015) + rng.normal(0, 0.05, len(df)), 0, 1)
    industry_trend = df.naics.astype(int) / 1e4 * (df.year - 2015)
    lagged = df.groupby("firm").aife.shift()
    df["share_routine"] = 0.4 + firm_effect + industry_trend + beta * lagged + rng.normal(0, 0.01, len(df))
    return add_lags(df).dropna(subset=["aife_lag1", "share_routine_lag1"])


def staggered_panel(effects: dict[int, float], firms: int = 1500, seed: int = 0) -> pd.DataFrame:
    """Staggered adoption: AIFE jumps above the 75th percentile in the adoption year and the routine
    share then moves by ``effects[k]`` at event time k, growing faster for earlier cohorts."""
    rng = np.random.default_rng(seed)
    df = _frame(rng, firms)
    i = df.firm.str[4:].astype(int).to_numpy()
    cohort = rng.choice([0, 2018, 2020, 2022], firms, p=[0.82, 0.06, 0.06, 0.06])[i]
    k = df.year - cohort
    adopted = (cohort > 0) & (k >= 0)
    df["aife"] = np.where(adopted, 0.6 + rng.uniform(0, 0.05, len(df)), 0.1)
    tilt = np.where(cohort == 2018, 1.2, np.where(cohort == 2020, 1.0, 0.8))
    effect = np.where(adopted, k.clip(upper=3).map(lambda e: effects.get(e, 0.0)) * tilt, 0.0)
    df["share_routine"] = 0.4 + rng.normal(0, 0.05, firms)[i] - 0.003 * (df.year - 2015) + effect
    df["share_routine"] += rng.normal(0, 0.01, len(df))
    return add_lags(df)


def iv_postings(
    beta: float, firms: int = 800, occupations: int = 40, seed: int = 0
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Occupation-coded postings and a firm-year panel where an unobserved shock moves both AIFE
    and the routine share, so OLS is biased and the shift-share instrument identifies ``beta``."""
    rng = np.random.default_rng(seed)
    years = list(range(2012, 2025))
    mix = rng.dirichlet(np.full(occupations, 0.3), firms)
    growth = rng.normal(0.05, 0.1, (occupations, len(years)))
    level = rng.uniform(0.5, 2, occupations)[:, None] * np.exp(np.cumsum(growth, 1))
    rows = []
    for f in range(firms):
        occ = rng.choice(occupations, size=(len(years), 30), p=mix[f])
        for t, year in enumerate(years):
            scores = np.clip(level[occ[t], t] + rng.normal(0, 0.3, 30), 0, 10)
            rows += [(f"firm{f:05d}", year, int(o), s) for o, s in zip(occ[t], scores, strict=True)]
    postings = pd.DataFrame(rows, columns=["firm", "year", "soc", "score"])
    df = _frame(rng, firms)
    exposure = (mix @ growth)[df.firm.str[4:].astype(int), df.year - years[0]]
    shock = rng.normal(0, 0.05, len(df))
    df["aife"] = 0.3 + 2 * exposure + shock
    df["share_routine"] = 0.4 + beta * df.aife - 2 * shock + rng.normal(0, 0.01, len(df))
    return postings, df


def forecast_panel(firms: int = 400, dim: int = 16, seed: int = 0) -> tuple[pd.DataFrame, np.ndarray]:
    """Posting-level scores and embeddings where a firm's embedding drifts toward the AI frontier a
    year before its AIFE rises, so semantic velocity carries leading information."""
    rng = np.random.default_rng(seed)
    direction = rng.normal(size=dim)
    direction /= np.linalg.norm(direction)
    rows, vectors = [], []
    for f in range(firms):
        drift = rng.uniform(0, 1.0)
        latent = np.cumsum(rng.normal(drift, 0.15, len(YEARS) + 1)).clip(0)
        for t, year in enumerate(YEARS):
            for _ in range(rng.integers(6, 12)):
                score = float(np.clip(latent[t] + rng.normal(0, 0.5), 0, 10))
                vectors.append(rng.normal(size=dim) + direction * (latent[t + 1] + score) * 0.5)
                rows.append((f"firm{f:05d}", year, ["31", "51", "62"][f % 3], score))
    postings = pd.DataFrame(rows, columns=["firm", "year", "naics", "score"])
    postings["posting_id"] = [f"p{j}" for j in range(len(postings))]
    return postings, np.asarray(vectors)


def coders(gold: pd.DataFrame, teacher: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    """Stand-in coder columns for a gold template when no human coding exists: each simulated coder
    reads the teacher score with N(0, 0.75) noise on the 0.5 grid and keeps the teacher's task label
    with probability 0.9; the third coder takes the rounded teacher score."""
    rng = np.random.default_rng(seed)
    df = gold.drop(columns=[c for c in gold if c[:6] in ("score_", "task_c") or c in ("task_a", "task_b")])
    df = df.merge(teacher[["posting_id", "teacher_score", "task"]], on="posting_id")
    tasks = np.array(["Routine", "Complex", "Creative"])
    for coder in "ab":
        noisy = np.round(2 * (df.teacher_score + rng.normal(0, 0.75, len(df)))) / 2
        df[f"score_{coder}"] = noisy.clip(0, 10)
        df[f"task_{coder}"] = np.where(rng.random(len(df)) < 0.9, df.task, rng.choice(tasks, len(df)))
    df["score_c"], df["task_c"] = df.teacher_score.astype(float), df.task
    return df.drop(columns=["teacher_score", "task"])
