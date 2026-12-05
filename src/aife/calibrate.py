"""Gold-standard sampling, coder agreement and isotonic score calibration (section 4.4, App. D-E)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import cohen_kappa_score

from aife.corpus import economies

ADJUDICATE_ABOVE = 1.5
INTENSIVE = 5.0
CODER_COLUMNS = ["score_a", "task_a", "score_b", "task_b", "score_c", "task_c"]


def strata(postings: pd.DataFrame) -> pd.Series:
    """Geography (UN M49 economy group) x firm-size tercile x posting-length tercile, per year.

    Firm size is the ``employees`` column when the firm table supplies it, and the firm's posting
    count in that year otherwise.
    """
    eco = postings.country.map(economies().economy).fillna("unknown")
    size = (
        postings["employees"]
        if "employees" in postings
        else postings.groupby(["firm", "year"]).posting_id.transform("size")
    )

    def tercile(s: pd.Series) -> pd.Series:
        return s.groupby(postings.year).transform(lambda x: (3 * (x.rank(method="first") - 1) // len(x)).astype(int))

    return eco + "|" + tercile(size).astype(str) + "|" + tercile(postings.tokens).astype(str)


def draw(
    postings: pd.DataFrame, years: list[int], per_year: int, seed: int, exclude: frozenset[str] = frozenset()
) -> pd.DataFrame:
    """Proportionally stratified sample of ``per_year`` postings per year, one per firm-year."""
    pool = postings[postings.year.isin(years) & ~postings.posting_id.isin(exclude)].copy()
    pool["stratum"] = strata(pool)
    pool = pool.sample(frac=1, random_state=seed).drop_duplicates(["firm", "year"])
    picked = []
    for _, year in pool.groupby("year"):
        frac = min(1.0, per_year / len(year))
        picked.append(year.groupby("stratum").sample(frac=frac, random_state=seed).head(per_year))
    gold = pd.concat(picked)[["posting_id", "year", "stratum", "title", "description"]]
    return gold.assign(**dict.fromkeys(CODER_COLUMNS, pd.NA)).reset_index(drop=True)


def icc21(a: np.ndarray, b: np.ndarray) -> float:
    """ICC(2,1): two-way random effects, absolute agreement, single rater (Shrout and Fleiss)."""
    x = np.column_stack([a, b]).astype(float)
    n, k = x.shape
    grand = x.mean()
    msr = k * ((x.mean(1) - grand) ** 2).sum() / (n - 1)
    msc = n * ((x.mean(0) - grand) ** 2).sum() / (k - 1)
    mse = ((x - x.mean(1, keepdims=True) - x.mean(0) + grand) ** 2).sum() / ((n - 1) * (k - 1))
    return float((msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n))


def consensus(coded: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, float]]:
    """Agreement statistics and consensus labels from two coders, with third-coder adjudication.

    Scores more than 1.5 points apart, and task labels the two coders disagree on, take the third
    coder's label; other scores are the mean of the two coders.
    """
    a, b = coded.score_a.astype(float), coded.score_b.astype(float)
    disputed = (a - b).abs() > ADJUDICATE_ABOVE
    task_disputed = coded.task_a != coded.task_b
    missing = (disputed & coded.score_c.isna()) | (task_disputed & coded.task_c.isna())
    if missing.any():
        raise ValueError(f"{int(missing.sum())} disputed postings still need a third coder")
    out = coded[["posting_id", "year"]].copy()
    out["human_score"] = np.where(disputed, coded.score_c.astype(float), (a + b) / 2)
    out["human_task"] = np.where(task_disputed, coded.task_c, coded.task_a)
    stats = {
        "n": float(len(coded)),
        "kappa_binary": float(cohen_kappa_score(a >= INTENSIVE, b >= INTENSIVE)),
        "icc21": icc21(a.to_numpy(), b.to_numpy()),
        "adjudicated_share": float(disputed.mean()),
    }
    return out, stats


def fit(teacher: np.ndarray, human: np.ndarray, path: Path) -> None:
    """Fit the monotone map from teacher scores to human consensus and store its knots."""
    iso = IsotonicRegression(y_min=0, y_max=10, out_of_bounds="clip").fit(teacher, human)
    path.write_text(json.dumps({"x": iso.X_thresholds_.tolist(), "y": iso.y_thresholds_.tolist()}))


def apply(scores: np.ndarray, path: Path) -> np.ndarray:
    knots = json.loads(path.read_text())
    return np.asarray(np.interp(scores, knots["x"], knots["y"]))


def ece(predicted: np.ndarray, truth: np.ndarray, bins: int = 10) -> tuple[float, float]:
    """Expected and maximum calibration error over equal-width bins of the 0-10 scale."""
    which = np.clip((predicted / 10 * bins).astype(int), 0, bins - 1)
    gaps = [
        (np.mean(which == b), abs(predicted[which == b].mean() - truth[which == b].mean()))
        for b in range(bins)
        if np.any(which == b)
    ]
    return float(sum(w * g for w, g in gaps)), float(max(g for _, g in gaps))
