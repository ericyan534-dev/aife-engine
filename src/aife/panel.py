"""Firm-year indices (section 4.5), descriptive series (section 4.7) and the estimation sample (5.1)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from aife.corpus import economies
from aife.teacher import TASKS

SHARES = [f"share_{t.lower()}" for t in TASKS]


def build(postings: pd.DataFrame, firms: pd.DataFrame | None = None) -> pd.DataFrame:
    """Aggregate scored postings (firm, year, country, score, task) to firm-years.

    ``aife`` is equation (3), the mean score divided by 10; the shares are equation (4). Optional
    firm attributes (firm, naics, founded, revenue, employees) are merged on ``firm``.
    """
    grouped = postings.groupby(["firm", "year"])
    panel = grouped.agg(n_postings=("score", "size"), aife=("score", "mean")).reset_index()
    panel["aife"] /= 10
    shares = pd.crosstab([postings.firm, postings.year], postings.task, normalize="index")
    shares = shares.reindex(columns=list(TASKS), fill_value=0.0)
    shares.columns = pd.Index(SHARES)
    panel = panel.merge(shares.reset_index(), on=["firm", "year"])
    country = postings[postings.country.fillna("") != ""].groupby("firm").country.agg(lambda c: c.mode().iloc[0])
    panel["country"] = panel.firm.map(country).fillna("")
    if firms is not None:
        panel = panel.merge(firms, on="firm", how="left")
    panel["log_postings"] = np.log(panel.n_postings)
    if "founded" in panel:
        panel["log_age"] = np.log1p((panel.year - panel.founded).clip(lower=0))
    panel["income"] = np.where(panel.country.map(economies().income_fy2024) == "H", "HIC", "LMIC")
    panel["large"] = panel.n_postings >= panel.groupby("year").n_postings.transform("median")
    return add_lags(panel.sort_values(["firm", "year"]).reset_index(drop=True))


def add_lags(panel: pd.DataFrame) -> pd.DataFrame:
    """One-year lags of AIFE and the shares; missing when the previous year is absent."""
    previous = panel[["firm", "year", "aife", *SHARES]].assign(year=lambda d: d.year + 1)
    return panel.merge(previous, on=["firm", "year"], how="left", suffixes=("", "_lag1"))


def adoption_year(panel: pd.DataFrame, percentile: float = 75) -> pd.Series:
    """First year a firm's AIFE exceeds that year's cross-sectional percentile; 0 if never."""
    threshold = panel.groupby("year").aife.transform(lambda a: np.percentile(a, percentile))
    first = panel[panel.aife > threshold].groupby("firm").year.min()
    return panel.firm.map(first).fillna(0).astype(int)


def describe(panel: pd.DataFrame) -> pd.DataFrame:
    """Table 7 layout: posting-weighted mean and 75th percentile of AIFE (0-10) and task shares."""
    rows = []
    for year, g in panel.groupby("year"):
        w = g.n_postings
        row = {
            "year": year,
            "firms": len(g),
            "aife_mean": 10 * np.average(g.aife, weights=w),
            "aife_p75": 10 * np.percentile(g.aife, 75),
        }
        rows.append(row | {f"{s}_pct": 100 * np.average(g[s], weights=w) for s in SHARES})
    return pd.DataFrame(rows)


def figure(descriptives: pd.DataFrame, path: Path) -> None:
    """Figures 5 and 6: mean and 75th-percentile AIFE, and task shares, by year."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4))
    left.plot(descriptives.year, descriptives.aife_mean, "o-", label="mean")
    left.plot(descriptives.year, descriptives.aife_p75, "s--", label="75th percentile")
    left.set(xlabel="year", ylabel="AIFE (0-10)", title="AI intensity")
    for share in SHARES:
        right.plot(descriptives.year, descriptives[f"{share}_pct"], "o-", label=share.split("_")[1])
    right.set(xlabel="year", ylabel="share of postings (%)", title="Task composition")
    for ax in (left, right):
        ax.legend()
        ax.grid(True)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def restrict(
    panel: pd.DataFrame, min_run: int = 3, min_postings: int = 5, controls: tuple[str, ...] = ("log_age", "naics")
) -> pd.DataFrame:
    """Section 5.1: at least ``min_postings`` per year, non-missing controls, and firm-years that
    belong to a run of at least ``min_run`` consecutive years."""
    kept = panel[panel.n_postings >= min_postings].dropna(subset=[c for c in controls if c in panel])
    kept = kept.sort_values(["firm", "year"])
    run = (kept.year.diff().ne(1) | kept.firm.ne(kept.firm.shift())).cumsum()
    return kept[kept.groupby(run).year.transform("size") >= min_run].reset_index(drop=True)
