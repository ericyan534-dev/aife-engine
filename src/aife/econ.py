"""Causal estimators of section 5: TWFE (eq. 5), event study (eq. 6), Callaway-Sant'Anna, shift-share IV
(eq. 7-9), heterogeneity (5.5) and robustness (5.6, App. K-Q)."""

from __future__ import annotations

import warnings
from typing import Any

import moderndid
import numpy as np
import pandas as pd
import pyfixest as pf
from scipy import stats

from aife.panel import adoption_year

EVENT_TIMES = (-3, -2, 0, 1, 2, 3)
CONTROLS = ("log_postings", "log_age")


def estimate_row(fit: Any, term: str, **extra: object) -> dict[str, object]:
    return {
        "term": term,
        "coef": float(fit.coef()[term]),
        "se": float(fit.se()[term]),
        "p": float(fit.pvalue()[term]),
        "n": int(fit._N),
        **extra,
    }


def twfe(
    panel: pd.DataFrame,
    outcome: str,
    industry_year: bool = True,
    cluster: str = "firm",
    lagged_dv: bool = True,
    controls: tuple[str, ...] = CONTROLS,
    extra_fe: str = "",
) -> Any:
    """Equation (5): outcome on lagged AIFE with firm and industry-by-year fixed effects."""
    rhs = ["aife_lag1", *controls, *([f"{outcome}_lag1"] if lagged_dv else [])]
    fe = "firm + naics:year" if industry_year else "firm + year"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return pf.feols(f"{outcome} ~ {' + '.join(rhs)} | {fe}{extra_fe}", data=panel, vcov={"CRV1": cluster})


def table8(panel: pd.DataFrame) -> pd.DataFrame:
    """Baseline TWFE estimates for the routine and creative shares, with and without industry x year FE."""
    rows = []
    for outcome in ("share_routine", "share_creative"):
        for iy in (False, True):
            fit = twfe(panel, outcome, industry_year=iy)
            rows.append(
                estimate_row(fit, "aife_lag1", outcome=outcome, industry_year=iy, within_r2=float(fit._r2_within))
            )
    return pd.DataFrame(rows)


def event_study(panel: pd.DataFrame, outcome: str, percentile: float = 75, cs: bool = True) -> pd.DataFrame:
    """Equation (6) by TWFE and by Callaway-Sant'Anna with not-yet-treated controls, k = -1 omitted."""
    full = panel.assign(adopt=adoption_year(panel, percentile))
    rel = full.year - full.adopt
    df = full[(full.adopt == 0) | rel.between(-3, 3)].copy()
    rel = df.year - df.adopt
    names = [f"k_m{-k}" if k < 0 else f"k_{k}" for k in EVENT_TIMES]
    for k, name in zip(EVENT_TIMES, names, strict=True):
        df[name] = ((df.adopt > 0) & (rel == k)).astype(float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = pf.feols(
            f"{outcome} ~ {' + '.join(names + list(CONTROLS))} | firm + naics:year", data=df, vcov={"CRV1": "firm"}
        )
        out = pd.DataFrame(
            {
                "k": EVENT_TIMES,
                "twfe": fit.coef().reindex(names).to_numpy(),
                "twfe_se": fit.se().reindex(names).to_numpy(),
            }
        )
        if not cs:
            return out
        agg = moderndid.aggte(
            moderndid.att_gt(
                full.assign(fid=pd.factorize(full.firm)[0]),
                yname=outcome,
                tname="year",
                idname="fid",
                gname="adopt",
                control_group="notyettreated",
                base_period="universal",
                est_method="reg",
                allow_unbalanced_panel=True,
            ),
            type="dynamic",
            min_e=-3,
            max_e=3,
            cband=False,
            na_rm=True,
        )
    by_k = pd.DataFrame({"k": agg.event_times.astype(int), "cs": agg.att_by_event, "cs_se": agg.se_by_event})
    return out.merge(by_k, on="k", how="left")


def bartik(postings: pd.DataFrame, pre_years: tuple[int, int]) -> pd.DataFrame:
    """Equation (7) from occupation-coded postings (firm, year, soc, score).

    Shares are each firm's posting shares by occupation over ``pre_years``; shifts are the
    leave-one-out national growth rate of mean AIFE in each occupation, excluding firm i.
    """
    pre = postings[postings.year.between(*pre_years)]
    shares = pre.groupby(["firm", "soc"]).size().rename("share").reset_index()
    shares["share"] /= shares.groupby("firm").share.transform("sum")
    national = postings.groupby(["soc", "year"]).score.agg(["sum", "count"]).reset_index()
    own = postings.groupby(["firm", "soc", "year"]).score.agg(["sum", "count"]).reset_index()
    cells = (
        shares.merge(national, on="soc")
        .merge(own, on=["firm", "soc", "year"], how="left", suffixes=("", "_own"))
        .fillna({"sum_own": 0, "count_own": 0})
    )
    cells["loo"] = (cells["sum"] - cells.sum_own) / (cells["count"] - cells.count_own)
    cells = cells.sort_values(["firm", "soc", "year"])
    previous = cells.groupby(["firm", "soc"]).loo.shift()
    lagged_year = cells.groupby(["firm", "soc"]).year.shift() == cells.year - 1
    cells["growth"] = np.where(lagged_year & (previous > 0), cells.loo / previous - 1, 0.0)
    cells["z"] = cells.share * cells.growth
    return cells.groupby(["firm", "year"]).z.sum().reset_index()


def shift_share_iv(panel: pd.DataFrame, outcome: str, cluster: str = "firm") -> dict[str, object]:
    """Equations (8)-(9) by 2SLS; the Kleibergen-Paap F with one instrument is the clustered first-stage Wald F."""
    rhs = " + ".join(CONTROLS)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = pf.feols(f"{outcome} ~ {rhs} + [aife ~ z] | firm + naics:year", data=panel, vcov={"CRV1": cluster})
        first = fit.first_stage
    return estimate_row(
        fit,
        "aife",
        outcome=outcome,
        first_stage=float(first.model.coef()["z"]),
        first_stage_se=float(first.model.se()["z"]),
        kp_f=float(first.diagnostics.f_stat),
    )


def _wald(a: dict[str, Any], b: dict[str, Any]) -> float:
    z = (a["coef"] - b["coef"]) / np.sqrt(a["se"] ** 2 + b["se"] ** 2)
    return float(2 * stats.norm.sf(abs(z)))


def robustness(panel: pd.DataFrame, outcome: str = "share_routine") -> pd.DataFrame:
    """Table 11, section 5.6 and Appendices K, N, P and Q on one dependent variable."""
    base = estimate_row(twfe(panel, outcome), "aife_lag1", spec="baseline")
    rows = [base]
    variants: dict[str, tuple[pd.DataFrame, dict[str, Any]]] = {
        "cluster: industry": (panel, {"cluster": "naics"}),
        "cluster: firm and year": (panel, {"cluster": "firm+year"}),
        "no lagged dependent variable": (panel, {"lagged_dv": False}),
        "country x year FE": (panel, {"extra_fe": " + country:year"}),
        "at least 20 postings": (panel[panel.n_postings >= 20], {}),
        "excluding NAICS 51": (panel[panel.naics.astype(str) != "51"], {}),
        "manufacturing (NAICS 31-33)": (panel[panel.naics.astype(str).isin(["31", "32", "33"])], {}),
    }
    if "revenue" in panel:
        variants["log revenue for log postings"] = (
            panel.assign(log_revenue=np.log(panel.revenue)),
            {"controls": ("log_revenue", "log_age")},
        )
    for name, (data, kwargs) in variants.items():
        if len(data) and data.firm.nunique() > 1:
            rows.append(estimate_row(twfe(data, outcome, **kwargs), "aife_lag1", spec=name))
    for name, mask in (("HIC", panel.income == "HIC"), ("Large", panel.large.astype(bool))):
        a = estimate_row(twfe(panel[mask], outcome), "aife_lag1", spec=name)
        b = estimate_row(twfe(panel[~mask], outcome), "aife_lag1", spec="LMIC" if name == "HIC" else "SME")
        rows += [a, b | {"equality_p": _wald(a, b)}]
    for sector, data in panel.groupby(panel.naics.astype(str)):
        if data.firm.nunique() > 1:
            rows.append(estimate_row(twfe(data, outcome, industry_year=False), "aife_lag1", spec=f"sector {sector}"))
    return pd.DataFrame(rows)


def threshold_sweep(panel: pd.DataFrame, outcome: str, percentiles: list[float]) -> pd.DataFrame:
    """Section 5.6(1): mean post-adoption TWFE event-study coefficient by adoption threshold."""
    rows = []
    for q in percentiles:
        es = event_study(panel, outcome, q, cs=False)
        rows.append({"percentile": q, "mean_post_effect": float(es[es.k >= 0].twfe.mean())})
    return pd.DataFrame(rows)
