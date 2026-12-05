import numpy as np
import pandas as pd
import pytest

from aife import panel


def scored() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "firm": ["a", "a", "a", "b", "b"],
            "year": [2020, 2020, 2021, 2020, 2021],
            "country": ["DE", "DE", "", "IN", "IN"],
            "score": [2.0, 4.0, 8.0, 0.0, 10.0],
            "task": ["Routine", "Creative", "Complex", "Routine", "Routine"],
        }
    )


def test_equations_3_and_4() -> None:
    p = panel.build(scored(), pd.DataFrame({"firm": ["a", "b"], "naics": [51, 31], "founded": [2000, 2019]}))
    a2020 = p[(p.firm == "a") & (p.year == 2020)].iloc[0]
    assert a2020.aife == pytest.approx(0.3)
    assert (a2020.share_routine, a2020.share_complex, a2020.share_creative) == (0.5, 0.0, 0.5)
    assert np.allclose(p[panel.SHARES].sum(axis=1), 1)
    assert list(p.income) == ["HIC", "HIC", "LMIC", "LMIC"]
    assert p.aife_lag1.isna().sum() == 2
    assert p.loc[(p.firm == "a") & (p.year == 2021), "aife_lag1"].item() == pytest.approx(0.3)
    assert p.log_age.iloc[-1] == pytest.approx(np.log1p(2))


def test_adoption_year_and_descriptives() -> None:
    p = pd.DataFrame(
        {
            "firm": list("abcdabcd"),
            "year": [2020] * 4 + [2021] * 4,
            "aife": [0.1, 0.2, 0.3, 0.9, 0.1, 0.95, 0.3, 0.9],
            "n_postings": [1, 1, 1, 1, 1, 1, 1, 3],
            **{s: [1 / 3] * 8 for s in panel.SHARES},
        }
    )
    assert list(panel.adoption_year(p)) == [0, 2021, 0, 2020] * 2
    d = panel.describe(p)
    assert d.aife_mean.iloc[1] == pytest.approx(10 * (0.1 + 0.95 + 0.3 + 2.7) / 6)


def test_restrict_keeps_three_year_runs_with_five_postings() -> None:
    p = pd.DataFrame(
        {
            "firm": ["a"] * 4 + ["b"] * 3,
            "year": [2015, 2016, 2017, 2019, 2015, 2017, 2018],
            "n_postings": 6,
            "log_age": 1.0,
            "naics": 51,
        }
    )
    kept = panel.restrict(p)
    assert list(zip(kept.firm, kept.year, strict=True)) == [("a", 2015), ("a", 2016), ("a", 2017)]
    assert panel.restrict(p.assign(n_postings=4)).empty
