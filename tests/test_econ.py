import numpy as np
import pandas as pd
import pytest

from aife import econ, simulate


def test_twfe_recovers_planted_slope() -> None:
    fit = econ.twfe(simulate.twfe_panel(-0.07, firms=600), "share_routine")
    assert fit.coef()["aife_lag1"] == pytest.approx(-0.07, abs=0.01)


def test_event_study_and_callaway_santanna_recover_dynamics() -> None:
    effects = {0: -0.01, 1: -0.02, 2: -0.04, 3: -0.05}
    es = econ.event_study(simulate.staggered_panel(effects, firms=1500), "share_routine").set_index("k")
    for k in (-3, -2):
        assert abs(es.cs[k]) < 3 * es.cs_se[k] + 0.002
    for k in (0, 1, 2):
        assert es.cs[k] == pytest.approx(effects[k], abs=0.006)
        assert es.twfe[k] == pytest.approx(effects[k], abs=0.006)


def test_bartik_is_leave_one_out() -> None:
    postings = pd.DataFrame(
        {
            "firm": ["a", "a", "b", "a", "b", "a", "b"],
            "year": [2012, 2012, 2012, 2016, 2016, 2017, 2017],
            "soc": [1, 2, 1, 1, 1, 1, 1],
            "score": [1.0, 1.0, 1.0, 2.0, 4.0, 3.0, 8.0],
        }
    )
    z = econ.bartik(postings, (2012, 2015)).set_index(["firm", "year"]).z
    # Firm a: shares {1: .5, 2: .5}; leave-one-out mean in occupation 1 uses firm b only: 4 -> 8.
    assert z["a", 2017] == pytest.approx(0.5 * (8 / 4 - 1))
    assert z["b", 2017] == pytest.approx(1.0 * (3 / 2 - 1))


def test_shift_share_iv_removes_endogeneity_bias() -> None:
    postings, df = simulate.iv_postings(-0.25, firms=300)
    df = df.merge(econ.bartik(postings, (2012, 2015)), on=["firm", "year"])
    iv = econ.shift_share_iv(df, "share_routine")
    assert iv["coef"] == pytest.approx(-0.25, abs=0.12)
    assert iv["kp_f"] > 100


def test_robustness_and_threshold_sweep_run() -> None:
    df = simulate.twfe_panel(-0.07, firms=300)
    table = econ.robustness(df).set_index("spec")
    assert {"baseline", "cluster: industry", "HIC", "LMIC", "Large", "SME", "sector 51"} <= set(table.index)
    assert 0 <= table.loc["LMIC", "equality_p"] <= 1
    sweep = econ.threshold_sweep(simulate.staggered_panel({0: -0.02}, firms=600), "share_routine", [50, 75])
    assert np.isfinite(sweep.mean_post_effect).all()
    assert econ.table8(df.assign(share_creative_lag1=df.share_creative)).shape[0] == 4
