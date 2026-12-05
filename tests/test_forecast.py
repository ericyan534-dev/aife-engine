import numpy as np
import pandas as pd
import pytest
import torch

from aife import forecast, panel, simulate


def test_split_conformal_coverage_on_exchangeable_data() -> None:
    rng = np.random.default_rng(0)
    covered = []
    for _ in range(300):
        cal, test = np.abs(rng.standard_t(3, 200)), np.abs(rng.standard_t(3, 50))
        covered.append(np.mean(test <= forecast.conformal_radius(cal, 0.1)))
    assert np.mean(covered) >= 0.9 - 0.01


def test_weighted_radius_reduces_to_split_conformal_with_equal_weights() -> None:
    scores = np.arange(1.0, 20.0)
    plain = forecast.conformal_radius(scores, 0.1)
    assert forecast.conformal_radius(scores, 0.1, np.ones_like(scores)) == plain
    recent = np.where(scores > 10, 1.0, np.exp(-0.3 * 3))
    assert forecast.conformal_radius(scores, 0.1, recent) >= plain


def test_causal_penalty_and_pinball_by_hand() -> None:
    median = torch.tensor([[0.5, 1.0, 2.0]])
    penalty = forecast.causal_penalty(
        median, torch.tensor([0.0]), torch.ones(1, 3), beta=-0.1, bound=torch.tensor([0.08, 0.08, 0.08])
    )
    assert penalty.item() == pytest.approx((0 + 0.02**2 + 0.12**2) / 3)
    pred = torch.zeros(1, 3, len(forecast.QUANTILES))
    loss = forecast.pinball(pred, torch.ones(1, 3), torch.ones(1, 3))
    assert loss.item() == pytest.approx(np.mean(forecast.QUANTILES))
    lo, hi = forecast.displacement(np.array([2.1]), np.array([3.1]), np.array([4.6]), -0.5)
    assert (lo[0], hi[0]) == pytest.approx((-1.25, -0.5))


def test_slis_geometry() -> None:
    rng = np.random.default_rng(0)
    emb = rng.normal(size=(40, 3))
    postings = pd.DataFrame(
        {
            "firm": ["f"] * 20 + ["g"] * 20,
            "year": [2020] * 10 + [2021] * 10 + [2020] * 10 + [2021] * 10,
            "naics": "51",
            "score": np.tile([9.0] * 5 + [1.0] * 5, 4),
        }
    )
    out = forecast.slis(postings, emb, k=2).set_index(["firm", "year"])
    block = emb[:10]
    assert out.dispersion["f", 2020] == pytest.approx(np.mean(np.sum((block - block.mean(0)) ** 2, 1)))
    frontier = emb[[*range(5), *range(20, 25)]]
    assert np.isfinite(out.distance["f", 2020])
    assert out.velocity.isna().sum() == 2
    centroid, mu = block.mean(0), frontier.mean(0)
    cos20 = centroid @ mu / np.linalg.norm(centroid) / np.linalg.norm(mu)
    nxt = emb[10:20].mean(0)
    mu21 = emb[[*range(10, 15), *range(30, 35)]].mean(0)
    assert out.velocity["f", 2021] == pytest.approx(nxt @ mu21 / np.linalg.norm(nxt) / np.linalg.norm(mu21) - cos20)


def test_backtest_runs_every_model() -> None:
    postings, emb = simulate.forecast_panel(firms=60, dim=8)
    p = panel.build(postings.assign(task="Routine", country="US"))
    p["naics"] = p.firm.map(postings.groupby("firm").naics.first())
    p = p.merge(forecast.slis(postings, emb, 4), on=["firm", "year"], how="left")
    config = forecast.ForecastConfig(hidden=8, heads=2, epochs=3, patience=2, trees=20, batch_size=64)
    result = forecast.backtest(p, config, beta=-0.3, bound=[0.05, 0.06, 0.07], first_test=2023, n_windows=1)
    assert (result.target_year == result.year + result.h).all()
    assert set(result.split) == {"calibration", "test"}
    table = forecast.summarise(result, decay=0.3)
    assert set(table.model) == {"AR(2)", "XGBoost", "XGBoost + SLI", "TFT (no SLI)", "Full model"}
    assert table.cov90.between(0, 1).all()
    assert forecast.granger(p).sli.tolist() == list(forecast.SLIS)
