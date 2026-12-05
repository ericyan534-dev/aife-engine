import numpy as np
import pandas as pd
import pytest
from scipy import stats

from aife import evaluate


def test_metrics_against_references() -> None:
    rng = np.random.default_rng(0)
    y = rng.uniform(0, 10, 300)
    p = y + rng.normal(0, 1, 300)
    m = evaluate.METRICS
    assert m["pearson"](y, p) == pytest.approx(stats.pearsonr(y, p)[0])
    assert m["r2"](y, p) == pytest.approx(1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2))
    assert m["rmse"](y, y) == 0
    assert m["accuracy"](np.array([6.0, 1.0]), np.array([5.0, 4.9])) == 1.0


def test_keyword_scores_saturate_at_k() -> None:
    texts = pd.Series(["We use PyTorch and machine learning.", "Forklift driver.", "AI " * 20])
    assert list(evaluate.keyword_scores(texts, evaluate.lexicon(), k=8)) == [2.5, 0.0, 10.0]
    assert "machine learning" in evaluate.lexicon()


def test_score_table_and_strata() -> None:
    rng = np.random.default_rng(2)
    n = 120
    gold = pd.DataFrame(
        {
            "human_score": rng.uniform(0, 10, n),
            "tokens": rng.integers(10, 900, n),
            "language": rng.choice(["en", "de"], n),
            "economy": rng.choice(["developed", "developing"], n),
        }
    )
    good = gold.human_score.to_numpy() + rng.normal(0, 0.5, n)
    noise = rng.uniform(0, 10, n)
    table = evaluate.score_table(gold, {"good": good, "noise": noise}, "good", resamples=200, seed=0)
    assert table.set_index("method").loc["good", "pearson"] > 0.9
    assert table.set_index("method").loc["noise", "pearson_p"] < 0.05
    strata = evaluate.strata_table(gold, {"good": good})
    assert set(strata.dimension) == {"length", "language", "economy"}
    assert strata.n.sum() == 3 * n


def test_tfidf_baseline_learns_from_text() -> None:
    texts = pd.Series(["deep learning pytorch models"] * 40 + ["cashier store shifts"] * 40)
    y = np.array([9.0] * 40 + [0.0] * 40)
    out = evaluate.tfidf_scores(texts, y, seed=0, test_size=20)
    assert len(out["index"]) == 20
    assert np.allclose(out["TF-IDF + Ridge"], y[out["index"]], atol=1.5)
    assert ((out["TF-IDF + LR"] >= 5) == (y[out["index"]] >= 5)).all()
