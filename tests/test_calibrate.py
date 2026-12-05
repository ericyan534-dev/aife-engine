import numpy as np
import pandas as pd
import pytest

from aife import calibrate


def test_icc21_matches_shrout_fleiss_example() -> None:
    a = np.array([9, 6, 8, 7, 10, 6], float)
    b = np.array([2, 1, 4, 1, 5, 2], float)
    # Two-way random, absolute agreement, single rater, computed by hand from the ANOVA table.
    msr, msc = 2 * np.var((a + b) / 2, ddof=1), 6 * np.var([a.mean(), b.mean()], ddof=1)
    mse = (
        np.sum((np.column_stack([a, b]) - ((a + b) / 2)[:, None] - [a.mean(), b.mean()] + np.r_[a, b].mean()) ** 2) / 5
    )
    assert calibrate.icc21(a, b) == pytest.approx((msr - mse) / (msr + mse + 2 * (msc - mse) / 6))
    assert calibrate.icc21(a, a) == pytest.approx(1.0)


def test_consensus_adjudicates_large_disagreements() -> None:
    coded = pd.DataFrame(
        {
            "posting_id": ["a", "b", "c"],
            "year": [2020] * 3,
            "score_a": [1.0, 8.0, 5.0],
            "score_b": [2.0, 5.0, 6.0],
            "score_c": [None, 7.5, None],
            "task_a": ["Routine", "Complex", "Creative"],
            "task_b": ["Routine", "Complex", "Complex"],
            "task_c": [None, None, "Creative"],
        }
    )
    labels, stats = calibrate.consensus(coded)
    assert list(labels.human_score) == [1.5, 7.5, 5.5]
    assert list(labels.human_task) == ["Routine", "Complex", "Creative"]
    assert stats["adjudicated_share"] == pytest.approx(1 / 3)
    with pytest.raises(ValueError, match="third coder"):
        calibrate.consensus(coded.assign(score_c=None))


def test_isotonic_recovers_monotone_distortion(tmp_path: object) -> None:
    rng = np.random.default_rng(0)
    truth = rng.uniform(0, 10, 4000)
    teacher = 5 + 0.5 * (truth - 5)  # compressed toward the centre of the scale
    path = tmp_path / "iso.json"  # type: ignore[operator]
    calibrate.fit(teacher, truth, path)
    fixed = calibrate.apply(teacher, path)
    assert np.mean(np.abs(fixed - truth)) < 0.05
    assert calibrate.ece(fixed, truth)[0] < calibrate.ece(teacher, truth)[0] / 10
    assert calibrate.ece(truth, truth) == (0.0, 0.0)


def test_draw_is_stratified_one_per_firm_year_and_disjoint() -> None:
    rng = np.random.default_rng(1)
    n = 600
    postings = pd.DataFrame(
        {
            "posting_id": [f"p{i}" for i in range(n)],
            "firm": rng.choice([f"f{i}" for i in range(150)], n),
            "year": rng.choice([2021, 2022], n),
            "country": rng.choice(["US", "IN", "RU"], n),
            "tokens": rng.integers(20, 900, n),
            "title": "t",
            "description": "d",
        }
    )
    first = calibrate.draw(postings, [2021, 2022], 40, seed=0)
    second = calibrate.draw(postings, [2021, 2022], 40, seed=0, exclude=frozenset(first.posting_id))
    assert first.groupby("year").size().le(40).all()
    assert not set(first.posting_id) & set(second.posting_id)
    merged = first.merge(postings[["posting_id", "firm"]], on="posting_id")
    assert not merged.duplicated(["firm", "year"]).any()
    assert first.stratum.str.split("|").str[0].isin(["developed", "developing", "transition"]).all()
    assert set(calibrate.CODER_COLUMNS) <= set(first.columns)
