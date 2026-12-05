"""Evaluation against the held-out gold standard and the dictionary baselines (section 4.6)."""

from __future__ import annotations

import re
from collections.abc import Callable
from importlib import resources

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegressionCV, RidgeCV
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split

from aife.calibrate import INTENSIVE, ece

Metric = Callable[[np.ndarray, np.ndarray], float]

METRICS: dict[str, Metric] = {
    "pearson": lambda y, p: float(stats.pearsonr(y, p)[0]),
    "spearman": lambda y, p: float(stats.spearmanr(y, p)[0]),
    "mae": lambda y, p: float(np.mean(np.abs(y - p))),
    "rmse": lambda y, p: float(np.sqrt(np.mean((y - p) ** 2))),
    "r2": lambda y, p: float(1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2)),
    "accuracy": lambda y, p: float(np.mean((y >= INTENSIVE) == (p >= INTENSIVE))),
    "precision": lambda y, p: float(precision_score(y >= INTENSIVE, p >= INTENSIVE, zero_division=0)),
    "recall": lambda y, p: float(recall_score(y >= INTENSIVE, p >= INTENSIVE, zero_division=0)),
    "macro_f1": lambda y, p: float(f1_score(y >= INTENSIVE, p >= INTENSIVE, average="macro")),
    "auc": lambda y, p: float(roc_auc_score(y >= INTENSIVE, p)),
}


def lexicon() -> list[str]:
    text = resources.files("aife.data").joinpath("ai_terms.txt").read_text(encoding="utf-8")
    return [t for t in text.splitlines() if t and not t.startswith("#")]


def keyword_scores(texts: pd.Series, terms: list[str], k: int = 8) -> np.ndarray:
    """KW-Dict: 10 * min(1, count / k) over whole-word, case-insensitive term matches."""
    pattern = re.compile(r"\b(?:" + "|".join(map(re.escape, terms)) + r")\b", re.IGNORECASE)
    counts = texts.map(lambda t: len(pattern.findall(t))).to_numpy()
    return np.asarray(10 * np.minimum(1, counts / k), dtype=float)


def tfidf_scores(texts: pd.Series, y: np.ndarray, seed: int, test_size: int) -> dict[str, np.ndarray]:
    """TF-IDF with ridge (continuous) and L2 logistic (binary), fitted on a train split of the gold set.

    Returns predictions on the held-out test partition, keyed by method, plus its row indices
    under ``"index"``. The logistic probability is reported on the 0-10 scale (``10 * p``), so the
    5.0 threshold is the 0.5 decision rule.
    """
    train, test = train_test_split(np.arange(len(y)), test_size=test_size, random_state=seed)
    vectoriser = TfidfVectorizer(ngram_range=(1, 2), max_features=50_000, sublinear_tf=True, lowercase=True)
    x_train, x_test = vectoriser.fit_transform(texts.iloc[train]), vectoriser.transform(texts.iloc[test])
    ridge = RidgeCV(alphas=np.logspace(-3, 3, 13), cv=5).fit(x_train, y[train])
    logistic = LogisticRegressionCV(cv=5, max_iter=2000).fit(x_train, y[train] >= INTENSIVE)
    return {
        "index": test,
        "TF-IDF + Ridge": np.clip(ridge.predict(x_test), 0, 10),
        "TF-IDF + LR": 10 * logistic.predict_proba(x_test)[:, 1],
    }


def score_table(
    gold: pd.DataFrame, methods: dict[str, np.ndarray], reference: str, resamples: int, seed: int
) -> pd.DataFrame:
    """All metrics with BCa 95% intervals, and paired-bootstrap p-values against ``reference``."""
    y = gold.human_score.to_numpy(float)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(y), size=(resamples, len(y)))
    rows = []
    for name, pred in methods.items():
        row: dict[str, object] = {"method": name}
        for metric, fn in METRICS.items():
            row[metric] = fn(y, pred)
            ci = stats.bootstrap(
                (y, pred), fn, paired=True, vectorized=False, n_resamples=resamples, method="BCa", random_state=seed
            ).confidence_interval
            row[f"{metric}_ci"] = f"({ci.low:.3f}, {ci.high:.3f})"
            if name != reference:
                ref = methods[reference]
                diffs = np.array([fn(y[d], ref[d]) - fn(y[d], pred[d]) for d in draws])
                row[f"{metric}_p"] = float(min(1.0, 2 * min(np.mean(diffs <= 0), np.mean(diffs >= 0))))
        row["ece"], row["mce"] = ece(pred, y)
        rows.append(row)
    return pd.DataFrame(rows)


def strata_table(gold: pd.DataFrame, methods: dict[str, np.ndarray]) -> pd.DataFrame:
    """Pearson correlation by posting length, language and economy group (Table 4 layout)."""
    groups = {
        "length": pd.cut(
            gold.tokens, [-1, 99, 500, np.inf], labels=["short (<100)", "medium (100-500)", "long (>500)"]
        ),
        "language": np.where(gold.language.str.startswith("en"), "English", "non-English"),
        "economy": gold.economy,
    }
    rows = []
    for dimension, labels in groups.items():
        for stratum, idx in gold.groupby(np.asarray(labels), observed=True).groups.items():
            sub = gold.index.get_indexer(idx)
            row = {"dimension": dimension, "stratum": stratum, "n": len(sub)}
            for name, pred in methods.items():
                ok = len(sub) > 2 and np.std(pred[sub]) > 0
                row[name] = METRICS["pearson"](gold.human_score.to_numpy(float)[sub], pred[sub]) if ok else np.nan
            rows.append(row)
    return pd.DataFrame(rows)
