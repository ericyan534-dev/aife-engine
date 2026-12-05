"""Predictive early warning (section 6): semantic leading indicators, AR(2), XGBoost and a Temporal
Fusion Transformer with the causal-consistency penalty, conformal intervals and the backtest."""

from __future__ import annotations

import copy
import math
import warnings
from dataclasses import dataclass, replace

# isort: off
# XGBoost's OpenMP runtime must load before PyTorch's: on macOS the reverse order crashes.
from xgboost import XGBRegressor
import torch

# isort: on
import numpy as np
import pandas as pd
import pyfixest as pf
from scipy import stats
from torch import nn
from torch.nn import functional as F

QUANTILES = (0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95)
HORIZONS = (1, 2, 3)
SLIS = ("velocity", "dispersion", "distance")
STATIC = ("country", "naics", "size")


@dataclass(frozen=True)
class ForecastConfig:
    hidden: int = 128
    heads: int = 4
    dropout: float = 0.1
    lr: float = 1e-3
    batch_size: int = 256
    epochs: int = 100
    patience: int = 10
    lookback: int = 4
    weight_decay: float = 1e-4
    gamma: float = 0.1
    pca_k: int = 64
    decay: float = 0.3
    trees: int = 500
    seed: int = 0


# --- Semantic leading indicators, equations (11)-(14) -------------------------------------------


def slis(postings: pd.DataFrame, embeddings: np.ndarray, k: int) -> pd.DataFrame:
    """Firm-year velocity, dispersion and frontier distance from posting embeddings.

    ``postings`` holds firm, year, naics and score (0-10) in the row order of ``embeddings``.
    The frontier is the set of postings scored 8 or more in the same sector and year.
    """
    keys = postings[["firm", "year", "naics"]].reset_index(drop=True)
    centroid = pd.DataFrame(embeddings).groupby([keys.firm, keys.year, keys.naics]).mean()
    rows = []
    for (naics, year), idx in keys[postings.score.to_numpy() >= 8].groupby(["naics", "year"]).groups.items():
        frontier = embeddings[np.asarray(idx)]
        mu = frontier.mean(0)
        firms = centroid.xs((year, naics), level=("year", "naics"))
        e = firms.to_numpy()
        cos = e @ mu / (np.linalg.norm(e, axis=1) * np.linalg.norm(mu) + 1e-12)
        dims = min(k, len(frontier) - 1)
        if dims > 0:
            _, sv, vt = np.linalg.svd(frontier - mu, full_matrices=False)
            var = sv[:dims] ** 2 / (len(frontier) - 1)
            distance = np.sqrt((((e - mu) @ vt[:dims].T) ** 2 / np.maximum(var, 1e-12)).sum(1))
        else:
            distance = np.full(len(e), np.nan)
        rows.append(pd.DataFrame({"firm": firms.index, "year": year, "cos": cos, "distance": distance}))
    empty = pd.DataFrame({"firm": [], "year": [], "cos": [], "distance": []})
    out = pd.concat([empty, *rows]).astype({"firm": str, "year": int}).sort_values(["firm", "year"])
    prev = out.groupby("firm").shift()
    out["velocity"] = np.where(prev.year == out.year - 1, out.cos - prev.cos, np.nan)
    spread = (embeddings - centroid.loc[pd.MultiIndex.from_frame(keys)].to_numpy()) ** 2
    dispersion = pd.Series(spread.sum(1)).groupby([keys.firm, keys.year]).mean().rename("dispersion")
    return out.merge(dispersion.reset_index(), on=["firm", "year"], how="right").drop(columns="cos")


def granger(panel: pd.DataFrame) -> pd.DataFrame:
    """Table 13: AIFE(t+1) on AIFE(t), AIFE(t-1) and one lagged SLI, firm and year FE."""
    df = panel.assign(target=panel.groupby("firm").aife.shift(-1)).dropna(subset=["target", "aife_lag1"])
    rows = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for sli in SLIS:
            sub = df.dropna(subset=[sli])
            if sub.firm.duplicated(keep=False).sum() < 10:
                continue
            base = pf.feols("target ~ aife + aife_lag1 | firm + year", data=sub, vcov={"CRV1": "firm"})
            fit = pf.feols(f"target ~ aife + aife_lag1 + {sli} | firm + year", data=sub, vcov={"CRV1": "firm"})
            rows.append(
                {
                    "sli": sli,
                    "coef": fit.coef()[sli],
                    "se": fit.se()[sli],
                    "p": fit.pvalue()[sli],
                    "delta_r2": fit._r2_within - base._r2_within,
                    "n": fit._N,
                }
            )
    return pd.DataFrame(rows)


# --- Supervised rows ------------------------------------------------------------------------------


def prepare(panel: pd.DataFrame) -> pd.DataFrame:
    """Add industry momentum, size tercile and the three targets AIFE(t+h)."""
    df = panel.sort_values(["firm", "year"]).copy()
    sector = df.groupby(["naics", "year"]).aife.mean().rename("sector_mean").reset_index()
    sector["momentum"] = sector.groupby("naics").sector_mean.diff()
    df = df.merge(sector[["naics", "year", "momentum"]], on=["naics", "year"], how="left")
    df["size"] = df.groupby("year").n_postings.transform(lambda s: 3 * (s.rank(method="first") - 1) // len(s))
    for h in HORIZONS:
        ahead = df[["firm", "year", "aife"]].assign(year=df.year - h).rename(columns={"aife": f"y{h}"})
        df = df.merge(ahead, on=["firm", "year"], how="left")
    return df


def features(df: pd.DataFrame, use_sli: bool) -> list[str]:
    base = [c for c in ("aife", "aife_lag1", "z", "momentum", "log_postings", "log_age") if c in df]
    return base + (list(SLIS) if use_sli else [])


def windows(first_test: int, count: int = 4) -> list[tuple[int, int, int, int]]:
    """Expanding windows (train end, validation, calibration, test), e.g. (2018, 2019, 2020, 2021)."""
    return [(t - 3, t - 2, t - 1, t) for t in range(first_test, first_test + count)]


def ar2(train: pd.DataFrame, rows: pd.DataFrame, h: int) -> np.ndarray:
    """AR(2) with firm fixed effects. A firm's first year reuses AIFE(t) as its lag; firms unseen in
    training get the mean fixed effect, and a window too short for within-firm variation is pooled."""
    data = train.dropna(subset=[f"y{h}"]).assign(aife_lag1=lambda d: d.aife_lag1.fillna(d.aife))
    rows = rows.assign(aife_lag1=rows.aife_lag1.fillna(rows.aife))
    within = data.firm.duplicated(keep=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if within.sum() > 10:
            fit = pf.feols(f"y{h} ~ aife + aife_lag1 | firm", data=data[within])
            effects = fit.fixef().set_index("level").coefficient
            alpha = rows.firm.map(effects).fillna(effects.mean())
        else:
            fit = pf.feols(f"y{h} ~ aife + aife_lag1", data=data)
            alpha = pd.Series(fit.coef()["Intercept"], index=rows.index)
    phi = fit.coef()
    return np.asarray(alpha + phi.get("aife", 0.0) * rows.aife + phi.get("aife_lag1", 0.0) * rows.aife_lag1)


def xgb(
    train: pd.DataFrame, val: pd.DataFrame, rows: pd.DataFrame, h: int, cols: list[str], config: ForecastConfig
) -> np.ndarray:
    """Appendix R, Table R3: one gradient-boosted model per horizon."""

    def x(d: pd.DataFrame) -> pd.DataFrame:
        return pd.get_dummies(d[[*cols, "naics", "size"]].astype({"naics": "category", "size": "category"}))

    tr, va = train.dropna(subset=[f"y{h}"]), val.dropna(subset=[f"y{h}"])
    model = XGBRegressor(
        n_estimators=config.trees,
        max_depth=6,
        learning_rate=0.05,
        min_child_weight=10,
        colsample_bytree=0.8,
        subsample=0.8,
        reg_lambda=1.0,
        early_stopping_rounds=20,
        random_state=config.seed,
    )
    cols_x = x(tr).columns
    model.fit(x(tr), tr[f"y{h}"], eval_set=[(x(va).reindex(columns=cols_x, fill_value=0), va[f"y{h}"])], verbose=False)
    return np.asarray(model.predict(x(rows).reindex(columns=cols_x, fill_value=0)))


# --- Temporal Fusion Transformer ------------------------------------------------------------------


class GRN(nn.Module):
    """Gated residual network with an optional static context."""

    def __init__(self, d_in: int, d: int, d_out: int | None = None, d_ctx: int = 0, dropout: float = 0.1) -> None:
        super().__init__()
        d_out = d_out or d
        self.skip = nn.Linear(d_in, d_out) if d_in != d_out else nn.Identity()
        self.fc1, self.fc2 = nn.Linear(d_in + d_ctx, d), nn.Linear(d, d)
        self.gate, self.norm, self.drop = nn.Linear(d, 2 * d_out), nn.LayerNorm(d_out), nn.Dropout(dropout)

    def forward(self, a: torch.Tensor, c: torch.Tensor | None = None) -> torch.Tensor:
        x = a
        if c is not None:
            x = torch.cat([a, c[:, None].expand(-1, a.shape[1], -1) if a.dim() == 3 else c], -1)
        out: torch.Tensor = self.norm(self.skip(a) + F.glu(self.gate(self.drop(self.fc2(F.elu(self.fc1(x)))))))
        return out


class VSN(nn.Module):
    """Variable selection network over ``n`` already-embedded variables."""

    def __init__(self, n: int, d: int, d_ctx: int, dropout: float) -> None:
        super().__init__()
        self.weights = GRN(n * d, d, n, d_ctx, dropout)
        self.grns = nn.ModuleList(GRN(d, d, dropout=dropout) for _ in range(n))

    def forward(self, inputs: list[torch.Tensor], c: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor]:
        w = torch.softmax(self.weights(torch.cat(inputs, -1), c), -1)
        v = torch.stack([g(x) for g, x in zip(self.grns, inputs, strict=True)], -1)
        return (v * w.unsqueeze(-2)).sum(-1), w


class TFT(nn.Module):
    """Static encoders, variable selection, LSTM encoder-decoder, static enrichment, interpretable
    multi-head attention and quantile outputs (Lim et al., 2021), sized per Appendix R."""

    def __init__(self, n_cont: int, cardinalities: list[int], config: ForecastConfig) -> None:
        super().__init__()
        d, p = config.hidden, config.dropout
        self.cont = nn.ModuleList(nn.Linear(1, d) for _ in range(n_cont + 1))  # + known time index
        self.known = nn.Linear(1, d)
        self.embed = nn.ModuleList(nn.Embedding(c, d) for c in cardinalities)
        self.static = VSN(len(cardinalities), d, 0, p)
        self.contexts = nn.ModuleList(GRN(d, d, dropout=p) for _ in range(4))
        self.enc_vsn, self.dec_vsn = VSN(n_cont + 1, d, d, p), VSN(1, d, d, p)
        self.encoder, self.decoder = nn.LSTM(d, d, batch_first=True), nn.LSTM(d, d, batch_first=True)
        self.lstm_gate, self.lstm_norm = nn.Linear(d, 2 * d), nn.LayerNorm(d)
        self.enrich = GRN(d, d, d_ctx=d, dropout=p)
        self.heads, self.dk = config.heads, d // config.heads
        self.q, self.k = nn.Linear(d, d), nn.Linear(d, d)
        self.v, self.o = nn.Linear(d, self.dk), nn.Linear(self.dk, d)
        self.att_gate, self.att_norm = nn.Linear(d, 2 * d), nn.LayerNorm(d)
        self.ff = GRN(d, d, dropout=p)
        self.out_gate, self.out_norm = nn.Linear(d, 2 * d), nn.LayerNorm(d)
        self.head = nn.Linear(d, len(QUANTILES))

    def forward(
        self, past: torch.Tensor, mask: torch.Tensor, future: torch.Tensor, static: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        s, _ = self.static([e(static[:, i]) for i, e in enumerate(self.embed)], None)
        c_sel, c_enr, c_h, c_c = (g(s) for g in self.contexts)
        enc, weights = self.enc_vsn([p(past[..., i : i + 1]) for i, p in enumerate(self.cont)], c_sel)
        dec, _ = self.dec_vsn([self.known(future)], c_sel)
        h_enc, state = self.encoder(enc, (c_h[None].contiguous(), c_c[None].contiguous()))
        h_dec, _ = self.decoder(dec, state)
        inputs = torch.cat([enc, dec], 1)
        x = self.lstm_norm(inputs + F.glu(self.lstm_gate(torch.cat([h_enc, h_dec], 1))))
        e = self.enrich(x, c_enr)
        b, t, _ = e.shape
        q = self.q(e).view(b, t, self.heads, self.dk).transpose(1, 2)
        k = self.k(e).view(b, t, self.heads, self.dk).transpose(1, 2)
        allowed = torch.ones(t, t, dtype=torch.bool, device=e.device).tril()[None, None]
        allowed = allowed & torch.cat([mask, torch.ones_like(future[..., 0], dtype=torch.bool)], 1)[:, None, None]
        scores = (q @ k.transpose(-1, -2) / math.sqrt(self.dk)).masked_fill(~allowed, -1e9)
        attention = torch.softmax(scores, -1)
        a = self.o((attention @ self.v(e)[:, None]).mean(1))
        y = self.ff(self.att_norm(e + F.glu(self.att_gate(a))))
        y = self.out_norm(x + F.glu(self.out_gate(y)))
        return self.head(y[:, past.shape[1] :]), weights, attention.mean(1)


def pinball(pred: torch.Tensor, y: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    q = torch.tensor(QUANTILES, device=pred.device)
    diff = y[..., None] - pred
    return (torch.maximum(q * diff, (q - 1) * diff) * valid[..., None]).sum() / (valid.sum() * len(QUANTILES))


def causal_penalty(
    median: torch.Tensor, current: torch.Tensor, valid: torch.Tensor, beta: float, bound: torch.Tensor
) -> torch.Tensor:
    """Equation (15): squared hinge on implied displacement beyond the dose-response bound."""
    implied = beta * (median - current[:, None])
    return ((torch.relu(implied.abs() - bound) ** 2) * valid).sum() / valid.sum().clamp(min=1)


def _tensors(
    df: pd.DataFrame,
    cols: list[str],
    lookback: int,
    scale: tuple[pd.Series, pd.Series],
    codes: dict[str, dict[object, int]],
) -> dict[str, torch.Tensor]:
    """Encoder sequences of the last ``lookback`` years (zero-filled and masked when absent)."""
    mean, std = scale
    table = df.set_index(["firm", "year"])
    norm = ((table[cols] - mean) / std).fillna(0.0)
    years = (df.year.to_numpy(float) - 2015) / 10
    past, mask = [], []
    for lag in range(lookback - 1, -1, -1):
        idx = pd.MultiIndex.from_arrays([df.firm, df.year - lag])
        past.append(np.column_stack([norm.reindex(idx).fillna(0).to_numpy(), years - lag / 10]))
        mask.append(idx.isin(table.index))
    return {
        "past": torch.tensor(np.stack(past, 1), dtype=torch.float32),
        "mask": torch.tensor(np.stack(mask, 1)),
        "future": torch.tensor(np.stack([years + h / 10 for h in HORIZONS], 1)[..., None], dtype=torch.float32),
        "static": torch.tensor(np.column_stack([df[c].map(codes[c]).fillna(0).to_numpy(int) for c in STATIC])),
        "current": torch.tensor(df.aife.to_numpy(float), dtype=torch.float32),
        "y": torch.tensor(df[[f"y{h}" for h in HORIZONS]].fillna(0).to_numpy(float), dtype=torch.float32),
        "valid": torch.tensor(df[[f"y{h}" for h in HORIZONS]].notna().to_numpy(), dtype=torch.float32),
    }


def tft(
    train: pd.DataFrame,
    val: pd.DataFrame,
    rows: pd.DataFrame,
    cols: list[str],
    config: ForecastConfig,
    beta: float,
    bound: list[float],
) -> np.ndarray:
    """Train with equation (16), early stopping on validation quantile loss; return (n, H, Q) quantiles."""
    torch.manual_seed(config.seed)
    history = pd.concat([train, val, rows]).drop_duplicates(["firm", "year"])
    scale = (train[cols].mean(), train[cols].std().replace(0, 1).fillna(1))
    codes = {c: {v: i + 1 for i, v in enumerate(sorted(train[c].astype(str).unique()))} for c in STATIC}
    history = history.astype(dict.fromkeys(STATIC, str))

    def data(d: pd.DataFrame) -> dict[str, torch.Tensor]:
        full = _tensors(history, cols, config.lookback, scale, codes)
        pick = pd.MultiIndex.from_frame(history[["firm", "year"]]).get_indexer(
            pd.MultiIndex.from_frame(d[["firm", "year"]])
        )
        return {k: v[pick] for k, v in full.items()}

    tr, va, te = data(train), data(val), data(rows)
    model = TFT(len(cols), [len(codes[c]) + 1 for c in STATIC], config)
    optimiser = torch.optim.Adam(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, config.epochs)
    limit = torch.tensor(bound, dtype=torch.float32)
    median = QUANTILES.index(0.5)

    def objective(b: dict[str, torch.Tensor]) -> torch.Tensor:
        pred = model(b["past"], b["mask"], b["future"], b["static"])[0]
        penalty = causal_penalty(pred[..., median], b["current"], b["valid"], beta, limit)
        return pinball(pred, b["y"], b["valid"]) + config.gamma * penalty

    best, best_state, stale = float("inf"), copy.deepcopy(model.state_dict()), 0
    for _ in range(config.epochs):
        model.train()
        for idx in torch.randperm(len(tr["y"])).split(config.batch_size):
            optimiser.zero_grad()
            objective({k: v[idx] for k, v in tr.items()}).backward()
            optimiser.step()
        schedule.step()
        model.eval()
        with torch.no_grad():
            loss = pinball(model(va["past"], va["mask"], va["future"], va["static"])[0], va["y"], va["valid"]).item()
        if loss < best:
            best, best_state, stale = loss, copy.deepcopy(model.state_dict()), 0
        elif (stale := stale + 1) >= config.patience:
            break
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        return np.asarray(model(te["past"], te["mask"], te["future"], te["static"])[0].numpy())


# --- Conformal prediction and evaluation ---------------------------------------------------------


def conformal_radius(scores: np.ndarray, alpha: float, weights: np.ndarray | None = None) -> float:
    """Split conformal radius; with weights (equation 17), the weighted quantile in which the test
    point carries weight exp(0) = 1 at infinity."""
    if weights is None:
        rank = math.ceil((1 - alpha) * (len(scores) + 1))
        return float(np.sort(scores)[rank - 1]) if rank <= len(scores) else math.inf
    order = np.argsort(scores)
    p = weights[order] / (weights.sum() + 1.0)
    above = np.nonzero(np.cumsum(p) >= 1 - alpha)[0]
    return float(scores[order][above[0]]) if len(above) else math.inf


def winkler(y: np.ndarray, lo: np.ndarray, hi: np.ndarray, alpha: float) -> float:
    return float(np.mean((hi - lo) + 2 / alpha * ((lo - y) * (y < lo) + (y - hi) * (y > hi))))


def diebold_mariano(e1: np.ndarray, e2: np.ndarray) -> float:
    """Two-sided p-value for equal mean absolute error (positive statistic: model 1 worse)."""
    d = np.abs(e1) - np.abs(e2)
    return float(2 * stats.norm.sf(abs(d.mean() / (d.std(ddof=1) / np.sqrt(len(d))))))


def _targets(df: pd.DataFrame, first: int, last: int) -> pd.DataFrame:
    """Blank every target dated outside [first, last] and drop rows left without a target."""
    out = df.copy()
    for h in HORIZONS:
        out.loc[~(out.year + h).between(first, last), f"y{h}"] = np.nan
    return out.dropna(subset=[f"y{h}" for h in HORIZONS], how="all")


def backtest(
    panel: pd.DataFrame, config: ForecastConfig, beta: float, bound: list[float], first_test: int, n_windows: int = 4
) -> pd.DataFrame:
    """Section 6.5: every model, horizon and window; conformal radii from the calibration year."""
    df = prepare(panel)
    out = []
    for window, (train_end, val_year, cal_year, test_year) in enumerate(windows(first_test, n_windows), 1):
        train, val = _targets(df, 0, train_end), _targets(df, val_year, val_year)
        rows = df[df.year.between(cal_year - 3, test_year - 1)]
        preds = {f"AR(2) h{h}": ar2(train, rows, h) for h in HORIZONS}
        for name, use_sli in (("XGBoost", False), ("XGBoost + SLI", True)):
            cols = features(df, use_sli)
            preds |= {f"{name} h{h}": xgb(train, val, rows, h, cols, config) for h in HORIZONS}
        native: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for name, use_sli, gamma in (("TFT (no SLI)", False, 0.0), ("Full model", True, config.gamma)):
            q = tft(train, val, rows, features(df, use_sli), replace(config, gamma=gamma), beta, bound)
            for i, h in enumerate(HORIZONS):
                preds[f"{name} h{h}"] = q[:, i, QUANTILES.index(0.5)]
                native[f"{name} h{h}"] = (q[:, i, QUANTILES.index(0.05)], q[:, i, QUANTILES.index(0.95)])
        for key, pred in preds.items():
            model, horizon = key.rsplit(" h", 1)
            frame = rows[["firm", "year", "aife"]].assign(
                window=window, model=model, h=int(horizon), y=rows[f"y{horizon}"].to_numpy(), pred=pred
            )
            frame["target_year"] = frame.year + int(horizon)
            if key in native:
                frame["native_lo"], frame["native_hi"] = native[key]
            out.append(frame[frame.target_year.isin([cal_year, test_year]) & frame.y.notna()])
    result = pd.concat(out, ignore_index=True)
    result["split"] = np.where(result.target_year == result.window + first_test - 1, "test", "calibration")
    return result


def with_radii(result: pd.DataFrame, decay: float, alphas: tuple[float, ...] = (0.10, 0.05)) -> pd.DataFrame:
    """Test rows with the weighted conformal radius of their model, horizon and window (eq. 17)."""
    tests = []
    for _, w in result.groupby(["model", "h", "window"]):
        cal, test = w[w.split == "calibration"], w[w.split == "test"]
        if cal.empty or test.empty:
            continue
        scores = np.abs(cal.y - cal.pred).to_numpy()
        weights = np.exp(-decay * np.abs(cal.target_year - test.target_year.iloc[0]).to_numpy())
        tests.append(test.assign(**{f"r{a}": conformal_radius(scores, a, weights) for a in alphas}))
    return pd.concat(tests, ignore_index=True)


def summarise(result: pd.DataFrame, decay: float, alphas: tuple[float, ...] = (0.10, 0.05)) -> pd.DataFrame:
    """Tables 14-16: point accuracy; coverage, width and Winkler score of the conformal intervals
    (and the TFT's own 90% quantile interval); Diebold-Mariano p-values against the full model."""
    tested = with_radii(result, decay, alphas)
    errors = {
        key: (g.y - g.pred).set_axis(pd.MultiIndex.from_frame(g[["window", "firm", "year"]]))
        for key, g in tested.groupby(["model", "h"])
    }
    rows = []
    for (model, h), test in tested.groupby(["model", "h"]):
        err = errors[model, h]
        row: dict[str, object] = {
            "model": model,
            "h": h,
            "n": len(test),
            "mae": err.abs().mean(),
            "rmse": np.sqrt((err**2).mean()),
            "r2": 1 - (err**2).sum() / ((test.y - test.y.mean()) ** 2).sum(),
        }
        for a in alphas:
            lo, hi = test.pred - test[f"r{a}"], test.pred + test[f"r{a}"]
            row |= {
                f"cov{int(100 * (1 - a))}": ((test.y >= lo) & (test.y <= hi)).mean(),
                f"width{int(100 * (1 - a))}": (hi - lo).mean(),
                f"winkler{int(100 * (1 - a))}": winkler(test.y.to_numpy(), lo.to_numpy(), hi.to_numpy(), a),
            }
        if "native_lo" in test and test.native_lo.notna().any():
            row["native_cov90"] = ((test.y >= test.native_lo) & (test.y <= test.native_hi)).mean()
        if model != "Full model" and ("Full model", h) in errors:
            mine, full = err.align(errors["Full model", h], join="inner")
            row["dm_p_vs_full"] = diebold_mariano(mine.to_numpy(), full.to_numpy())
        rows.append(row)
    return pd.DataFrame(rows)


def early_warnings(result: pd.DataFrame, decay: float, beta: float, alpha: float = 0.10) -> pd.DataFrame:
    """Section 6.6: the full model's latest test-year forecasts with 1 - alpha conformal intervals,
    mapped through beta_IV into routine-share displacement intervals (equations 10 and 18)."""
    test = with_radii(result[result.model == "Full model"], decay, (alpha,))
    test = test[test.window == test.window.max()].copy()
    test["lo"], test["hi"] = test.pred - test[f"r{alpha}"], test.pred + test[f"r{alpha}"]
    test["displacement"] = beta * (test.pred - test.aife)
    test["displacement_lo"], test["displacement_hi"] = displacement(
        test.aife.to_numpy(), test.lo.to_numpy(), test.hi.to_numpy(), beta
    )
    return test[
        [
            "firm",
            "year",
            "h",
            "target_year",
            "aife",
            "pred",
            "lo",
            "hi",
            "displacement",
            "displacement_lo",
            "displacement_hi",
        ]
    ]


def displacement(current: np.ndarray, lo: np.ndarray, hi: np.ndarray, beta: float) -> tuple[np.ndarray, np.ndarray]:
    """Equation (18): the conformal set for AIFE(t+h) mapped through beta_IV."""
    ends = np.stack([beta * (lo - current), beta * (hi - current)])
    return ends.min(0), ends.max(0)
