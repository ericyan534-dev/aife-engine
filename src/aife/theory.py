"""Quality-ladder growth model with AI: the numerical simulation of the owner's MATLAB code
(``simulate_ai_model.m`` and ``equilibrium_conditions.m``), ported line for line.

Labour splits between routine production L_R and R&D L_RD = L_total - L_R. AI raises R&D
productivity chi(theta) = chi_0 (1 + gamma theta) and displaces routine labour, whose effective
input is (1 - theta) L_R. Households allocate labour with unit elasticity to relative wages,
L_RD / L_R = mu chi(theta) / (1 - theta), which gives growth g = mu chi(theta) L_RD and the
creative-destruction rate delta = chi(theta) L_RD.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import brentq


@dataclass(frozen=True)
class Params:
    l_total: float = 1.0
    mu: float = 0.2
    chi_0: float = 0.1
    gamma: float = 2.0

    def chi(self, theta: np.ndarray | float) -> np.ndarray | float:
        return self.chi_0 * (1 + self.gamma * theta)


THETA = np.round(np.arange(0, 0.9001, 0.01), 2)


def equilibrium(l_rd: float, p: Params, theta: float) -> float:
    """``equilibrium_conditions.m``: zero when relative labour equals relative wages."""
    if l_rd <= 0 or l_rd >= p.l_total:
        return 1e9
    return float(l_rd / (p.l_total - l_rd) - p.mu * p.chi(theta) / (1 - theta))


def closed_form(p: Params, theta: np.ndarray) -> np.ndarray:
    """L_RD = L_total r / (1 + r) with r = mu chi(theta) / (1 - theta)."""
    r = p.mu * p.chi(theta) / (1 - theta)
    return np.asarray(p.l_total * r / (1 + r))


def simulate(p: Params = Params(), theta: np.ndarray = THETA) -> pd.DataFrame:
    """Solve the equilibrium on the theta grid with a bracketing root finder, as ``fzero`` does."""
    eps = 1e-9
    l_rd = np.array([brentq(equilibrium, eps, p.l_total - eps, args=(p, t), xtol=1e-15) for t in theta])
    chi = np.asarray(p.chi(theta))
    return pd.DataFrame(
        {
            "theta": theta,
            "L_R": p.l_total - l_rd,
            "L_RD": l_rd,
            "growth_rate": p.mu * chi * l_rd,
            "creative_destruction": chi * l_rd,
        }
    )


def figure(results: pd.DataFrame, p: Params, path: Path) -> None:
    """The four panels of the MATLAB figure."""
    fig, ax = plt.subplots(2, 2, figsize=(11, 8.5))
    t = results.theta
    ax[0, 0].plot(t, results.L_R, "r-", label="Routine labor ($L_R$)")
    ax[0, 0].plot(t, results.L_RD, "b--", label="R&D labor ($L_{RD}$)")
    ax[0, 0].set(title="A. Labor Reallocation", ylabel="Labor allocation (share of total)", ylim=(0, 1.05))
    ax[0, 1].plot(t, (1 - t) * results.L_R, "r-", label="Effective routine labor ($L_R^{eff}$)")
    ax[0, 1].set(title="B. Substitution vs. Complementarity", ylabel="Effective routine labor", ylim=(0, 1))
    right = ax[0, 1].twinx()
    right.plot(t, p.chi(t), "b--", label=r"R&D productivity ($\chi(\theta)$)")
    right.set_ylabel("R&D productivity")
    ax[1, 0].plot(t, results.growth_rate * 100, "k-")
    ax[1, 0].set(title="C. Long-Run Growth Rate", ylabel="Annual growth rate (%)")
    ax[1, 1].plot(t, results.creative_destruction, "m-")
    ax[1, 1].set(title="D. Creative Destruction Rate", ylabel="Rate")
    for a in ax.flat:
        a.set(xlabel=r"AI penetration ($\theta$)", xlim=(0, 0.9))
        a.grid(True)
    ax[0, 0].legend(loc="best")
    ax[0, 1].legend(handles=[*ax[0, 1].lines, *right.lines], loc="best")
    fig.suptitle("Impact of AI Penetration on the Economy: Numerical Simulation", fontsize=16, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def sensitivity(gammas: tuple[float, ...], path: Path) -> pd.DataFrame:
    """Growth rate against theta for several values of gamma."""
    fig, ax = plt.subplots(figsize=(6, 4))
    rows = []
    for g in gammas:
        r = simulate(Params(gamma=g))
        ax.plot(r.theta, 100 * r.growth_rate, label=rf"$\gamma$ = {g:g}")
        rows.append(r.assign(gamma=g))
    ax.set(xlabel=r"AI penetration ($\theta$)", ylabel="Annual growth rate (%)", xlim=(0, 0.9))
    ax.legend()
    ax.grid(True)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return pd.concat(rows, ignore_index=True)
