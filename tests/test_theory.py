from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from aife import theory

DATA = Path(__file__).parent / "data"


def test_matches_matlab_output_row_by_row() -> None:
    matlab = pd.read_csv(DATA / "matlab_simulation_results.csv")
    python = theory.simulate()
    assert np.allclose(python[matlab.columns].to_numpy(), matlab.to_numpy(), rtol=0, atol=1e-12)


def test_root_finder_agrees_with_closed_form() -> None:
    for gamma in (1.0, 2.0, 3.0):
        p = theory.Params(gamma=gamma)
        assert np.allclose(theory.simulate(p).L_RD, theory.closed_form(p, theory.THETA), atol=1e-12)


@pytest.mark.parametrize(
    ("gamma", "theta", "column", "value"),
    [
        (2.0, 0.0, "L_R", 0.980392),
        (2.0, 0.0, "growth_rate", 0.000392),
        (2.0, 0.9, "L_RD", 0.358974),
        (2.0, 0.9, "growth_rate", 0.020103),
        (2.0, 0.9, "creative_destruction", 0.100513),
        (1.0, 0.9, "growth_rate", 0.010464),
        (3.0, 0.9, "growth_rate", 0.031471),
    ],
)
def test_closed_form_values(gamma: float, theta: float, column: str, value: float) -> None:
    r = theory.simulate(theory.Params(gamma=gamma)).set_index("theta")
    assert r.loc[theta, column] == pytest.approx(value, abs=5e-7)


def test_figures(tmp_path: Path) -> None:
    r = theory.simulate()
    theory.figure(r, theory.Params(), tmp_path / "panels.png")
    table = theory.sensitivity((1.0, 3.0), tmp_path / "gamma.png")
    assert (tmp_path / "panels.png").stat().st_size > 10_000
    assert len(table) == 2 * len(theory.THETA)
    assert theory.equilibrium(0.0, theory.Params(), 0.5) == 1e9
