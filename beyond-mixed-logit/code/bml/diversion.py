"""Deletion diversion ratios for a representative consumer (Table 6, Appendix tables).

Persistent tastes are held fixed, so departures from IIA come only from the
3-factor transitory-error structure. Mean utilities are calibrated to the
published market shares using common random numbers.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .common import (
    FAMILIES, PRODUCTS, calibrate_utilities, choice_shares, load_model, period_error_transform,
    period_structure, primitive_errors, published_shares_and_prices, sobol_uniforms, write_numbers,
)


def period_error_draws(model: dict, family: str, power: int, seeds) -> np.ndarray:
    """Transitory errors from the 3-factor model: len(seeds) scrambles x 2^power draws."""
    _, _, S = period_structure(model, 3)
    transform = period_error_transform(family, S)
    return np.vstack([
        (primitive_errors(family, sobol_uniforms(11, power, seed)) @ transform.T).astype(np.float32)
        for seed in seeds
    ])


def diversion_ratios(model: dict, family: str, target: np.ndarray, power: int, seeds):
    """Return (diversion, diversion / IIA benchmark), indexed [removed, receiving]."""
    shocks = period_error_draws(model, family, power, seeds)
    pilot = shocks[:min(len(shocks), 4 * 2 ** 16)]
    v, _ = calibrate_utilities(target, pilot, step=.20, tol=1e-5, max_iter=100)
    v, shares = calibrate_utilities(target, shocks, start=v, step=.10, tol=2.5e-5, max_iter=20)

    diversion = np.full((11, 11), np.nan)
    for k in range(11):
        removed = v.copy()
        removed[k] = -np.inf
        after = choice_shares(removed, shocks)
        others = np.arange(11) != k
        diversion[k, others] = (after[others] - shares[others]) / shares[k]
    iia = shares[None, :] / (1.0 - shares[:, None])
    return diversion, diversion / iia


def run(results_root: Path, shares_csv: Path, output: Path, power: int, seeds) -> None:
    output.mkdir(parents=True, exist_ok=True)
    target, _ = published_shares_and_prices(shares_csv)
    ratios = {}
    numbers = []
    off_diagonal = ~np.eye(11, dtype=bool)
    for family, label in FAMILIES.items():
        model = load_model(results_root, family, 3)
        diversion, ratio = diversion_ratios(model, family, target, power, seeds)
        ratios[family] = ratio
        for name, matrix in (("diversion", diversion), ("ratio", ratio)):
            pd.DataFrame(matrix, index=PRODUCTS, columns=PRODUCTS).to_csv(
                output / f"diversion_{name}_{family}.csv")
        values = ratio[off_diagonal]
        numbers.append((f"{label}: directional ratios below 0.5 or above 2",
                        int(np.sum((values < .5) | (values > 2.0))), "Out of 110 directional ratios"))

    probit, gumbel = ratios["probit"], ratios["gumbel-large"]
    tri = np.triu_indices(11, 1)
    pair_p = (probit[tri] + probit.T[tri]) / 2
    pair_g = (gumbel[tri] + gumbel.T[tri]) / 2
    numbers += [
        ("Gumbel vs Probit diversion-ratio Pearson correlation (pair averages)",
         np.corrcoef(pair_p, pair_g)[0, 1], "55 product pairs, averaging the two directions"),
        ("Gumbel vs Probit diversion-ratio Spearman correlation (pair averages)",
         spearmanr(pair_p, pair_g).correlation, "55 product pairs, averaging the two directions"),
        ("Gumbel vs Probit diversion-ratio Pearson correlation (directional)",
         np.corrcoef(probit[off_diagonal], gumbel[off_diagonal])[0, 1], "110 directional ratios"),
        ("Gumbel vs Probit diversion-ratio Spearman correlation (directional)",
         spearmanr(probit[off_diagonal], gumbel[off_diagonal]).correlation, "110 directional ratios"),
    ]
    write_numbers(numbers, output / "numbers_diversion.csv")
