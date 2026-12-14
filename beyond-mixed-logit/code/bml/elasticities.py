"""Own-price elasticities and their relation to transitory-error distances (Tables 8 and 9).

For each specification, mean utilities are calibrated to the published shares
with draws that integrate over persistent tastes and transitory errors. Each
elasticity is a symmetric finite difference of the product's own price.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

from .common import (
    FAMILIES, PRODUCTS, calibrate_utilities, choice_shares, exact_distances, load_model, ols,
    parameters, period_error_transform, period_structure, persistent_cholesky, primitive_errors,
    published_shares_and_prices, sobol_uniforms, write_numbers,
)

# name -> (model whose persistent tastes and price coefficient are used,
#          period-error structure); -1 = IID, 3 = three factors.
SPECIFICATIONS = {
    "iid": (-1, -1),
    "factor": (3, 3),
    "controlled": (3, -1),  # 3-factor tastes with IID period errors
}


def integrated_draws(results_root: Path, family: str, taste_model: int, period_model: int,
                     power: int, seeds) -> np.ndarray:
    """Persistent tastes plus transitory errors, len(seeds) x 2^power draws, float32."""
    chol = persistent_cholesky(load_model(results_root, family, taste_model))[:10, :10]
    period = load_model(results_root, family, period_model) if period_model != -1 else None
    transform = period_error_transform(family, period_structure(period, period_model)[2])
    chunks = []
    for seed in seeds:
        u = sobol_uniforms(21, power, seed)
        draws = primitive_errors(family, u[:, 10:]) @ transform.T
        draws[:, 1:] += primitive_errors("probit", u[:, :10]) @ chol.T
        chunks.append(draws.astype(np.float32))
    return np.vstack(chunks)


def own_price_elasticities(results_root: Path, family: str, taste_model: int, period_model: int,
                           target: np.ndarray, prices: np.ndarray, power: int, seeds,
                           price_step: float) -> np.ndarray:
    shocks = integrated_draws(results_root, family, taste_model, period_model, power, seeds)
    pilot = shocks[:min(len(shocks), 4 * 2 ** 17)]
    v, _ = calibrate_utilities(target, pilot, step=.20, tol=8e-6, max_iter=120)
    v, shares = calibrate_utilities(target, shocks, start=v, step=.10, tol=1.5e-5, max_iter=20)

    price_coefficient = parameters(load_model(results_root, family, taste_model))["mean[price]"]
    elasticity = np.empty(11)
    for j in range(11):
        change = np.zeros(11)
        change[j] = price_coefficient * prices[j] * price_step
        up = choice_shares(v + change, shocks)[j]
        down = choice_shares(v - change, shocks)[j]
        elasticity[j] = (up - down) / (2 * price_step * shares[j])
    return elasticity


def distance_indices(D: np.ndarray):
    """Average and nearest-alternative distance of each product, each normalized to mean one."""
    off = ~np.eye(len(D), dtype=bool)
    average = np.array([D[j, off[j]].mean() for j in range(len(D))])
    average /= D[np.triu_indices(len(D), 1)].mean()
    nearest = np.array([D[j, off[j]].min() for j in range(len(D))])
    return average, nearest / nearest.mean()


def distance_regressions(label: str, ratio: np.ndarray, D: np.ndarray) -> list[dict]:
    rows = []
    for measure, x in zip(("Average distance", "Nearest-alternative distance"), distance_indices(D)):
        beta, se, r2 = ols(ratio, x)
        rows.append({"Specification": label, "Distance measure": measure, "Intercept": beta[0],
                     "Distance coefficient": beta[1], "SE coefficient": se[1], "R2": r2})
    return rows


def distance_summary(label: str, S: np.ndarray) -> list[tuple[str, float, str]]:
    """How the 3-factor period-error structure moves pairwise distances away from IID."""
    v = np.diag(S)
    D2 = v[:, None] + v[None, :] - 2 * S
    tri = np.triu_indices(11, 1)
    D = np.sqrt(np.maximum(D2, 0))[tri]
    iid = math.sqrt(2)
    description = "Pairwise exact period-error distances (IID distance is sqrt(2))"
    return [
        (f"{label}: pairs closer than IID", int(np.sum(D < iid - 1e-12)), description),
        (f"{label}: pairs farther than IID", int(np.sum(D > iid + 1e-12)), description),
        (f"{label}: mean pairwise distance", D.mean(), description),
        (f"{label}: mean pairwise squared distance", D2[tri].mean(), description),
        (f"{label}: change in mean squared distance vs IID", D2[tri].mean() - 2, description),
        (f"{label}: marginal-variance contribution", np.mean((v[tri[0]] - 1) + (v[tri[1]] - 1)),
         "Part of the change in mean squared distance due to marginal variances"),
        (f"{label}: covariance contribution", np.mean(-2 * S[tri]),
         "Part of the change in mean squared distance due to covariances"),
    ]


def run(results_root: Path, shares_csv: Path, output: Path, power: int, seeds,
        price_step: float) -> None:
    output.mkdir(parents=True, exist_ok=True)
    target, prices = published_shares_and_prices(shares_csv)

    elasticities = {}
    for family in FAMILIES:
        for name, (taste_model, period_model) in SPECIFICATIONS.items():
            print(f"  elasticities: {family}, {name}", flush=True)
            elasticities[family, name] = own_price_elasticities(
                results_root, family, taste_model, period_model, target, prices, power, seeds,
                price_step)

    comparison = {"Product": PRODUCTS}
    regressions, numbers = [], []
    controlled_above_one = 0
    for family, label in FAMILIES.items():
        iid, factor, controlled = (elasticities[family, k] for k in ("iid", "factor", "controlled"))
        ratio = np.abs(factor) / np.abs(iid)
        comparison.update({f"{label} IID": iid, f"{label} 3-factor": factor,
                           f"{label} ratio": ratio})

        _, _, S = period_structure(load_model(results_root, family, 3), 3)
        D = exact_distances(S)
        regressions += distance_regressions(label, ratio, D)

        controlled_ratio = np.abs(factor) / np.abs(controlled)
        controlled_above_one += int(np.sum(controlled_ratio > 1))
        for row in distance_regressions(label, controlled_ratio, D):
            for field in ("Intercept", "Distance coefficient", "SE coefficient", "R2"):
                numbers.append((f"{label}: controlled ratio on {row['Distance measure'].lower()}, "
                                f"{field}", row[field],
                                "OLS of |3-factor| / |3-factor tastes with IID period errors| "
                                "elasticity ratio on the distance index"))
        numbers += distance_summary(label, S)

    numbers.insert(0, ("Controlled elasticity ratios above one", controlled_above_one,
                       "Out of 22 (11 products x 2 models): |3-factor| / |3-factor tastes "
                       "with IID period errors|"))
    pd.DataFrame(comparison).to_csv(output / "elasticities.csv", index=False)
    pd.DataFrame(regressions).to_csv(output / "distance_regressions.csv", index=False)
    write_numbers(numbers, output / "numbers_elasticities.csv")
