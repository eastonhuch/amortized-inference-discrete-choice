"""Results computed directly from the fitted models (no market simulation).

Writes the inputs to Tables 1, 2, 4, 5, 7, 10, 11 and 12, Figures 1-6, and the
geometry statistics reported in the text.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm, spearmanr

from . import figures
from .common import (
    FAMILIES, LIQUID, PRODUCTS, UNIT_DOSE, column_correlations, load_dense_model, load_model,
    parameters, period_structure, persistent_product_covariance, sobol_uniforms,
    symmetric_sqrt, write_numbers,
)
from .elasticities import distance_indices
from .factors import (
    COUPON_ROW, PRICE_ROW, PROMOTION_ROW, dense_period_factors, overlay_coordinates,
    period_factors, persistent_factors, persistent_mds,
)

COEFFICIENTS = [
    "mean[price]", "mean[coupon]", "mean[promotion]",
    "beta[loyalty: brand-form]", "beta[loyalty: brand]", "beta[loyalty: form]",
]
PERIOD_SPECIFICATIONS = {-1: "IID", 0: "Diagonal", **{q: f"{q} factor" for q in range(1, 8)}}
FIGURE_SUFFIX = {"probit": "a", "gumbel-large": "b"}


def four_product_example(output: Path, seed: int, power: int) -> None:
    """Tables 1 and 2: four products, persistent tastes correlated for (1, 2) and
    transitory errors correlated for (3, 4)."""
    persistent = np.array([[1, .9, 0, 0], [.9, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], float)
    transitory = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, .9], [0, 0, .9, 1]], float)
    z = norm.ppf(sobol_uniforms(12, power, seed))
    taste = z[:, :4] @ symmetric_sqrt(persistent).T
    error_t = z[:, 4:8] @ symmetric_sqrt(transitory).T
    error_next = z[:, 8:12] @ symmetric_sqrt(transitory).T

    choice = np.argmax(taste + error_t, axis=1)
    base = np.bincount(choice, minlength=4) / len(choice)
    rows = []
    for product, closest in ((0, 1), (2, 3)):
        utility = taste + error_t
        utility[:, product] -= 0.5
        shares = np.bincount(np.argmax(utility, axis=1), minlength=4) / len(utility)
        diversion = (shares - base) / (base[product] - shares[product])
        others = [j for j in range(4) if j not in (product, closest)]
        rows.append({
            "Product": product + 1, "Own share after change": shares[product],
            "Closest product": closest + 1, "Closest diversion": diversion[closest],
            "Other products": f"{others[0] + 1}, {others[1] + 1}",
            "Mean other diversion": diversion[others].mean(),
        })
    pd.DataFrame(rows).to_csv(output / "four_product_diversion.csv", index=False)

    next_choice = np.argmax(taste + error_next, axis=1)
    transition = np.array([np.bincount(next_choice[choice == j], minlength=4) / (choice == j).sum()
                           for j in range(4)])
    pd.DataFrame(transition, index=range(1, 5), columns=range(1, 5)).to_csv(
        output / "four_product_transition.csv")


def fit_statistics(results_root: Path, output: Path) -> None:
    """Tables 4 and 5."""
    rows = []
    for q, name in PERIOD_SPECIFICATIONS.items():
        rows.append({"Specification": name, **{
            label: load_model(results_root, family, q)["bic"] for family, label in FAMILIES.items()}})
    rows.append({"Specification": "Dense", **{
        label: load_dense_model(results_root, family)["bic"] for family, label in FAMILIES.items()}})
    pd.DataFrame(rows).to_csv(output / "bic_sequence.csv", index=False)

    preferred = []
    for family, label in FAMILIES.items():
        model = load_model(results_root, family, 3)
        preferred.append({"Specification": f"Correlated {label}", "Factors": 3,
                          "Log likelihood": model["log_likelihood"],
                          "Parameters": model["n_params"], "BIC": model["bic"]})
    pd.DataFrame(preferred).to_csv(output / "preferred_fit.csv", index=False)


def coefficients(results_root: Path, output: Path) -> None:
    """Tables 10 and 12: estimates and standard errors in the IID and 3-factor models."""
    rows = []
    for family, label in FAMILIES.items():
        for q, specification in ((-1, "IID"), (3, "3-factor")):
            model = load_model(results_root, family, q)
            index = {name: i for i, name in enumerate(model["param_names"])}
            covariance = np.asarray(model["covariance"], float)
            for name in COEFFICIENTS:
                i = index[name]
                rows.append({"Family": label, "Specification": specification, "Parameter": name,
                             "Estimate": model["param_values"][i], "SE": np.sqrt(covariance[i, i])})
    pd.DataFrame(rows).to_csv(output / "coefficients.csv", index=False)


def factors_and_figures(results_root: Path, output: Path, figure_dir: Path) -> None:
    """Tables 7 and 11, Figures 1-6, and geometry statistics for the text."""
    figure_dir.mkdir(parents=True, exist_ok=True)
    variance_rows, loading_rows, numbers = [], [], []
    persistent, period, dense = {}, {}, {}

    for family, label in FAMILIES.items():
        model = load_model(results_root, family, 3)
        suffix = FIGURE_SUFFIX[family]

        result = persistent_factors(model)
        mds = persistent_mds(model, family, result["coordinates"])
        persistent[family] = {**mds, "factor_coordinates": result["coordinates"]}
        figures.persistent_factor_map(result["coordinates"], figure_dir / f"Figure1{suffix}.pdf")
        figures.persistent_mds_map(mds["coordinates"], result["coordinates"],
                                   figure_dir / f"Figure2{suffix}.pdf")

        variance_rows.append({"Model": label, **{
            f"{q} factors": share for q, share in enumerate(result["cumulative_variance"], 1)}})
        V, axes = result["V"], result["axes"]
        for name, row in (("Coupon", COUPON_ROW), ("Price", PRICE_ROW), ("Promotion", PROMOTION_ROW)):
            loading_rows.append({"Model": label, "Random coefficient": name,
                                 "Coupon factor": V[row, axes["coupon"]],
                                 "Price factor": V[row, axes["price"]],
                                 "Promotion factor": V[row, axes["promotion"]]})

        period[family] = period_factors(model)
        dense[family] = dense_period_factors(load_dense_model(results_root, family))

        numbers += [
            (f"{label}: persistent MINRES RMS off-diagonal residual", result["minres_rms"],
             "Six-factor MINRES fit to the persistent correlation matrix"),
            (f"{label}: persistent MINRES max abs off-diagonal residual", result["minres_max"],
             "Six-factor MINRES fit to the persistent correlation matrix"),
            (f"{label}: persistent selected-MDS variance share", mds["share"],
             "Share of positive MDS eigenvalues in the dimensions shown in Figure 2"),
            *[(f"{label}: persistent MDS vs factor correlation, axis {j}", c,
               "Figure 2 vs Figure 1 coordinates") for j, c in enumerate(mds["correlations"], 1)],
            (f"{label}: period-error MDS variance share", period[family]["mds_share"],
             "Share of positive MDS eigenvalues in the first three dimensions (Figure 4)"),
            *[(f"{label}: period MDS vs factor correlation, axis {j}", c,
               "Figure 4 vs Figure 3 coordinates")
              for j, c in enumerate(period[family]["mds_correlations"], 1)],
        ]

    limits = figures.axis_limits(
        [r[k] for r in period.values() for k in ("coordinates", "mds")]
        + [r["coordinates"] for r in dense.values()], pad=0.08)
    tri = np.triu_indices(11, 1)
    for family, label in FAMILIES.items():
        suffix = FIGURE_SUFFIX[family]
        figures.period_map(period[family]["coordinates"], figure_dir / f"Figure3{suffix}.pdf", limits)
        figures.period_map(period[family]["mds"], figure_dir / f"Figure4{suffix}.pdf", limits)
        figures.period_map(dense[family]["coordinates"], figure_dir / f"Figure5{suffix}.pdf", limits)

        D_persistent, D_period = persistent[family]["distances"], period[family]["distances"]
        Xr, Xp, similarity, overlay_corr = overlay_coordinates(D_persistent, D_period)
        figures.overlay_map(Xr, Xp, figure_dir / f"Figure6{suffix}.pdf")

        dense_corr = column_correlations(period[family]["coordinates"], dense[family]["coordinates"])
        numbers += [
            (f"{label}: dense period-error leading-3 variance share", dense[family]["share"],
             "Figure 5"),
            *[(f"{label}: dense vs 3-factor period coordinate correlation, axis {j}", c, "Figure 5 vs Figure 3")
              for j, c in enumerate(dense_corr, 1)],
            (f"{label}: dense vs 3-factor period distance correlation",
             np.corrcoef(D_period[tri], dense[family]["distances"][tri])[0, 1],
             "Pearson correlation of the 55 pairwise exact distances"),
            (f"{label}: persistent vs period distance Pearson correlation",
             np.corrcoef(D_persistent[tri], D_period[tri])[0, 1],
             "55 pairwise exact distances (Figure 6)"),
            (f"{label}: persistent vs period distance Spearman correlation",
             spearmanr(D_persistent[tri], D_period[tri]).correlation,
             "55 pairwise exact distances (Figure 6)"),
            (f"{label}: persistent vs period 2D Procrustes similarity", similarity, "Figure 6"),
            *[(f"{label}: persistent vs period aligned MDS correlation, axis {j}", c, "Figure 6")
              for j, c in enumerate(overlay_corr, 1)],
        ]

    for j, axis in enumerate(("Form", "Positioning", "Quality")):
        numbers.append((f"Period factor cross-model correlation: {axis}",
                        np.corrcoef(period["probit"]["coordinates"][:, j],
                                    period["gumbel-large"]["coordinates"][:, j])[0, 1],
                        "Probit vs Gumbel Figure 3 coordinates"))
    numbers += structure_statistics(results_root, persistent, period)

    pd.DataFrame(variance_rows).to_csv(output / "persistent_variance_shares.csv", index=False)
    pd.DataFrame(loading_rows).to_csv(output / "marketing_factor_loadings.csv", index=False)
    write_numbers(numbers, output / "numbers_model.csv")


def structure_statistics(results_root: Path, persistent: dict, period: dict) -> list:
    """Variance, distance and scale comparisons cited in the text."""
    tri = np.triu_indices(11, 1)
    center = np.eye(11) - np.ones((11, 11)) / 11
    numbers = []
    for family, label in FAMILIES.items():
        model = load_model(results_root, family, 3)

        # Marginal period-error variances (probit) or scales (Gumbel).
        S = period_structure(model, 3)[2]
        numbers += [
            (f"{label}: mean period-error variance/scale, unit-dose products",
             np.diag(S)[UNIT_DOSE].mean(), "Diagonal of the 3-factor S (Gumbel) or Sigma (probit)"),
            (f"{label}: mean period-error variance/scale, liquid products",
             np.diag(S)[LIQUID].mean(),
             "Diagonal of the 3-factor S (Gumbel) or Sigma (probit); "
             "includes the base product, normalized to 1"),
        ]

        # Persistent variances after centering the product effects across products.
        centered = np.diag(center @ persistent_product_covariance(model) @ center)
        numbers.append((f"{label}: persistent variance ratio, unit-dose to liquid",
                        centered[UNIT_DOSE].mean() / centered[LIQUID].mean(),
                        "Mean diagonal of the double-centered persistent covariance, "
                        "unit-dose products divided by liquid products"))

        # Persistent exact distances vs distances in the Figure 1 factor map.
        F = persistent[family]["factor_coordinates"]
        map_distances = np.linalg.norm(F[:, None, :] - F[None, :, :], axis=2)
        numbers.append((f"{label}: persistent exact vs factor-map distance correlation",
                        np.corrcoef(persistent[family]["distances"][tri], map_distances[tri])[0, 1],
                        "Pearson correlation over the 55 product pairs (Figure 1)"))

        # The two distance indices used as regressors in Table 9.
        average, nearest = distance_indices(period[family]["distances"])
        numbers.append((f"{label}: average vs nearest-alternative distance index correlation",
                        np.corrcoef(average, nearest)[0, 1],
                        "Pearson correlation across the 11 products (Table 9 regressors)"))

        # Price coefficient relative to the scale of transitory distances. Under
        # IID errors every pairwise distance is sqrt(2).
        price_iid = abs(parameters(load_model(results_root, family, -1))["mean[price]"])
        price_factor = abs(parameters(model)["mean[price]"])
        rms_iid = np.sqrt(2.0)
        rms_factor = np.sqrt(np.mean(period[family]["distances"][tri] ** 2))
        numbers += [
            (f"{label}: decrease in |price coefficient|, IID to 3-factor (percent)",
             100 * (1 - price_factor / price_iid), "Table 10"),
            (f"{label}: decrease in RMS transitory distance, IID to 3-factor (percent)",
             100 * (1 - rms_factor / rms_iid),
             "Root-mean-squared pairwise exact period-error distance (sqrt(2) under IID)"),
            (f"{label}: decrease in |price coefficient| / RMS transitory distance, "
             "IID to 3-factor (percent)",
             100 * (1 - (price_factor / rms_factor) / (price_iid / rms_iid)),
             "Price coefficient divided by the root-mean-squared pairwise period-error distance"),
        ]

    numbers.append(("Gumbel vs probit persistent exact distance correlation",
                    np.corrcoef(persistent["gumbel-large"]["distances"][tri],
                                persistent["probit"]["distances"][tri])[0, 1],
                    "Pearson correlation over the 55 product pairs"))
    return numbers


def run(results_root: Path, output: Path, figure_dir: Path, toy_seed: int, toy_power: int) -> None:
    output.mkdir(parents=True, exist_ok=True)
    four_product_example(output, toy_seed, toy_power)
    fit_statistics(results_root, output)
    coefficients(results_root, output)
    factors_and_figures(results_root, output, figure_dir)
