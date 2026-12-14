"""Shared constants, fitted-model readers, and numerical helpers."""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import orthogonal_procrustes
from scipy.stats import norm, qmc

# -----------------------------------------------------------------------------
# Products
# -----------------------------------------------------------------------------


PRODUCTS = [
    "Tide Liquid", "Other", "Tide Unit Dose", "All Liquid",
    "Arm & Hammer Liquid", "Gain Liquid", "Purex Liquid",
    "Persil Liquid", "Gain Unit Dose", "Masked Liquid", "All Unit Dose",
]
TABLE_LABELS = [
    "Tide L", "Other", "Tide UD", "All L", r"A&H L", "Gain L",
    "Purex L", "Persil L", "Gain UD", "Masked L", "All UD",
]
FIGURE_LABELS = TABLE_LABELS

(TIDE_L, OTHER, TIDE_UD, ALL_L, AH_L, GAIN_L, PUREX_L,
 PERSIL_L, GAIN_UD, MASKED_L, ALL_UD) = range(11)
UNIT_DOSE = [TIDE_UD, GAIN_UD, ALL_UD]
LIQUID = [TIDE_L, ALL_L, AH_L, GAIN_L, PUREX_L, PERSIL_L, MASKED_L]
NON_UNIT_DOSE = [i for i in range(11) if i not in UNIT_DOSE]

# Parameter-name spellings of products 1-10. Tide Liquid is the base product.
RELATIVE_PRODUCTS = [
    "OTHER", "TIDE-UNIT DOSE", "ALL-LIQUID", "ARM & HAMMER-LIQUID",
    "GAIN-LIQUID", "PUREX-LIQUID", "PERSIL-LIQUID",
    "GAIN-UNIT DOSE", "MASKED-LIQUID", "ALL-UNIT DOSE",
]
RANDOM_COEFFICIENTS = RELATIVE_PRODUCTS + ["coupon", "price", "promotion"]

# Model families: file prefix -> display name.
FAMILIES = {"gumbel-large": "Gumbel", "probit": "Probit"}

# -----------------------------------------------------------------------------
# Fitted-model files
# -----------------------------------------------------------------------------


def load_model(results_root: Path, family: str, period_factors: int) -> dict:
    """Load a fitted model. period_factors: -1 = IID, 0 = diagonal, q = q factors."""
    path = Path(results_root) / "emulator_models" / f"{family}_dense_tf{period_factors}.json"
    return json.loads(path.read_text())


def load_dense_model(results_root: Path, family: str) -> dict:
    """Load the fitted model with an unrestricted (dense) period-error covariance."""
    path = Path(results_root) / "dense_time_models" / f"{family}_dense_dense_tf10.json"
    return json.loads(path.read_text())


def parameters(model: dict) -> dict[str, float]:
    return dict(zip(model["param_names"], model["param_values"]))


_MATRIX_ENTRY = re.compile(r"^(log\()?(\w+)\[([^,\]]+),(\d+)\]\)?$")
_VECTOR_ENTRY = re.compile(r"^(log\()?(\w+)\[([^,\]]+)\]\)?$")


def parameter_matrix(model: dict, name: str, rows: list[str], n_columns: int) -> np.ndarray:
    """Collect entries `name[row,col]`; entries stored as `log(name[row,col])` are exponentiated."""
    index = {row: i for i, row in enumerate(rows)}
    matrix = np.zeros((len(rows), n_columns))
    for key, value in parameters(model).items():
        match = _MATRIX_ENTRY.match(key)
        if match and match.group(2) == name:
            matrix[index[match.group(3)], int(match.group(4))] = (
                np.exp(value) if match.group(1) else value
            )
    return matrix


def parameter_vector(model: dict, name: str, rows: list[str]) -> np.ndarray:
    """Collect entries `name[row]`; entries stored as `log(name[row])` are exponentiated."""
    index = {row: i for i, row in enumerate(rows)}
    vector = np.zeros(len(rows))
    for key, value in parameters(model).items():
        match = _VECTOR_ENTRY.match(key)
        if match and match.group(2) == name:
            vector[index[match.group(3)]] = np.exp(value) if match.group(1) else value
    return vector


def persistent_cholesky(model: dict) -> np.ndarray:
    """13 x 13 Cholesky factor of the persistent random-coefficient covariance."""
    return parameter_matrix(model, "L_rand", RANDOM_COEFFICIENTS, 13)


def persistent_covariance(model: dict) -> np.ndarray:
    """13 x 13 covariance of the persistent random coefficients (10 products, 3 marketing)."""
    chol = persistent_cholesky(model)
    return chol @ chol.T


def product_level_covariance(relative: np.ndarray, base_variance: float) -> np.ndarray:
    """Embed a 10 x 10 relative-product block into the 11 x 11 product-level matrix."""
    S = np.zeros((11, 11))
    S[0, 0] = base_variance
    S[1:, 1:] = relative
    return S


def persistent_product_covariance(model: dict) -> np.ndarray:
    """11 x 11 persistent-taste covariance; Tide Liquid is fixed at zero."""
    return product_level_covariance(persistent_covariance(model)[:10, :10], 0.0)


def period_structure(model: dict | None, n_factors: int):
    """Loadings L, uniquenesses psi and the 11 x 11 period-error covariance (scale) S.

    n_factors = -1 gives IID errors (S = I). The first loading and the Tide
    Liquid variance are normalized to one.
    """
    if n_factors == -1:
        return None, None, np.eye(11)
    if n_factors < 1:
        raise ValueError(f"period_structure needs IID (-1) or q >= 1 factors, got {n_factors}")
    loadings = parameter_matrix(model, "L_time", RELATIVE_PRODUCTS, n_factors)
    if loadings[0, 0] == 0:  # normalized loading, not stored in the file
        loadings[0, 0] = 1.0
    psi = parameter_vector(model, "psi_time", RELATIVE_PRODUCTS)
    covariance = loadings @ loadings.T + np.diag(psi)
    return loadings, psi, product_level_covariance(covariance, 1.0)


def dense_period_covariance(dense_model: dict) -> np.ndarray:
    """10 x 10 unrestricted relative-product period-error covariance (scale)."""
    chol = parameter_matrix(dense_model, "L_time", RELATIVE_PRODUCTS, 10)
    if chol[0, 0] == 0:  # normalized entry, not stored in the file
        chol[0, 0] = 1.0
    return chol @ chol.T


# -----------------------------------------------------------------------------
# Geometry
# -----------------------------------------------------------------------------


def exact_distances(S: np.ndarray) -> np.ndarray:
    """Pairwise distances sqrt(Var(u_j - u_k)) implied by covariance S."""
    d = np.diag(S)
    return np.sqrt(np.maximum(d[:, None] + d[None, :] - 2.0 * S, 0.0))


def classical_mds(D: np.ndarray, n_dims: int):
    n = len(D)
    H = np.eye(n) - np.ones((n, n)) / n
    B = -0.5 * H @ (D ** 2) @ H
    values, vectors = np.linalg.eigh(B)
    order = np.argsort(values)[::-1]
    values, vectors = values[order], vectors[:, order]
    X = vectors[:, :n_dims] * np.sqrt(np.maximum(values[:n_dims], 0.0))
    return X, values


def align_without_rescaling(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Center both configurations and rotate `source` toward `target`."""
    A = source - source.mean(axis=0, keepdims=True)
    B = target - target.mean(axis=0, keepdims=True)
    Q, _ = orthogonal_procrustes(A, B)
    return A @ Q


def symmetric_sqrt(S: np.ndarray) -> np.ndarray:
    values, vectors = np.linalg.eigh((S + S.T) / 2.0)
    return (vectors * np.sqrt(np.maximum(values, 0.0))) @ vectors.T


def column_correlations(A: np.ndarray, B: np.ndarray) -> list[float]:
    return [float(np.corrcoef(A[:, j], B[:, j])[0, 1]) for j in range(A.shape[1])]


# -----------------------------------------------------------------------------
# Simulation
# -----------------------------------------------------------------------------


def published_shares_and_prices(path: Path):
    """Market shares (renormalized to sum to one) and mean prices per load."""
    frame = pd.read_csv(path).set_index("Product").reindex(PRODUCTS)
    missing = frame.index[frame[["Market share", "Price/load"]].isna().any(axis=1)]
    if len(missing):
        raise ValueError(f"{path} is missing share or price for: {', '.join(missing)}")
    shares = frame["Market share"].to_numpy(float)
    return shares / shares.sum(), frame["Price/load"].to_numpy(float)


def sobol_uniforms(dimension: int, power: int, seed: int) -> np.ndarray:
    sobol = qmc.Sobol(d=dimension, scramble=True, seed=int(seed))
    return np.clip(sobol.random_base2(power), 1e-12, 1 - 1e-12)


def period_error_transform(family: str, S: np.ndarray) -> np.ndarray:
    """Cholesky factor for probit; symmetric square root for correlated Gumbel."""
    if family == "probit":
        return np.linalg.cholesky(S + 1e-12 * np.eye(len(S)))
    return symmetric_sqrt(S)


def primitive_errors(family: str, uniforms: np.ndarray) -> np.ndarray:
    """Standard normal (probit) or mean-zero standard Gumbel draws."""
    if family == "probit":
        return norm.ppf(uniforms)
    if family == "gumbel-large":
        return -np.log(-np.log(uniforms)) - np.euler_gamma
    raise ValueError(f"Unknown model family: {family}")


def choice_shares(utility: np.ndarray, shocks: np.ndarray, chunk: int = 2 ** 18) -> np.ndarray:
    """Share of draws for which each product has the highest utility + shock."""
    counts = np.zeros(len(utility), dtype=np.int64)
    for start in range(0, len(shocks), chunk):
        winners = np.argmax(shocks[start:start + chunk] + utility[None, :], axis=1)
        counts += np.bincount(winners, minlength=len(utility))
    return counts / len(shocks)


def calibrate_utilities(target, shocks, start=None, step=0.20, tol=1e-5, max_iter=120):
    """Find mean utilities (base product = 0) that reproduce `target` shares."""
    if start is None:
        v = np.log(target)
    else:
        v = np.asarray(start, float).copy()
    v -= v[0]
    for _ in range(max_iter):
        shares = choice_shares(v, shocks)
        if np.max(np.abs(shares - target)) <= tol:
            return v, shares
        v += step * (np.log(target) - np.log(np.maximum(shares, 1e-14)))
        v -= v[0]
    return v, choice_shares(v, shocks)


def ols(y: np.ndarray, x: np.ndarray):
    """OLS of y on a constant and x: coefficients, homoskedastic SEs, R^2."""
    X = np.column_stack([np.ones(len(x)), x])
    beta = np.linalg.solve(X.T @ X, X.T @ y)
    resid = y - X @ beta
    s2 = resid @ resid / (len(y) - 2)
    se = np.sqrt(np.diag(s2 * np.linalg.inv(X.T @ X)))
    r2 = 1.0 - (resid @ resid) / ((y - y.mean()) ** 2).sum()
    return beta, se, r2


def write_numbers(rows: list[tuple[str, float, str]], path: Path) -> None:
    """Write (name, value, description) rows used for numbers.csv."""
    pd.DataFrame(rows, columns=["name", "value", "description"]).to_csv(
        path, index=False, float_format="%.10g")
