"""Factor analysis and low-dimensional maps of the persistent and period-error structures."""
from __future__ import annotations

import numpy as np
from scipy.linalg import eigh, orthogonal_procrustes
from scipy.optimize import minimize

from .common import (
    TIDE_L, TIDE_UD, ALL_L, ALL_UD, AH_L, GAIN_L, GAIN_UD,
    PUREX_L, PERSIL_L, MASKED_L, LIQUID, NON_UNIT_DOSE, OTHER, UNIT_DOSE,
    align_without_rescaling, classical_mds, column_correlations,
    dense_period_covariance, exact_distances, period_structure,
    persistent_covariance, persistent_product_covariance, product_level_covariance,
)

# Rows of the 13 x 13 persistent covariance (relative-product ordering).
FORM_ROWS = [0, 1, 7, 9]     # Other, Tide UD, Gain UD, All UD
GAIN_ROWS = [4, 7]         # Gain L, Gain UD
COUPON_ROW, PRICE_ROW, PROMOTION_ROW = 10, 11, 12

# Product groups that fix the sign of the "Positioning" and "Quality" axes.
RE_PREMIUM = [TIDE_L, TIDE_UD, PERSIL_L]
RE_VALUE = [ALL_L, AH_L, PUREX_L, MASKED_L, ALL_UD]
PE_PREMIUM = [TIDE_L, OTHER, TIDE_UD, PERSIL_L]
PE_VALUE = [ALL_L, AH_L, MASKED_L, ALL_UD]

# Raw MDS dimensions that span the form/positioning/fragrance subspace (Figure 2).
SELECTED_MDS_DIMS = {"probit": [0, 1, 3], "gumbel-large": [0, 1, 2]}


# -----------------------------------------------------------------------------
# Persistent random coefficients: six-factor MINRES with varimax rotation
# -----------------------------------------------------------------------------


def minres_loadings(R: np.ndarray, n_factors: int):
    p = len(R)
    smc = 1.0 - 1.0 / np.diag(np.linalg.pinv(R))
    start = np.clip(1.0 - smc, 0.005, 0.99)

    def objective(psi):
        M = R.copy()
        np.fill_diagonal(M, 1.0 - psi)
        return float(np.sum(eigh(M, eigvals_only=True)[:p - n_factors] ** 2))

    result = minimize(objective, start, method="L-BFGS-B", bounds=[(0.005, 1.0)] * p,
                      options={"maxiter": 5000, "ftol": 1e-14, "gtol": 1e-10})
    M = R.copy()
    np.fill_diagonal(M, 1.0 - result.x)
    values, vectors = eigh(M)
    keep = np.argsort(values)[::-1][:n_factors]
    return vectors[:, keep] * np.sqrt(np.maximum(values[keep], 0.0))


def varimax(Phi: np.ndarray, gamma: float = 1.0, tol: float = 1e-8, max_iter: int = 1000):
    p, k = Phi.shape
    Q = np.eye(k)
    criterion = 0.0
    for _ in range(max_iter):
        previous = criterion
        L = Phi @ Q
        u, s, vh = np.linalg.svd(Phi.T @ (L ** 3 - (gamma / p) * L @ np.diag(np.diag(L.T @ L))))
        Q = u @ vh
        criterion = float(s.sum())
        if previous and criterion / previous < 1.0 + tol:
            break
    return Phi @ Q


def identify_persistent_factors(V: np.ndarray) -> dict[str, int]:
    """Label the six rotated factors by the variables that load most heavily on them."""
    broad = int(np.argmax(np.mean(np.abs(V[:10]), axis=0)))
    form_score = np.mean(np.abs(V[FORM_ROWS]), axis=0)
    form_score[broad] = -np.inf
    form = int(np.argmax(form_score))
    used = {broad, form}
    axes = {"broad": broad, "form": form}
    for label, row in (("coupon", COUPON_ROW), ("price", PRICE_ROW), ("promotion", PROMOTION_ROW)):
        score = np.abs(V[row]).copy()
        score[list(used)] = -np.inf
        axes[label] = int(np.argmax(score))
        used.add(axes[label])
    axes["fragrance"] = next(j for j in range(V.shape[1]) if j not in used)
    return axes


def persistent_factors(model: dict) -> dict:
    """Rotated persistent-taste factors, product coordinates (Figure 1) and diagnostics."""
    G = persistent_covariance(model)
    sd = np.sqrt(np.diag(G))
    R = G / np.outer(sd, sd)
    V = varimax(minres_loadings(R, 6))
    axes = identify_persistent_factors(V)

    # Orient each factor so that its defining variables load positively
    # (price loads negatively).
    flips = (
        ("broad", np.mean(V[:10, axes["broad"]]) < 0),
        ("form", np.mean(V[FORM_ROWS, axes["form"]]) < 0),
        ("fragrance", np.mean(V[GAIN_ROWS, axes["fragrance"]]) < 0),
        ("coupon", V[COUPON_ROW, axes["coupon"]] < 0),
        ("price", V[PRICE_ROW, axes["price"]] > 0),
        ("promotion", V[PROMOTION_ROW, axes["promotion"]] < 0),
    )
    for name, flip in flips:
        if flip:
            V[:, axes[name]] *= -1

    # Product coordinates in utility units: Form / Positioning / Fragrance.
    relative = V[:10, [axes["form"], axes["broad"], axes["fragrance"]]] * sd[:10, None]
    F = np.vstack([np.zeros(3), relative])
    F -= F.mean(axis=0, keepdims=True)
    if F[UNIT_DOSE, 0].mean() < F[NON_UNIT_DOSE, 0].mean():
        F[:, 0] *= -1
    if F[RE_PREMIUM, 1].mean() < F[RE_VALUE, 1].mean():
        F[:, 1] *= -1
    if F[[GAIN_L, GAIN_UD], 2].mean() < 0:
        F[:, 2] *= -1

    eigenvalues = np.linalg.eigvalsh(R)[::-1]
    residual = (R - V @ V.T)[~np.eye(13, dtype=bool)]
    return {
        "V": V,
        "axes": axes,
        "coordinates": F,
        "cumulative_variance": np.cumsum(eigenvalues / eigenvalues.sum())[:6],
        "minres_rms": float(np.sqrt(np.mean(residual ** 2))),
        "minres_max": float(np.max(np.abs(residual))),
    }


def persistent_mds(model: dict, family: str, factor_coordinates: np.ndarray) -> dict:
    """Exact-distance MDS of persistent tastes, aligned to the factor map (Figure 2)."""
    D = exact_distances(persistent_product_covariance(model))
    dims = SELECTED_MDS_DIMS[family]
    X, values = classical_mds(D, max(dims) + 1)
    aligned = align_without_rescaling(X[:, dims], factor_coordinates)
    positive = values[values > 1e-10]
    return {
        "coordinates": aligned,
        "distances": D,
        "share": float(positive[dims].sum() / positive.sum()),
        "correlations": column_correlations(aligned, factor_coordinates),
    }


# -----------------------------------------------------------------------------
# Period errors: Form / Positioning / Quality rotation
# -----------------------------------------------------------------------------


def economic_period_rotation(P0: np.ndarray) -> np.ndarray:
    """Rotate 11 x 3 product coordinates to Form / Positioning / Quality and center them.

    Form is the leading common direction of the three liquid-to-unit-dose
    contrasts; Quality is the premium-minus-value contrast orthogonal to Form;
    Positioning completes the orthonormal basis.
    """
    contrasts = np.vstack([P0[TIDE_UD] - P0[TIDE_L],
                           P0[GAIN_UD] - P0[GAIN_L],
                           P0[ALL_UD] - P0[ALL_L]])
    q_form = np.linalg.svd(contrasts, full_matrices=False)[2][0]
    if np.mean(contrasts @ q_form) < 0:
        q_form = -q_form

    weights = np.zeros(11)
    weights[PE_PREMIUM] = 1.0 / len(PE_PREMIUM)
    weights[PE_VALUE] = -1.0 / len(PE_VALUE)
    target = P0.T @ weights
    q_quality = target - q_form * np.dot(q_form, target)
    q_quality /= np.linalg.norm(q_quality)
    if np.dot(target, q_quality) < 0:
        q_quality = -q_quality

    q_position = np.cross(q_quality, q_form)
    q_position /= np.linalg.norm(q_position)

    F = P0 @ np.column_stack([q_form, q_position, q_quality])
    F -= F.mean(axis=0, keepdims=True)
    if F[TIDE_UD, 1] < F[OTHER, 1]:
        F[:, 1] *= -1
    return F


def period_factors(model: dict) -> dict:
    """Three-factor period-error map (Figure 3) and exact-distance MDS (Figure 4)."""
    loadings, _, S = period_structure(model, 3)
    F = economic_period_rotation(np.vstack([np.zeros(3), loadings]))
    D = exact_distances(S)
    X, values = classical_mds(D, 3)
    M = align_without_rescaling(X, F)
    positive = values[values > 1e-10]
    return {
        "coordinates": F,
        "mds": M,
        "distances": D,
        "mds_share": float(positive[:3].sum() / positive.sum()),
        "mds_correlations": column_correlations(M, F),
    }


def dense_period_factors(dense_model: dict) -> dict:
    """Leading three spectral coordinates of the dense period-error covariance (Figure 5)."""
    omega = dense_period_covariance(dense_model)
    values, vectors = np.linalg.eigh(omega)
    order = np.argsort(values)[::-1]
    values, vectors = values[order], vectors[:, order]
    leading = vectors[:, :3] * np.sqrt(np.maximum(values[:3], 0.0))
    return {
        "coordinates": economic_period_rotation(np.vstack([np.zeros(3), leading])),
        "distances": exact_distances(product_level_covariance(omega, 1.0)),
        "share": float(values[:3].sum() / values.sum()),
    }


# -----------------------------------------------------------------------------
# Persistent versus transitory geometry (Figure 6)
# -----------------------------------------------------------------------------


def overlay_coordinates(D_persistent: np.ndarray, D_period: np.ndarray):
    """2D MDS of both distance matrices, unit Frobenius norm, Procrustes-aligned."""
    Xr, _ = classical_mds(D_persistent, 2)
    Xp, _ = classical_mds(D_period, 2)
    Xr -= Xr.mean(axis=0, keepdims=True)
    Xp -= Xp.mean(axis=0, keepdims=True)
    Xr /= np.linalg.norm(Xr)
    Xp /= np.linalg.norm(Xp)
    Q, similarity = orthogonal_procrustes(Xp, Xr)
    Xp = Xp @ Q

    if Xp[UNIT_DOSE, 0].mean() < Xp[LIQUID, 0].mean():
        Xr[:, 0] *= -1
        Xp[:, 0] *= -1
    if Xp[PE_PREMIUM, 1].mean() < Xp[PE_VALUE, 1].mean():
        Xr[:, 1] *= -1
        Xp[:, 1] *= -1
    return Xr, Xp, float(similarity), column_correlations(Xr, Xp)
