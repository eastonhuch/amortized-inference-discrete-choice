"""Write the LaTeX tabular environments for all tables, and numbers.csv."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

from .common import (
    TIDE_L, TIDE_UD, ALL_L, ALL_UD, AH_L, GAIN_L, PUREX_L, MASKED_L, FAMILIES,
    OTHER, PRODUCTS, TABLE_LABELS, published_shares_and_prices,
)

FAMILY_ORDER = ["Gumbel", "Probit"]  # column order in every table
END = ["\\bottomrule", "\\end{tabular}"]


# -----------------------------------------------------------------------------
# Formatting
# -----------------------------------------------------------------------------

def tex(text: str) -> str:
    """Escape characters that LaTeX treats specially in product names."""
    return text.replace("&", r"\&")


def fixed(x: float, decimals: int) -> str:
    """Fixed decimals with a {,} thousands separator (a comma in text and math mode)."""
    text = f"{x:,.{decimals}f}"
    if text.startswith("-") and float(text.replace(",", "")) == 0:
        text = text[1:]
    return text.replace(",", "{,}")


def significant(x: float, digits: int) -> str:
    if x == 0:
        return fixed(0.0, digits - 1)
    decimals = digits - 1 - math.floor(math.log10(abs(x)))
    x = round(x, decimals)
    if x != 0:
        decimals = digits - 1 - math.floor(math.log10(abs(x)))
    return fixed(x, max(decimals, 0))


def math_number(x: float, decimals: int) -> str:
    """Math-mode number, e.g. $-94{,}951.51$."""
    return f"${fixed(x, decimals)}$"


def ratio_cell(x: float) -> str:
    return "$<0.01$" if x < 0.01 else fixed(x, 2)


def row(*cells) -> str:
    return " & ".join(str(c) for c in cells) + "\\\\"


def write(path: Path, lines: list[str]) -> None:
    path.write_text("\n".join(lines) + "\n")


def read(directory: Path, name: str, **options) -> pd.DataFrame:
    path = directory / name
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run the stage that creates it first")
    return pd.read_csv(path, **options)


# -----------------------------------------------------------------------------
# Tables computed from the fitted models
# -----------------------------------------------------------------------------


def four_product_diversion(data: Path, out: Path) -> None:
    frame = read(data, "four_product_diversion.csv")
    body = [row(f"Product {r['Product']}", f"{fixed(100 * r['Own share after change'], 1)}\\%",
                f"{fixed(100 * r['Closest diversion'], 1)}\\% to {r['Closest product']}",
                f"{fixed(100 * r['Mean other diversion'], 1)}\\% each to {r['Other products']}")
            for _, r in frame.iterrows()]
    write(out / "four_product_diversion.tex", [
        "\\begin{tabular}{lccc}", "\\toprule",
        "Product made & Own share & \\multicolumn{2}{c}{Share of lost demand going to}\\\\",
        "\\cmidrule(lr){3-4}",
        "less attractive & after change & Closest product & Other products\\\\",
        "\\midrule", *body, *END])


def four_product_transition(data: Path, out: Path) -> None:
    frame = read(data, "four_product_transition.csv", index_col=0)
    body = [row(f"${i}_t$", *(fixed(x, 3) for x in frame.loc[i])) for i in frame.index]
    write(out / "four_product_transition.tex", [
        "\\begin{tabular}{lcccc}", "\\toprule",
        "& $1_{t+1}$ & $2_{t+1}$ & $3_{t+1}$ & $4_{t+1}$\\\\",
        "\\midrule", *body, *END])


def bic_sequence(data: Path, out: Path) -> None:
    frame = read(data, "bic_sequence.csv")
    names = {f"{q} factor": f"{q} factor" + ("s" if q > 1 else "") for q in range(1, 8)}
    body = [row(names.get(r["Specification"], r["Specification"]),
                *(fixed(r[f], 1) for f in FAMILY_ORDER)) for _, r in frame.iterrows()]
    write(out / "bic_sequence.tex", [
        "\\begin{tabular}{lrr}", "\\toprule",
        "Period-error specification & Gumbel & Probit\\\\",
        "\\midrule", *body, *END])


def preferred_fit(data: Path, out: Path) -> None:
    frame = read(data, "preferred_fit.csv").set_index("Specification")
    body = []
    for family in FAMILY_ORDER:
        r = frame.loc[f"Correlated {family}"]
        body.append(row(f"Correlated {family}", int(r["Factors"]), math_number(r["Log likelihood"], 2),
                        int(r["Parameters"]), fixed(r["BIC"], 2)))
    write(out / "preferred_fit.tex", [
        "\\begin{tabular}{lrrrr}", "\\toprule",
        "Specification & Factors & Log likelihood & Parameters & BIC\\\\",
        "\\midrule", *body, *END])


def persistent_factor_fit(data: Path, out: Path) -> None:
    frame = read(data, "persistent_variance_shares.csv").set_index("Model")
    body = [row(q, *(f"{fixed(100 * frame.loc[f, f'{q} factors'], 2)}\\%" for f in FAMILY_ORDER))
            for q in range(1, 7)]
    write(out / "re_factor_fit.tex", [
        "\\begin{tabular}{lcc}", "\\toprule",
        "Number of factors & Correlated Gumbel & Correlated Probit\\\\",
        "\\midrule", *body, *END])


COEFFICIENT_COLUMNS = [("Gumbel", "IID"), ("Gumbel", "3-factor"), ("Probit", "IID"), ("Probit", "3-factor")]
COEFFICIENT_HEADER = [
    "& \\multicolumn{2}{c}{Gumbel} & \\multicolumn{2}{c}{Probit} \\\\",
    "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}",
]


def _coefficient_values(frame: pd.DataFrame, parameter: str, field: str) -> np.ndarray:
    lookup = frame.set_index(["Family", "Specification", "Parameter"])[field]
    return np.array([lookup[family, spec, parameter] for family, spec in COEFFICIENT_COLUMNS])


def _estimate_rows(frame: pd.DataFrame, label: str, parameter: str) -> list[str]:
    estimates = _coefficient_values(frame, parameter, "Estimate")
    errors = _coefficient_values(frame, parameter, "SE")
    return [row(label, *(significant(x, 4) for x in estimates)),
            row("", *(f"({significant(x, 3)})" for x in errors))]


def state_coefficients(data: Path, out: Path) -> None:
    frame = read(data, "coefficients.csv")
    price = np.abs(_coefficient_values(frame, "mean[price]", "Estimate"))
    body = []
    for label, parameter in (("Price", "mean[price]"), ("Coupon", "mean[coupon]"),
                             ("Promotion", "mean[promotion]")):
        body += _estimate_rows(frame, label, parameter)
    normalized = [
        row(f"{tex(label)} / $|$Price$|$",
            *(significant(x, 4) for x in _coefficient_values(frame, parameter, "Estimate") / price))
        for label, parameter in (("Coupon", "mean[coupon]"), ("Promotion", "mean[promotion]"))]
    write(out / "state_coefficients.tex", [
        "\\begin{tabular}{l*{4}{D{.}{.}{-2.5}}}", "\\toprule", *COEFFICIENT_HEADER,
        "\\multicolumn{1}{l}{Coefficient} & \\multicolumn{1}{c}{IID} & \\multicolumn{1}{c}{Non-IID} "
        "& \\multicolumn{1}{c}{IID} & \\multicolumn{1}{c}{Non-IID} \\\\",
        "\\midrule", *body, "\\addlinespace[0.3em]", "\\midrule",
        "\\multicolumn{5}{l}{\\textit{Price-normalized coefficients}} \\\\", *normalized, *END])


HISTORY_TERMS = [
    ("Exact brand--form", "beta[loyalty: brand-form]"),
    ("Brand", "beta[loyalty: brand]"),
    ("Form", "beta[loyalty: form]"),
]


def history_contributions(data: Path, out: Path) -> None:
    frame = read(data, "coefficients.csv")
    body = []
    for label, parameter in HISTORY_TERMS:
        body += _estimate_rows(frame, label, parameter)
    total = sum(_coefficient_values(frame, p, "Estimate") for _, p in HISTORY_TERMS)
    price = np.abs(_coefficient_values(frame, "mean[price]", "Estimate"))
    totals = [row("Total same-product effect", *(significant(x, 4) for x in total)),
              row("Total / $|$Price$|$", *(significant(x, 4) for x in total / price))]
    write(out / "history_contributions.tex", [
        "\\begin{tabular}{@{}l*{4}{D{.}{.}{-2.5}}@{}}", "\\toprule", *COEFFICIENT_HEADER,
        "\\multicolumn{1}{l}{History term} & \\multicolumn{1}{c}{IID} & \\multicolumn{1}{c}{Non-IID} "
        "& \\multicolumn{1}{c}{IID} & \\multicolumn{1}{c}{Non-IID} \\\\",
        "\\midrule", *body, "\\midrule", *totals, *END])


def marketing_factor_loadings(data: Path, out: Path) -> None:
    frame = read(data, "marketing_factor_loadings.csv")
    body = []
    for family in FAMILY_ORDER:
        if body:
            body.append("\\addlinespace")
        rows = frame[frame["Model"] == family]
        for i, (_, r) in enumerate(rows.iterrows()):
            body.append(row(family if i == 0 else "", r["Random coefficient"],
                            *(fixed(r[f"{k} factor"], 3) for k in ("Coupon", "Price", "Promotion"))))
    write(out / "deal_factor_loadings.tex", [
        "\\begin{tabular}{llrrr}", "\\toprule",
        "Model & Random coefficient & Factor 3: coupon & Factor 4: price & Factor 5: promotion\\\\",
        "\\midrule", *body, *END])


def product_descriptives(shares_csv: Path, out: Path) -> None:
    """Table 3 reproduces the published descriptive statistics verbatim."""
    columns = ["Market share", "Price/load", "Avg coupon", "Promoted", "Missing"]
    frame = pd.read_csv(shares_csv, dtype=str, keep_default_na=False).set_index("Product")
    missing = [c for c in columns if c not in frame.columns]
    if missing:
        raise ValueError(f"{shares_csv} is missing columns: {', '.join(missing)}")
    body = [row(tex(product), *frame.loc[product, columns]) for product in PRODUCTS]
    write(out / "product_descriptives.tex", [
        "\\begin{tabular}{lrrrrr}", "\\toprule",
        "Alternative & Market share & Price/load & Avg.\\ coupon & Promoted & Missing\\\\",
        "\\midrule", *body, *END])


def model_tables(data: Path, shares_csv: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for writer in (four_product_diversion, four_product_transition, bic_sequence, preferred_fit,
                   persistent_factor_fit, state_coefficients, history_contributions,
                   marketing_factor_loadings):
        writer(data, out)
    product_descriptives(shares_csv, out)


# -----------------------------------------------------------------------------
# Diversion tables
# -----------------------------------------------------------------------------

# Table 6: (panel heading, subgroup heading, pairs (A, B)).
SELECTED_PAIRS = [
    ("Panel A. Stronger than IIA in both models", "Value liquids", [
        (MASKED_L, PUREX_L), (ALL_L, AH_L),
        (AH_L, MASKED_L), (GAIN_L, PUREX_L)]),
    (None, "Unit-dose and cross-form relationships", [
        (ALL_UD, AH_L), (OTHER, TIDE_UD),
        (OTHER, ALL_UD)]),
    ("Panel B. Weaker than IIA in both models", "Within-brand and cross-form separation", [
        (ALL_L, ALL_UD), (TIDE_L, TIDE_UD),
        (TIDE_UD, MASKED_L), (TIDE_UD, PUREX_L),
        (GAIN_L, ALL_UD)]),
    (None, "Premium / value separation", [(OTHER, AH_L)]),
]


def _matrix(data: Path, name: str) -> pd.DataFrame:
    return read(data, name, index_col=0).reindex(index=PRODUCTS, columns=PRODUCTS)


def selected_diversion(data: Path, out: Path) -> None:
    ratios = {label: _matrix(data, f"diversion_ratio_{family}.csv") for family, label in FAMILIES.items()}
    body = []
    for panel, subgroup, pairs in SELECTED_PAIRS:
        if panel:
            if body:
                body.append("\\midrule")
            body.append(f"\\multicolumn{{3}}{{@{{}}l}}{{\\textbf{{{panel}}}}}\\\\[-0.05em]")
        body.append(f"\\multicolumn{{3}}{{@{{}}l}}{{\\hspace{{0.35em}}\\textit{{{subgroup}}}}}\\\\[-0.12em]")
        for a, b in pairs:
            cells = [f"{ratio_cell(ratios[f].iloc[a, b])} / {ratio_cell(ratios[f].iloc[b, a])}"
                     for f in FAMILY_ORDER]
            body.append(row(f"\\hspace{{1.15em}}{tex(TABLE_LABELS[a])}, {tex(TABLE_LABELS[b])}", *cells))
    write(out / "diversion_compare.tex", [
        "\\begin{tabular}{@{}lcc@{}}", "\\toprule",
        "\\textbf{Pair $(A,B)$}", "& \\textbf{Correlated Gumbel}", "& \\textbf{Correlated Probit}\\\\",
        "& $A\\rightarrow B\\,/\\,B\\rightarrow A$", "& $A\\rightarrow B\\,/\\,B\\rightarrow A$\\\\",
        "\\midrule", *body, *END])


def _appendix_matrix(path: Path, matrix: np.ndarray, cell) -> None:
    header = " & ".join(f"\\rotatebox{{55}}{{{tex(label)}}}" for label in TABLE_LABELS)
    body = [row(tex(TABLE_LABELS[i]), *("--" if i == j else cell(matrix[i, j]) for j in range(11)))
            for i in range(11)]
    write(path, ["\\begin{tabular}{@{}l*{11}{r}@{}}", "\\toprule",
                 f"Removed & {header}\\\\", "\\midrule", *body, *END])


def appendix_diversion(data: Path, shares_csv: Path, out: Path) -> None:
    """Rows: product removed; columns: product receiving the diverted demand."""
    shares, _ = published_shares_and_prices(shares_csv)
    iia = shares[None, :] / (1 - shares[:, None])
    percent = lambda x: fixed(100 * x, 1)  # noqa: E731
    for family, slug in (("gumbel-large", "gumbel"), ("probit", "probit")):
        _appendix_matrix(out / f"app_{slug}_iia.tex", iia, percent)
        _appendix_matrix(out / f"app_{slug}_actual.tex",
                         _matrix(data, f"diversion_diversion_{family}.csv").to_numpy(), percent)
        _appendix_matrix(out / f"app_{slug}_ratio.tex",
                         _matrix(data, f"diversion_ratio_{family}.csv").to_numpy(), ratio_cell)


def diversion_tables(data: Path, shares_csv: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    selected_diversion(data, out)
    appendix_diversion(data, shares_csv, out)


# -----------------------------------------------------------------------------
# Elasticity tables
# -----------------------------------------------------------------------------


def elasticity_comparison(data: Path, out: Path) -> None:
    frame = read(data, "elasticities.csv").set_index("Product")
    columns = [f"{f} {c}" for f in FAMILY_ORDER for c in ("IID", "3-factor", "ratio")]
    body = [row(tex(product), *(fixed(frame.loc[product, c], 3) for c in columns)) for product in PRODUCTS]
    write(out / "iid_factor_elasticities.tex", [
        "\\begin{tabular}{@{}lrrr@{\\hspace{1.1em}}rrr@{}}", "\\toprule",
        "& \\multicolumn{3}{c}{Gumbel} & \\multicolumn{3}{c}{Probit}\\\\",
        "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}",
        "Alternative & IID & 3-factor & Ratio & IID & 3-factor & Ratio\\\\",
        "\\midrule", *body, *END])


def distance_regressions(data: Path, out: Path) -> None:
    frame = read(data, "distance_regressions.csv")
    body = []
    for family in FAMILY_ORDER:
        if body:
            body.append("\\addlinespace")
        rows = frame[frame["Specification"] == family]
        for i, (_, r) in enumerate(rows.iterrows()):
            body.append(row(family if i == 0 else "", r["Distance measure"], fixed(r["Intercept"], 3),
                            fixed(r["Distance coefficient"], 3), fixed(r["R2"], 3)))
            body.append(row("", "", "", f"({fixed(r['SE coefficient'], 3)})", ""))
    write(out / "transitory_isolation_elasticity_ratio.tex", [
        "\\begin{tabular}{llrrr}", "\\toprule",
        "Specification & Distance measure & Intercept & Distance coefficient & $R^2$\\\\",
        "\\midrule", *body, *END])


def elasticity_tables(data: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    elasticity_comparison(data, out)
    distance_regressions(data, out)


# -----------------------------------------------------------------------------
# In-text numbers
# -----------------------------------------------------------------------------


def numbers_table(data: Path, path: Path) -> None:
    """Collect the computed numbers cited in the text that do not appear in a table."""
    parts = [pd.read_csv(data / f"numbers_{stage}.csv")
             for stage in ("model", "diversion", "elasticities")
             if (data / f"numbers_{stage}.csv").exists()]
    if parts:
        pd.concat(parts).to_csv(path, index=False, float_format="%.10g")
