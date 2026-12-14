# Replication code for "Beyond Mixed Logit"

This repository reproduces the tables, figures, and computed in-text numbers of "Beyond Mixed Logit: Persistent Tastes, Transitory Shocks, and the Structure of Product Substitution" from the fitted choice models.
The rest of the package contains code for fitting the underlying models.
The data is available to researchers at participating institutions through the University of Chicago Kilts Center for Marketing.

## Inputs

Place these files in `inputs/`:

| File | Contents |
| --- | --- |
| `analysis-results.zip` | Fitted-model output (JSON): parameter estimates, covariance matrix, log likelihood, and BIC for each Probit and correlated-Gumbel specification. This zip file can be created by zipping the outputs in the `ANALYSIS_RESULTS_ROOT` directory (`analysis-results/` by default) after refitting the models. |
| `published_product_aggregates.csv` | Product-level descriptive statistics as published in Table 3: market share, mean price per load, average coupon, share promoted, share missing. |

The simulations use only the market shares and prices from the CSV.

## Requirements

Python 3.11 or later with the packages in `requirements.txt`:

```bash
python -m pip install -r requirements.txt
```

## Running

From the repository root:

```bash
python run.py
```

This runs three stages in order. Each stage can also be run by itself:

| Stage | Command | Produces | Approximate time |
| --- | --- | --- | --- |
| Fitted-model results | `python run.py --stage model` | Tables 1–5, 7, 10–12; Figures 1–6 | under 1 minute |
| Diversion simulation | `python run.py --stage diversion` | Table 6; appendix diversion tables | under 1 minute |
| Elasticity simulation | `python run.py --stage elasticities` | Tables 8–9 | a few minutes |

`python run.py --stage tables` rebuilds every table and `numbers.csv` from the
results saved in `output/intermediate/` without recomputing anything.
The largest simulated arrays take about 200 MB.

## Simulation settings

`config.json` holds the simulation settings:

- **Diversion:** 4 scrambled Sobol sequences of 2^24 draws each.
- **Elasticities:** 4 scrambled Sobol sequences of 2^24 draws each, per specification. Own-price elasticities use a symmetric 1 percent price change.
- **Four-product example (Tables 1–2):** one sequence of 2^24 draws with seed 123.

The seeds are 101, 202, 303, 404, 505, and 606.

## Outputs

Everything is written to `output/`:

| File | Paper |
| --- | --- |
| `tables/four_product_diversion.tex` | Table 1 |
| `tables/four_product_transition.tex` | Table 2 |
| `tables/product_descriptives.tex` | Table 3 |
| `tables/bic_sequence.tex` | Table 4 |
| `tables/preferred_fit.tex` | Table 5 |
| `tables/diversion_compare.tex` | Table 6 |
| `tables/re_factor_fit.tex` | Table 7 |
| `tables/iid_factor_elasticities.tex` | Table 8 |
| `tables/transitory_isolation_elasticity_ratio.tex` | Table 9 |
| `tables/state_coefficients.tex` | Table 10 |
| `tables/deal_factor_loadings.tex` | Table 11 |
| `tables/history_contributions.tex` | Table 12 |
| `tables/app_{gumbel,probit}_{iia,actual,ratio}.tex` | Appendix diversion tables |
| `figures/Figure1a.pdf` … `Figure6b.pdf` | Figures 1–6 (a: Probit, b: Gumbel) |
| `numbers.csv` | Computed numbers cited in the text that do not appear in a table |
| `intermediate/` | Unformatted results behind the tables |

Each `.tex` file contains a complete `tabular` environment and needs the
`booktabs`, `dcolumn`, and `graphicx` packages.

## Code

| File | Purpose |
| --- | --- |
| `run.py` | Entry point |
| `code/bml/common.py` | Product definitions, fitted-model readers, simulation helpers |
| `code/bml/factors.py` | Factor analysis, MDS, and Procrustes alignment |
| `code/bml/model_results.py` | Fitted-model stage: four-product example, fit, coefficients, factor maps |
| `code/bml/figures.py` | Plotting for Figures 1–6 |
| `code/bml/diversion.py` | Diversion simulation |
| `code/bml/elasticities.py` | Elasticity simulation and distance regressions |
| `code/bml/tables.py` | LaTeX tables and `numbers.csv` |
