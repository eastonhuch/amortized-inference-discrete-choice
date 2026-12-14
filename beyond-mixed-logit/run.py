#!/usr/bin/env python3
"""Reproduce the tables, figures and in-text numbers of "Beyond Mixed Logit".

    python run.py                      # everything
    python run.py --stage model        # fitted-model results, Figures 1-6
    python run.py --stage diversion    # diversion simulation (Table 6, appendix)
    python run.py --stage elasticities # elasticity simulation (Tables 8-9)
    python run.py --stage tables       # rebuild tables from saved intermediate results
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "code"))

from bml import diversion, elasticities, model_results, tables

INPUTS = ROOT / "inputs"
OUTPUT = ROOT / "output"
INTERMEDIATE = OUTPUT / "intermediate"
STAGES = ("model", "diversion", "elasticities")


def fitted_model_directory(archive: Path, destination: Path) -> Path:
    """Extract the fitted-model archive once; return the folder holding emulator_models/."""
    if not any(destination.rglob("emulator_models")):
        if not archive.exists():
            raise FileNotFoundError(f"Fitted-model archive not found: {archive}")
        with zipfile.ZipFile(archive) as source:
            members = [m for m in source.namelist()
                       if not m.startswith("__MACOSX/") and not Path(m).name.startswith("._")]
            source.extractall(destination, members)
    return next(destination.rglob("emulator_models")).parent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", choices=("all", *STAGES, "tables"), default="all")
    parser.add_argument("--config", type=Path, default=ROOT / "config.json")
    args = parser.parse_args()

    config = json.loads(args.config.read_text())
    shares_csv = INPUTS / "published_product_aggregates.csv"
    tables_dir, figures_dir = OUTPUT / "tables", OUTPUT / "figures"
    stages = STAGES if args.stage == "all" else (args.stage,)
    if args.stage != "tables":
        results = fitted_model_directory(INPUTS / "analysis-results.zip", OUTPUT / "fitted_models")

    for stage in stages:
        start = time.time()
        print(f"[{stage}]", flush=True)
        if stage == "model":
            model_results.run(results, INTERMEDIATE, figures_dir, config["four_product_seed"],
                              config["four_product_power"])
        elif stage == "diversion":
            diversion.run(results, shares_csv, INTERMEDIATE, config["diversion_power"],
                          config["seeds"])
        elif stage == "elasticities":
            elasticities.run(results, shares_csv, INTERMEDIATE, config["elasticity_power"],
                             config["seeds"], config["price_change"])
        print(f"[{stage}] done in {time.time() - start:.0f}s", flush=True)

    if args.stage in ("all", "tables", "model"):
        tables.model_tables(INTERMEDIATE, shares_csv, tables_dir)
    if args.stage in ("all", "tables", "diversion"):
        tables.diversion_tables(INTERMEDIATE, shares_csv, tables_dir)
    if args.stage in ("all", "tables", "elasticities"):
        tables.elasticity_tables(INTERMEDIATE, tables_dir)
    tables.numbers_table(INTERMEDIATE, OUTPUT / "numbers.csv")
    print(f"Outputs written to {OUTPUT}")


if __name__ == "__main__":
    main()
