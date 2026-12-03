"""
Combine the per-run CSVs from scripts/train_model.py into one table.

Usage:
    .venv/bin/python scripts/summarise_results.py [--results-dir outputs/results] [--suffix repl] [--mode manual]
Keeps the newest result for each site/model/mode/suffix. Writes <results-dir>/summary.csv.
"""

import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent

p = argparse.ArgumentParser()
p.add_argument("--results-dir", default=str(ROOT / "outputs" / "results"))
p.add_argument("--suffix", default=None)
p.add_argument("--mode", default=None)
args = p.parse_args()

files = sorted(Path(args.results_dir).glob("results_*.csv"))
if not files:
    raise SystemExit(f"No results in {args.results_dir}")
df = pd.concat([pd.read_csv(f).assign(file=f.name) for f in files], ignore_index=True)
if args.suffix:
    df = df[df["suffix"] == args.suffix]
if args.mode:
    df = df[df["mode"] == args.mode]
df = df.sort_values("file").groupby(["site", "model_type", "mode", "suffix"], as_index=False).last()

cols = [c for c in ["model_type", "site", "mode", "status", "prediction_threshold",
                    "precision_test", "recall_test", "f1_test",
                    "table2_precision", "table2_recall", "table2_f1",
                    "shipped_f1_test", "f1_test_diff"] if c in df]
df = df.sort_values(["model_type", "site"])
print(df[cols].to_string(index=False, float_format=lambda x: f"{x:.3f}"))
out = Path(args.results_dir) / "summary.csv"
df.to_csv(out, index=False)
print(f"\nWritten {out}")
