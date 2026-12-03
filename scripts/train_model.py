"""
Train baseline classifiers. Script version of notebooks/training.ipynb.

Runs every combination of the given sites and model types, and writes one results CSV
for each run. Each row compares the test scores with the shipped "final" models and,
for MLP, with Table 2 of the paper.

Changes from the notebook (see CHANGES.md):
- Grid search selects by F1 (paper Sect. 2.4.2), not precision.
- Grid-search thresholds are 0.50-0.70 (paper Sect. 2.4.1), not 0.70-0.85.
- Test-set scores are calculated (evaluate_on_test=True). The notebook saved None.
- --from-shipped uses the settings stored in the shipped models/<SITE>/<model>_model_*_final.joblib.
- Models are saved to outputs/models by default, not to models/.

Usage (run on a compute node, see bash_scripts/train_job.sh):
    .venv/bin/python scripts/train_model.py --site MHD --model-type mlp --from-shipped
    .venv/bin/python scripts/train_model.py --site all --model-type all --from-shipped --save
    .venv/bin/python scripts/train_model.py --site GSN --model-type random_forest --mode grid
"""

import argparse
import sys
import traceback
import warnings
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import pandas as pd

import ml_baselines.features as features_module
from ml_baselines.config import Config
from ml_baselines.features import feature_importance, plot_importance
from ml_baselines.modelling.cv_analysis import load_cv_results, get_top_params, plot_param_effects
from ml_baselines.modelling.predict import load_baseline_model
from ml_baselines.modelling.train import train_baseline_model, train_baseline_model_grid_search

warnings.filterwarnings("ignore")
cfg = Config()

ROOT = Path(__file__).resolve().parent.parent
VALID_MODEL_TYPES = ["mlp", "random_forest", "gradient_boosting"]
SITES = sorted(cfg.site_dict)

# Table 2 of the paper (MLP only): precision, recall, F1 on the test set
TABLE2_MLP = {
    "CGO": (0.711, 0.658, 0.683),
    "CMN": (0.254, 0.355, 0.296),
    "GSN": (0.652, 0.507, 0.570),
    "JFJ": (0.575, 0.661, 0.615),
    "MHD": (0.638, 0.462, 0.536),
    "RPB": (0.490, 0.382, 0.429),
    "SMO": (0.628, 0.626, 0.627),
    "THD": (0.660, 0.405, 0.502),
    "ZEP": (0.817, 0.566, 0.669),
}

# --- Manual training: hyperparameters (same as the notebook; MHD settings) ---
MODEL_PARAMS = {
    "mlp": {
        "hidden_layer_sizes": (64,),
        "activation": "relu",
        "solver": "adam",
        "alpha": 2.5,
        "batch_size": 32,
        "learning_rate": "constant",
        "learning_rate_init": 0.0001,
        "max_iter": 500,
        "shuffle": True,
        "early_stopping": True,
        "validation_fraction": 0.15,
        "n_iter_no_change": 20,
    },
    "random_forest": {
        "n_estimators": 100,
        "criterion": "gini",
        "max_depth": 6,
        "min_samples_split": 15,
        "min_samples_leaf": 20,
        "max_features": "sqrt",
        "bootstrap": True,
        "n_jobs": -1,
        "max_samples": 0.8,
    },
    "gradient_boosting": {
        "loss": "log_loss",
        "learning_rate": 0.05,
        "n_estimators": 100,
        "subsample": 0.6,
        "criterion": "friedman_mse",
        "min_samples_split": 10,
        "min_samples_leaf": 10,
        "min_weight_fraction_leaf": 0.0,
        "max_depth": 4,
        "max_features": "log2",
    },
}

# Manual training: data settings (same as the notebook)
TRAIN_KWARGS = {
    "balance": 0.3,
    "balance_method": "random",
    "undersample": 0,
    "sample_weights": 1.5,
    "normalise_inputs": True,
    "time_shift_hours": [6, 12, 18, 24],
    "prediction_threshold": 0.65,
}

# --- Grid search: hyperparameters to test (same as the notebook) -----------
PARAM_GRIDS = {
    "mlp": {
        "activation": ["relu"],
        "solver": ["adam"],
        "alpha": [1],
        "batch_size": [32],
        "hidden_layer_sizes": [(128,)],
        "learning_rate": ["constant"],
        "learning_rate_init": [0.0001],
        "early_stopping": [True],
        "shuffle": [True],
        "max_iter": [500],
    },
    "random_forest": {
        "n_estimators": [100],
        "criterion": ["gini"],
        "max_depth": [10],
        "min_samples_split": [10],
        "max_features": ["sqrt"],
        "bootstrap": [True],
        "n_jobs": [-1],
    },
    "gradient_boosting": {
        "loss": ["log_loss"],
        "learning_rate": [0.05],
        "n_estimators": [100],
        "subsample": [0.7],
        "criterion": ["friedman_mse"],
        "min_samples_split": [5],
        "min_samples_leaf": [5],
        "max_depth": [5, 8, 10],
        "max_features": ["log2", "sqrt"],
    },
}

# Grid search: data settings to test (same as the notebook)
DATA_KWARGS = {
    "balance": [-1, 0.3],
    "sample_weights": [None, 1.5],
    "normalise_inputs": [False],
    "time_shift_hours": [[6, 12, 18, 24]],
}
# Keys that are also used to load the validation set
VALIDATION_KEYS = ["time_shift_hours", "balance"]

# FIX: the paper tunes for F1. The first metric selects the parameters and threshold.
SCORING = ["f1", "precision", "recall"]
# FIX: the paper reports thresholds of 50-70 %. The notebook used 0.70-0.85.
PREDICTION_THRESHOLDS = [0.5, 0.55, 0.6, 0.65, 0.7]


def load_shipped(site, model_type):
    """Return (model_inputs, scores) of the shipped final model for this site and model type."""
    _, info = load_baseline_model(site, model_type=model_type, suffix="final", verbose=False)
    return info["model_inputs"], info.get("scores", {})


def train(site, model_type, model_params, kw, args):
    """Train one model with fixed settings and return (model, X, y, extra_info)."""
    return train_baseline_model(
        site=site,
        model_type=model_type,
        balance=kw.get("balance", -1),
        balance_method=kw.get("balance_method", "random"),
        undersample=kw.get("undersample", 0),
        sample_weights=kw.get("sample_weights", None),
        normalise_inputs=kw.get("normalise_inputs", False),
        time_shift_hours=kw.get("time_shift_hours", [6, 12, 18, 24]),
        prediction_threshold=kw.get("prediction_threshold", 0.5),
        model_params=model_params,
        return_scores=True,
        return_scaler=True,
        return_inputs=True,
        save_model=args.save,
        save_folder=args.save_folder,
        save_suffix=args.suffix,
        evaluate_on_test=True,  # FIX: notebook used False, so saved test scores were None
        verbose=True,
    )


def run_manual(site, model_type, args):
    if args.from_shipped:
        inputs, _ = load_shipped(site, model_type)
        model_params = inputs["model_params"]
        kw = {k: v for k, v in inputs.items() if k != "model_params"}
        print(f"Using shipped settings: {kw}\nShipped model params: {model_params}")
    else:
        model_params, kw = MODEL_PARAMS[model_type], TRAIN_KWARGS
    return train(site, model_type, model_params, kw, args)


def run_grid(site, model_type, args):
    _, _, best_params, best_kw, _ = train_baseline_model_grid_search(
        site=site,
        model_type=model_type,
        scoring=SCORING,
        param_grid=PARAM_GRIDS[model_type],
        data_kwargs=DATA_KWARGS,
        validation_keys=VALIDATION_KEYS,
        prediction_thresholds=PREDICTION_THRESHOLDS,
        return_cv_scores=True,
        save_cv_scores=True,
        save_cv_scores_folder=args.save_folder,
        save_suffix=args.suffix,
    )

    cv_df = load_cv_results(site=site, save_suffix=args.suffix, model_type=model_type, save_path=args.save_folder)
    print("\nTop parameter sets (F1):")
    print(get_top_params(cv_df, metric="f1").to_string())
    fig, _ = plot_param_effects(cv_df, metric="all")
    save_fig(fig, f"param_effects_{site}_{model_type}_{args.suffix}.png", args)

    # Retrain the winning settings with train_baseline_model, so that the saved model
    # has train/validation/test scores and the same format as the shipped models.
    return train(site, model_type, best_params, best_kw, args)


def save_fig(fig, name, args):
    path = Path(args.out_dir) / "plots" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    print(f"Saved {path}")


def result_row(site, model_type, args, extra_info, status="ok"):
    row = {"site": site, "model_type": model_type, "mode": args.mode,
           "from_shipped": args.from_shipped, "suffix": args.suffix,
           "skip_missing_years": args.skip_missing_years,
           "validation_period": str(cfg.validation_period[site]), "status": status}
    if extra_info is not None:
        row["prediction_threshold"] = extra_info["model_inputs"]["prediction_threshold"]
        for k, v in extra_info["scores"].items():
            row[k] = v
    try:
        _, shipped = load_shipped(site, model_type)
        for m in ("precision", "recall", "f1"):
            row[f"shipped_{m}_test"] = shipped.get(f"{m}_test")
    except FileNotFoundError:
        pass
    if model_type == "mlp":
        for m, v in zip(("precision", "recall", "f1"), TABLE2_MLP[site]):
            row[f"table2_{m}"] = v
    if row.get("f1_test") is not None:
        ref = row.get("table2_f1", row.get("shipped_f1_test"))
        row["f1_test_diff"] = None if ref is None else row["f1_test"] - ref
    return row


def expand(values, valid):
    if "all" in values:
        return list(valid)
    bad = [v for v in values if v not in valid]
    if bad:
        raise SystemExit(f"Not valid: {bad}. Choose from {list(valid)} or 'all'.")
    return values


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--site", nargs="+", default=["MHD"], help=f"one or more of {SITES}, or 'all'")
    p.add_argument("--model-type", nargs="+", default=[cfg.model_type],
                   help=f"one or more of {VALID_MODEL_TYPES}, or 'all'")
    p.add_argument("--mode", default="manual", choices=["manual", "grid"],
                   help="manual: fixed settings; grid: grid search, then retrain the winner")
    p.add_argument("--from-shipped", action="store_true",
                   help="manual mode: use the settings stored in the shipped final model of each site/model")
    p.add_argument("--save", action="store_true", help="save the trained models")
    p.add_argument("--suffix", default="repl",
                   help="file name suffix. 'final' is not allowed: it would shadow the shipped models")
    p.add_argument("--out-dir", default=str(ROOT / "outputs"), help="folder for results and plots")
    p.add_argument("--save-folder", default=None,
                   help="folder for saved models and grid CV results (default: <out-dir>/models)")
    p.add_argument("--importance", action="store_true", help="calculate and plot permutation feature importance")
    p.add_argument("--skip-missing-years", action="store_true",
                   help="skip test years with no features file (RPB 2005, THD 2012). Test scores then exclude them")
    args = p.parse_args()

    if args.suffix == "final":
        p.error("suffix 'final' is reserved for the shipped models")
    if args.from_shipped and args.mode != "manual":
        p.error("--from-shipped is for --mode manual only")
    args.save_folder = args.save_folder or str(Path(args.out_dir) / "models")
    if args.skip_missing_years:
        features_module.cfg.skip_missing_feature_years = True

    sites = expand(args.site, SITES)
    model_types = expand(args.model_type, VALID_MODEL_TYPES)
    results_dir = Path(args.out_dir) / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M")

    rows = []
    for model_type in model_types:
        for site in sites:
            print(f"\n=== {site} / {model_type} / mode {args.mode}"
                  f"{' / from shipped' if args.from_shipped else ''}"
                  f" / validation {cfg.validation_period[site]} ===")
            try:
                run = run_manual if args.mode == "manual" else run_grid
                model, X, y, extra_info = run(site, model_type, args)
                if args.importance:
                    fig, _ = plot_importance(feature_importance(model, X, y, use_permutation=True))
                    save_fig(fig, f"importance_{site}_{model_type}_{args.suffix}.png", args)
                row = result_row(site, model_type, args, extra_info)
            except Exception as e:
                traceback.print_exc()
                row = result_row(site, model_type, args, None, status=f"failed: {e!r}")
            rows.append(row)
            pd.DataFrame([row]).to_csv(
                results_dir / f"results_{site}_{model_type}_{args.mode}_{args.suffix}_{stamp}.csv", index=False)

    df = pd.DataFrame(rows)
    cols = [c for c in ["site", "model_type", "status", "prediction_threshold",
                        "precision_test", "recall_test", "f1_test",
                        "table2_f1", "shipped_f1_test", "f1_test_diff"] if c in df]
    print("\n=== Summary (reference: Table 2 for MLP, else shipped model) ===")
    print(df[cols].to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(f"Results written to {results_dir}")

    if (df["status"] != "ok").any():
        sys.exit(1)


if __name__ == "__main__":
    main()
