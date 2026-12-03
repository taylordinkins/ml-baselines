# CHANGES

Changes in this fork, relative to upstream `openghg/ml-baselines` (commit `a9ae187`).
Open issues are in [ISSUES.md](ISSUES.md).

| ID | Date | File(s) | Change | Reason |
|----|------|---------|--------|--------|
| C1 | 2026-12-03 | `ml_baselines/config.py`, `README.md`, local `config.json` | Default `model_type` `"MLPClassifier"` → `"mlp"` | `train.py` accepts only `mlp`, `random_forest`, `gradient_boosting`. The old default stopped the notebooks. |
| C2 | 2026-12-03 | `data/site_info.json` | `validation_period` `[2020, 2020]` → `[2020, 2021]`, all 9 sites | Paper Sect. 2.3 uses 2020–2021. With 2021 removed from the test set, MHD/GSN/CGO test scores match Table 2 exactly. |
| C3 | 2026-12-03 | `scripts/train_model.py` (new) | Script version of `notebooks/training.ipynb`. The notebook is not changed. | Reproducible runs on compute nodes. Contains C4–C6. |
| C4 | 2026-12-03 | `scripts/train_model.py` | Grid search `scoring=["f1", "precision", "recall"]` (was precision first) | The first metric selects the hyperparameters and threshold. The paper (Sect. 2.4.2) tunes for F1. |
| C5 | 2026-12-03 | `scripts/train_model.py` | Grid-search thresholds `[0.5, 0.55, 0.6, 0.65, 0.7]` (was 0.5, 0.7–0.85) | Paper Sect. 2.4.1: thresholds 50–70 %. Shipped models use 0.5–0.7. |
| C6 | 2026-12-03 | `scripts/train_model.py` | `evaluate_on_test=True`. The grid winner is retrained with `train_baseline_model`. | The notebook saved `None` test scores. Now every saved model has train/val/test scores. |
| C7 | 2026-12-03 | `scripts/train_model.py` | `--from-shipped`: use the settings stored in `models/<SITE>/<model>_model_*_final.joblib`. `--site` and `--model-type` take several values or `all`. Writes one results CSV per run, with Table 2 (MLP) and shipped-model scores for comparison. | The notebook settings are for MHD only. Each site/model in the paper has its own settings. |
| C8 | 2026-12-03 | `ml_baselines/modelling/predict.py` | `load_baseline_model` maps module `_loss` → `sklearn._loss._loss` before loading. | The 9 shipped gradient-boosting models (scikit-learn 1.8.0) failed to load: `No module named '_loss'`. |
| C9 | 2026-12-03 | `bash_scripts/` (new), `features_job.sh` moved here | `train_job.sh`: Slurm array job, one task per site/model (default 27 tasks, `--from-shipped`). | Retraining on `hdr` compute nodes. |
| C10 | 2026-12-03 | `scripts/summarise_results.py` (new), `.gitignore` | Combines the results CSVs into `outputs/results/summary.csv`. Default output folder is `outputs/` (git-ignored). | One table for comparing with the paper. Keeps `models/` for the shipped models only. |
| C11 | 2026-12-03 | `ml_baselines/features.py`, `ml_baselines/config.py`, `scripts/train_model.py`, `bash_scripts/train_job.sh` | Opt-in skip of years with no features file: `open_features(skip_missing_years=...)`, config `skip_missing_feature_years` (default False), `--skip-missing-years`, `SKIP_MISSING=1`. Training/validation years are never skipped. Default behaviour is not changed. | I10: RPB 2005 and THD 2012 have no ERA5 data, so RPB/THD could not run. |
| C12 | 2026-12-03 | `bash_scripts/train_job.sh` | One task per site on a full node (48 cores); the models of a site run side by side. Thread limits per model, incl. `LOKY_MAX_CPU_COUNT`. | HDR nodes are allocated whole. `LOKY_MAX_CPU_COUNT` also limits scikit-learn `n_jobs=-1`. |

## Verification

| Date | Check | Result |
|------|-------|--------|
| 2026-12-03 | `scripts/train_model.py --site MHD --mode manual` (after C1, C2) | Test P/R/F1 = 0.638 / 0.462 / 0.536. Table 2: 0.638 / 0.462 / 0.536. |
| 2026-12-03 | `train_model.py --site CMN --model-type mlp gradient_boosting --from-shipped` | MLP 0.254 / 0.355 / 0.296 (= Table 2). GB F1 0.338 (= shipped). |
| 2026-12-03 | `train_job.sh`, job 695856, `--from-shipped`, uncommitted changes on `a9ae187` | MLP: 7/7 sites = Table 2 (3 dp). GB: 6/7 = shipped, ZEP +0.002. RF: −0.003 to +0.011 (I11). RPB, THD failed: missing features (I10). |
| 2026-12-03 | Supplement Tables S2–S10 vs shipped models (all 27) | 6 setting differences (I12). Shipped scores = Table 2, S5, S8. |
| 2026-12-03 | `train_job.sh`, job 695869, RPB + THD, `SKIP_MISSING=1`, commit `52cb5bb` (was `f4a1aa7` before history rewrite) | MLP and GB: retrained = shipped model on the same reduced test set (exact). Difference from paper only from the skipped year: MLP RPB F1 +0.002, THD −0.005; GB RPB +0.004, THD −0.003. RF: does not match shipped (I11). |
| — | `--mode grid` | Not run yet. |
