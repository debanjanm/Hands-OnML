# Hands-OnML

Applied machine learning with real libraries: how to frame a problem, build a pipeline you can trust, choose and tune a model, explain it, track it and ship it. Each numbered unit is a folder of notebooks that run top to bottom, end sections with asserts, and need no downloads.

For how the algorithms work inside (in plain numpy), see [From-ScratchML](https://github.com/debanjanm/From-ScratchML). NumPy, pandas and Polars are in [Hands-OnProgramming](https://github.com/debanjanm/Hands-OnProgramming); neural networks are in [Hands-OnDL](https://github.com/debanjanm/Hands-OnDL).

## Units

| Unit | You'll learn | Status |
|---|---|---|
| `01_workflow` | Framing a problem, baselines, splits, leakage, metrics, cross-validation | notebook `01-Workflow-Baselines-Leakage-CV` |
| `02_sklearn_core` | Estimator API, `Pipeline`, `ColumnTransformer`, custom transformers, saving models | script `01-Pipelines-And-Model-Selection.py`, notebook `02-Estimators-ColumnTransformer-Persistence` |
| `03_supervised_models` | Linear, trees, SVM, kNN, naive Bayes, calibration, compared on the same data | notebooks `01-Model-Comparison-And-Calibration`, `02-Regression-Linear-Ridge-Lasso` |
| `04_ensembles_and_boosting` | Random forest, gradient boosting, XGBoost, LightGBM, early stopping | notebook `01-Forests-And-Boosting` |
| `05_feature_engineering` | Encoding, scaling, missing values, dates, text, selection, imbalance | notebook `01-Encoding-Missing-Dates-Text-Imbalance` |
| `06_tuning_and_validation` | Grid and random search, Optuna, learning curves, nested and time-aware CV | notebook `01-Search-Nested-CV-Learning-Curves` |
| `07_interpretation` | Permutation importance, partial dependence, SHAP, error analysis | notebook `01-Importance-PDP-SHAP-Errors` |
| `08_unsupervised` | Clustering, PCA, anomaly detection | notebook `01-Clustering-PCA-Anomalies` |
| `09_time_series` | Baselines, lag features, ARIMA and ETS, forecasting validation | notebook `01-Baselines-Lags-ARIMA-ETS` |
| `10_tracking_and_serving` | MLflow runs and registry, serving with FastAPI, drift checks | script `01-MLflow-Tracking.py`, notebook `02-Registry-FastAPI-Drift` |
| `11_scaling_up` | Spark DataFrames and MLlib, Polars lazy queries | script `01-PySpark-DataFrames-MLlib.py`, notebook `02-Polars-Lazy-Queries` |
| `12_projects` | Three end-to-end projects | planned |

## Setup and checking

```bash
pip install -r requirements.txt
python run_notebooks.py            # PASS / SKIP / FAIL per unit; exit code 1 on any FAIL
python run_notebooks.py 02 10      # only paths containing "02" or "10"
python run_notebooks.py --save     # also write fresh outputs back into the notebooks
```

A unit is skipped, not failed, when an optional library is missing or Java is not installed (Spark needs Java 17+). There is no CI; the runner is the check.
