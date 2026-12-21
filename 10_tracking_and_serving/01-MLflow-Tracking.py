"""MLflow in one script: log params and metrics, save a model, reload it, compare runs.

`pip install mlflow scikit-learn`. Tracks to a local SQLite file (mlflow.db), so there is no server to start.
View the runs afterwards with: mlflow ui --backend-store-uri sqlite:///mlflow.db
"""
import tempfile, os
import mlflow
import mlflow.sklearn
import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split

workdir = tempfile.mkdtemp()
mlflow.set_tracking_uri(f"sqlite:///{os.path.join(workdir, 'mlflow.db')}")
# Without artifact_location MLflow writes models to ./mlruns in the current folder, even with a SQLite store.
exp_id = mlflow.create_experiment("ridge-alpha-sweep", artifact_location=os.path.join(workdir, "artifacts"))
mlflow.set_experiment(experiment_id=exp_id)

X, y = load_diabetes(return_X_y=True)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=0)

# 1. One run per setting: params in, metric out, model saved as an artifact.
results = {}
for alpha in (0.001, 0.1, 1.0, 10.0):
    with mlflow.start_run(run_name=f"alpha={alpha}") as run:
        model = Ridge(alpha=alpha).fit(X_tr, y_tr)
        rmse = float(np.sqrt(mean_squared_error(y_te, model.predict(X_te))))
        mlflow.log_param("alpha", alpha)
        mlflow.log_metric("rmse", rmse)
        mlflow.sklearn.log_model(model, name="model")
        results[run.info.run_id] = (alpha, rmse)
        print(f"alpha={alpha:<6} rmse={rmse:.3f}")

# 2. Query the runs back and pick the best.
runs = mlflow.search_runs(order_by=["metrics.rmse ASC"])
best = runs.iloc[0]
print("best run: alpha =", best["params.alpha"], " rmse =", round(best["metrics.rmse"], 3))

# 3. Reload the best model from the tracking store and use it.
loaded = mlflow.sklearn.load_model(f"runs:/{best['run_id']}/model")
pred = loaded.predict(X_te)

# Checks
assert len(runs) == 4
assert abs(best["metrics.rmse"] - min(r for _, r in results.values())) < 1e-9
assert abs(np.sqrt(mean_squared_error(y_te, pred)) - best["metrics.rmse"]) < 1e-9
print("ok")
