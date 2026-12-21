"""scikit-learn in one script: estimators, preprocessing, Pipeline, cross-validation, grid search, metrics, saving.

`pip install scikit-learn pandas numpy`. No downloads: the data is generated with a fixed seed.
Written against scikit-learn 1.8+/1.10 (newer versions warn that `C` is renamed `alpha`; results are identical).
Each section ends with an assert; the script prints `ok` if all pass.
"""
import io
import numpy as np
import pandas as pd
import joblib
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# ---- 0. A small mixed-type dataset: numeric + categorical columns, some missing values.
rng = np.random.default_rng(0)
n = 600
df = pd.DataFrame({
    "age": rng.integers(18, 70, n).astype(float),
    "income": rng.normal(50_000, 15_000, n),
    "plan": rng.choice(["basic", "plus", "pro"], n, p=[0.5, 0.3, 0.2]),
    "region": rng.choice(["north", "south", "east", "west"], n),
})
logit = 0.04 * (df["age"] - 40) + 0.00004 * (df["income"] - 50_000) + df["plan"].map({"basic": -1, "plus": 0, "pro": 1.5})
df["churned"] = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
df.loc[rng.choice(n, 40, replace=False), "income"] = np.nan          # missing numbers
X, y = df.drop(columns="churned"), df["churned"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, stratify=y, random_state=0)
print("train/test:", X_train.shape, X_test.shape, "| churn rate:", round(y.mean(), 3))
assert X_train.shape[0] == 450 and X_train["income"].isna().any()

# ---- 1. The estimator API: fit / predict / score, and what a fitted model remembers (trailing underscore).
clf = LogisticRegression(max_iter=1000)
numeric = X_train[["age"]].fillna(0)
clf.fit(numeric, y_train)
print("coef_ exists only after fit:", clf.coef_.shape)
assert clf.coef_.shape == (1, 1) and not hasattr(LogisticRegression(), "coef_")

# ---- 2. Preprocessing by column type, glued into one Pipeline (so fitting never touches test data).
pre = ColumnTransformer([
    ("num", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), ["age", "income"]),
    ("cat", OneHotEncoder(handle_unknown="ignore"), ["plan", "region"]),
])
pipe = Pipeline([("pre", pre), ("model", LogisticRegression(max_iter=1000))])
pipe.fit(X_train, y_train)
acc = accuracy_score(y_test, pipe.predict(X_test))
print("pipeline test accuracy:", round(acc, 3))
n_features = pipe.named_steps["pre"].get_feature_names_out().shape[0]
assert n_features == 2 + 3 + 4                                          # 2 numeric + 3 plans + 4 regions
assert acc > 0.55                                                       # signal is weak by design; above chance
# An unseen category at predict time must not crash:
new = pd.DataFrame({"age": [30.0], "income": [np.nan], "plan": ["enterprise"], "region": ["north"]})
assert pipe.predict(new).shape == (1,)

# ---- 3. Cross-validation of the whole pipeline: it is re-fit on each training fold, so preprocessing never sees the validation fold (no leakage).
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc")
print("5-fold AUC:", scores.round(3), "mean", round(scores.mean(), 3))
assert len(scores) == 5 and 0.55 < scores.mean() < 1.0

# ---- 4. Grid search over pipeline step parameters (step__param naming), then compare two model families.
grid = GridSearchCV(pipe, {"model__C": [0.01, 0.1, 1, 10]}, cv=cv, scoring="roc_auc")
grid.fit(X_train, y_train)
print("best C:", grid.best_params_, "cv AUC", round(grid.best_score_, 3))
assert set(grid.best_params_) == {"model__C"} and grid.best_score_ >= scores.mean() - 0.02

rf = clone(pipe).set_params(model=RandomForestClassifier(n_estimators=100, random_state=0))
rf_auc = cross_val_score(rf, X_train, y_train, cv=cv, scoring="roc_auc").mean()
print("random forest AUC:", round(rf_auc, 3), "(logistic:", round(grid.best_score_, 3), ")")
assert 0.5 < rf_auc < 1.0

# ---- 5. Metrics on the held-out test set.
best = grid.best_estimator_
pred = best.predict(X_test)
proba = best.predict_proba(X_test)[:, 1]
cm = confusion_matrix(y_test, pred)
print(classification_report(y_test, pred, digits=3))
print("test AUC:", round(roc_auc_score(y_test, proba), 3))
assert cm.sum() == len(y_test) and cm.shape == (2, 2) and 0.5 < roc_auc_score(y_test, proba) < 1.0

# ---- 6. A custom transformer (fit/transform contract) used inside a pipeline.
class LogIncome(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None): return self
    def transform(self, X):
        X = X.copy(); X["income"] = np.log1p(X["income"]); return X

out = LogIncome().fit_transform(X_train.fillna({"income": 50_000}))
assert np.allclose(out["income"], np.log1p(X_train["income"].fillna(50_000)))

# ---- 7. Save and reload: the whole pipeline (preprocessing + model) is one object.
buf = io.BytesIO()
joblib.dump(best, buf); buf.seek(0)
reloaded = joblib.load(buf)
assert (reloaded.predict(X_test) == pred).all()
print("ok")
