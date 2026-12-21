# Hands-OnML
Classic machine learning algorithms implemented with NumPy, alongside scikit-learn versions for comparison.

- Regression: linear, ridge, lasso, logistic
- Trees and margins: decision tree, SVM
- Neighbors and clustering: kNN, k-means
- Dimensionality reduction: PCA

## Library tutorials
- `02-PySpark-DataFrames-MLlib.py`: Spark DataFrames, SQL and MLlib regression, asserted against scikit-learn (needs Java 17+, `pip install pyspark scikit-learn pandas`).
- `02-MLflow-Tracking.py`: log params and metrics per run, save and reload a model, pick the best run (`pip install mlflow scikit-learn`; tracks to a local SQLite file).

Each script ends with asserts and prints `ok`; run with `python <script>`.
