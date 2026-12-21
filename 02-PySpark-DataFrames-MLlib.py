"""PySpark in one script: DataFrames, SQL, and a MLlib regression, checked against scikit-learn.

Needs Java 17+ and `pip install pyspark scikit-learn pandas`. Runs locally (local[2]), no cluster.
"""
from pyspark.sql import SparkSession, functions as F
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.regression import LinearRegression as SparkLR
from sklearn.datasets import load_diabetes
from sklearn.linear_model import LinearRegression as SkLR

spark = SparkSession.builder.master("local[2]").appName("hands-on-ml").config("spark.ui.enabled", "false").getOrCreate()
spark.sparkContext.setLogLevel("ERROR")

# 1. A DataFrame from pandas (Spark evaluates lazily: nothing runs until an action like show/count).
data = load_diabetes(as_frame=True)
pdf = data.frame
df = spark.createDataFrame(pdf)
print("rows:", df.count(), "columns:", len(df.columns))

# 2. Transformations: filter, derive a column, group, aggregate.
df = df.withColumn("older", F.when(F.col("age") > 0, "older").otherwise("younger"))
summary = df.groupBy("older").agg(F.count("*").alias("n"), F.round(F.avg("target"), 1).alias("avg_target"))
summary.show()

# 3. The same query in SQL.
df.createOrReplaceTempView("patients")
sql_summary = spark.sql("SELECT older, COUNT(*) AS n FROM patients GROUP BY older ORDER BY older")
sql_summary.show()

# 4. MLlib: features go into one vector column, then fit.
features = [c for c in pdf.columns if c != "target"]
assembled = VectorAssembler(inputCols=features, outputCol="features").transform(df).select("features", "target")
model = SparkLR(featuresCol="features", labelCol="target", regParam=0.0).fit(assembled)
print("Spark R2:", round(model.summary.r2, 4))

# 5. Check: plain least squares must match scikit-learn.
sk = SkLR().fit(pdf[features], pdf["target"])
print("sklearn R2:", round(sk.score(pdf[features], pdf["target"]), 4))

assert df.count() == len(pdf) == sum(r["n"] for r in summary.collect())
assert {r["older"]: r["n"] for r in summary.collect()} == {r["older"]: r["n"] for r in sql_summary.collect()}
assert abs(model.summary.r2 - sk.score(pdf[features], pdf["target"])) < 1e-6
assert all(abs(a - b) < 1e-4 for a, b in zip(model.coefficients.toArray(), sk.coef_))
print("ok")
spark.stop()
