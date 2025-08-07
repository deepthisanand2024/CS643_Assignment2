from pyspark.sql import SparkSession
from pyspark.ml.feature import VectorAssembler, StringIndexer
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.evaluation import MulticlassClassificationEvaluator
import sys, os

if len(sys.argv) != 3:
    print("Usage: spark-submit train_emr.py <training_data_path> <model_output_dir>")
    sys.exit(1)

training_path = sys.argv[1]
model_output = sys.argv[2]

spark = SparkSession.builder.appName("WineQualityTrainingEMR").getOrCreate()
df = spark.read.csv(training_path, header=True, inferSchema=True)

feature_cols = [col for col in df.columns if col != "quality"]
assembler = VectorAssembler(inputCols=feature_cols, outputCol="features")
df = assembler.transform(df)

indexer = StringIndexer(inputCol="quality", outputCol="label")
df = indexer.fit(df).transform(df)

train_df, val_df = df.randomSplit([0.8, 0.2], seed=42)
lr = LogisticRegression(featuresCol="features", labelCol="label", maxIter=100)
model = lr.fit(train_df)

predictions = model.transform(val_df)
evaluator = MulticlassClassificationEvaluator(labelCol="label", predictionCol="prediction", metricName="f1")
f1_score = evaluator.evaluate(predictions)
print(f"✅ Training complete. F1 Score = {f1_score:.4f}")

try:
    model.write().overwrite().save(model_output)
    print(f"✅ Model saved to {model_output}")
except Exception as e:
    local_path = os.path.join(os.getcwd(), "wine_model_local")
    print(f"⚠️ Failed to save to {model_output}, saving locally at {local_path} instead. Error: {e}")
    model.write().overwrite().save(local_path)

spark.stop()
