import pandas as pd
import os
import sys
import statistics
import time
import matplotlib.pyplot as plt
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import (
    DoubleType, IntegerType, StringType, StructField, StructType
)

os.makedirs("charts", exist_ok=True)
os.makedirs("output_parquet", exist_ok=True)
os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

spark = (
    SparkSession.builder
    .appName("INFT4836_Group7_PaymentAnalytics")
    .master("local[*]")
    .config("spark.sql.shuffle.partitions", "8")
    .config("spark.driver.memory", "4g")
    .getOrCreate()
)
spark.sparkContext.setLogLevel("WARN")
print(f"Spark UI available at: {spark.sparkContext.uiWebUrl}")

# 1. Explicit Schema & Data Quality Audit
paysim_schema = StructType([
    StructField("tx_id", StringType(), False),
    StructField("step", IntegerType(), False),
    StructField("type", StringType(), False),
    StructField("amount", DoubleType(), False),
    StructField("nameOrig", StringType(), True),
    StructField("oldbalanceOrg", DoubleType(), True),
    StructField("newbalanceOrig", DoubleType(), True),
    StructField("nameDest", StringType(), True),
    StructField("oldbalanceDest", DoubleType(), True),
    StructField("newbalanceDest", DoubleType(), True),
    StructField("isFraud", IntegerType(), False),
    StructField("isFlaggedFraud", IntegerType(), False),
])

df_pay = spark.read.csv("data/paysim_with_id.csv", header=True, schema=paysim_schema).cache()
df_json = spark.read.json("data/gateway_events.jsonl")
df_raw_log = spark.read.text("data/service_errors.log")

total_count = df_pay.count()
null_amounts = df_pay.filter(F.col("amount").isNull() | (F.col("amount") < 0)).count()
print(f"\n--- DATA QUALITY AUDIT ---")
print(f"Total PaySim Records: {total_count:,} | Invalid/Negative Amounts: {null_amounts}")

# 2. Regex Parsing of Unstructured Text Logs
df_parsed_logs = df_raw_log.select(
    F.regexp_extract("value", r"tx_id=(\S+)", 1).alias("tx_id"),
    F.regexp_extract("value", r"step=(\d+)", 1).cast("int").alias("log_step"),
    F.regexp_extract("value", r"code=(\S+)", 1).alias("extracted_error_code"),
    F.regexp_extract("value", r"^(INFO|ERROR)", 1).alias("log_level"),
)

# 3. Join PaySim + JSON Events + Parsed Logs & Save Parquet
df_joined = (
    df_json.join(df_pay, on=["tx_id", "step"], how="inner")
    .join(df_parsed_logs, on="tx_id", how="inner")
)
df_joined.toPandas().to_parquet("output_parquet/curated_transactions.parquet", index=False)
print("Saved curated Parquet to: output_parquet/curated_transactions.parquet")

# 4. RQ1: PaySim Transaction Patterns & Fraud Rates
rq1 = (
    df_pay.groupBy("type")
    .agg(
        F.count("*").alias("tx_count"),
        F.round(F.avg("amount"), 2).alias("avg_amount"),
        F.sum("isFraud").alias("fraud_count"),
        F.round((F.sum("isFraud") / F.count("*")) * 100, 4).alias("fraud_rate_pct"),
    )
    .orderBy(F.desc("tx_count"))
)
print("\n--- RQ1: PAYSIM TRANSACTION PATTERNS ---")
rq1.show(truncate=False)
rq1_pd = rq1.toPandas()

# Hourly volume bursts (for Chart 2)
hourly_pd = df_pay.groupBy("step").count().orderBy("step").toPandas()

# 5. RQ2: Generated Log Reliability Scenarios (Error Rate & p50/p95 Latency)
rq2 = (
    df_joined.groupBy("endpoint")
    .agg(
        F.count("*").alias("sample_requests"),
        F.round(
            F.avg(F.when(F.col("http_status") >= 400, 1).otherwise(0)) * 100, 2
        ).alias("error_rate_pct"),
        F.round(F.expr("percentile_approx(latency_ms, 0.50)"), 2).alias("p50_latency_ms"),
        F.round(F.expr("percentile_approx(latency_ms, 0.95)"), 2).alias("p95_latency_ms"),
    )
    .orderBy(F.desc("error_rate_pct"))
)
print("\n--- RQ2: GENERATED LOG RELIABILITY ---")
rq2.show(truncate=False)
rq2_pd = rq2.toPandas()

# 6. RQ3: Unstructured Log Mining (Regex Accuracy vs. Generator Labels)
total_logs = df_joined.count()
exact_matches = df_joined.filter(F.col("extracted_error_code") == F.col("true_error_code")).count()
regex_acc = (exact_matches / total_logs) * 100
print(f"\n--- RQ3: REGEX EXTRACTION ACCURACY ---")
print(f"Matched {exact_matches:,} / {total_logs:,} ({regex_acc:.2f}%)")

# 7. RQ4: Benchmark RDD vs DataFrame vs Spark SQL (1 Warmup + 3 Timed Runs)
df_pay.createOrReplaceTempView("paysim_view")
rdd_pay = df_pay.select("type", "step", "amount").rdd

def run_rdd():
    return (
        rdd_pay.map(lambda r: ((r["type"], r["step"]), (1, r["amount"])))
        .reduceByKey(lambda a, b: (a[0] + b[0], a[1] + b[1]))
        .count()
    )

def run_df():
    return (
        df_pay.groupBy("type", "step")
        .agg(F.count("*").alias("cnt"), F.sum("amount").alias("tot"))
        .count()
    )

def run_sql():
    return spark.sql(
        "SELECT type, step, COUNT(*) AS cnt, SUM(amount) AS tot "
        "FROM paysim_view GROUP BY type, step"
    ).count()

# Warm-up
c_rdd, c_df, c_sql = run_rdd(), run_df(), run_sql()
assert c_rdd == c_df == c_sql, f"Mismatch! {c_rdd}, {c_df}, {c_sql}"
print(f"\n--- RQ4: SPARK BENCHMARK (Group Count = {c_df:,}, all 3 APIs match) ---")

print("\nDataFrame Physical Plan (explain):")
df_pay.groupBy("type", "step").agg(F.count("*"), F.sum("amount")).explain()

timings = {"RDD reduceByKey": [], "DataFrame groupBy": [], "Spark SQL": []}
for run_idx in range(1, 4):
    for name, fn in [("RDD reduceByKey", run_rdd), ("DataFrame groupBy", run_df), ("Spark SQL", run_sql)]:
        t0 = time.perf_counter()
        fn()
        dt = time.perf_counter() - t0
        timings[name].append(dt)
        print(f"Run {run_idx} | {name:18s}: {dt:.3f}s")

medians = {k: round(statistics.median(v), 3) for k, v in timings.items()}
print("Median Runtimes (s):", medians)

# 8. Generate 4 Clean Charts for Slides
plt.style.use("seaborn-v0_8-whitegrid")

# Chart 1: Fraud Rate by Transaction Type
fig, ax = plt.subplots(figsize=(8, 4.5))
ax.bar(rq1_pd["type"], rq1_pd["fraud_rate_pct"], color="#8B1E3F")
ax.set_title("PaySim Labeled Fraud Rate (%) by Transaction Type", fontweight="bold")
ax.set_ylabel("Fraud Rate (%)")
ax.set_xlabel("Transaction Type")
plt.tight_layout()
plt.savefig("charts/1_fraud_rate_by_type.png", dpi=200)
plt.close()

# Chart 2: Hourly Volume Bursts
fig, ax = plt.subplots(figsize=(8, 4.5))
ax.plot(hourly_pd["step"], hourly_pd["count"], color="#1F4E78", linewidth=1.2)
ax.set_title("PaySim Transaction Volume Across 744 Simulation Steps", fontweight="bold")
ax.set_ylabel("Transactions per Step")
ax.set_xlabel("Simulation Step (Hour)")
plt.tight_layout()
plt.savefig("charts/2_hourly_volume_bursts.png", dpi=200)
plt.close()

# Chart 3: Endpoint p95 Latency & Error Rate
fig, ax1 = plt.subplots(figsize=(8, 4.5))
x = range(len(rq2_pd))
ax1.bar(x, rq2_pd["p95_latency_ms"], width=0.45, color="#2E75B6", label="p95 Latency (ms)")
ax1.set_ylabel("p95 Latency (ms)", color="#2E75B6")
ax1.set_xticks(list(x))
ax1.set_xticklabels(rq2_pd["endpoint"], rotation=15)
ax2 = ax1.twinx()
ax2.plot(list(x), rq2_pd["error_rate_pct"], color="#C00000", marker="o", linewidth=2, label="Error Rate (%)")
ax2.set_ylabel("Error Rate (%)", color="#C00000")
ax1.set_title("Generated Logs: Endpoint p95 Latency vs. Error Rate", fontweight="bold")
plt.tight_layout()
plt.savefig("charts/3_endpoint_latency_errors.png", dpi=200)
plt.close()

# Chart 4: Spark API Benchmark Medians
fig, ax = plt.subplots(figsize=(7, 4.5))
names = list(medians.keys())
vals = list(medians.values())
bars = ax.bar(names, vals, color=["#D95F02", "#1B9E77", "#7570B3"])
ax.set_title("Spark Median Runtime: RDD vs. DataFrame vs. Spark SQL", fontweight="bold")
ax.set_ylabel("Median Runtime (seconds)")
for bar, v in zip(bars, vals):
    ax.text(bar.get_x() + bar.get_width() / 2, v + 0.05, f"{v}s", ha="center", fontweight="bold")
plt.tight_layout()
plt.savefig("charts/4_spark_benchmark.png", dpi=200)
plt.close()

print("\nAll 4 charts saved in ./charts/!")
input("Open the Spark UI URL printed above to take screenshots, then press Enter to exit...")
spark.stop()