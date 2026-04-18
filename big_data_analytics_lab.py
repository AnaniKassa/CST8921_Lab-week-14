import os
import sys

os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable
os.environ["HADOOP_USER_NAME"] = "kassa"
os.environ["HADOOP_HOME"] = r"C:\hadoop"
os.environ["PATH"] = r"C:\hadoop\bin;" + os.environ["PATH"]

from pyspark.sql.window import Window

from pyspark.sql import SparkSession
from pyspark.sql.types import *
from pyspark.sql import functions as F

# Start Spark
spark = SparkSession.builder \
    .appName("Big Data Analytics Lab") \
    .config("spark.hadoop.fs.defaultFS", "file:///") \
    .config("spark.sql.warehouse.dir", "file:///C:/tmp/spark-warehouse") \
    .getOrCreate()

# =========================
# DATASET
# =========================
transactions = [
    (1,  "T001", "Alice",   "North", "Electronics", 899.99, 2, "2024-01-05 10:30:00", "credit_card"),
    (2,  "T002", "Bob",     "South", "Clothing",     45.00, 3, "2024-01-06 11:00:00", "cash"),
    (3,  "T003", "Charlie", "East",  "Electronics", 199.50, 1, "2024-01-06 14:20:00", "debit_card"),
    (4,  "T004", "Alice",   "North", "Food",          12.50, 5, "2024-01-07 09:15:00", "cash"),
    (5,  "T005", "David",   "West",  "Electronics", 450.00, 1, "2024-01-08 16:45:00", "credit_card"),
    (6,  "T006", "Eve",     "South", "Food",          22.00, 4, "2024-01-08 18:00:00", "credit_card"),
    (7,  "T007", "Frank",   "North", "Clothing",     75.00, 2, "2024-01-09 13:30:00", "debit_card"),
    (8,  "T008", "Grace",   "East",  "Food",          33.00, 3, "2024-01-10 10:00:00", "cash"),
    (9,  "T009", "Heidi",   "West",  "Electronics", 600.00, 1, "2024-02-01 12:00:00", "credit_card"),
    (10, "T010", "Ivan",    "South", "Clothing",    110.00, 2, "2024-02-02 15:30:00", "debit_card"),
    (11, "T011", "Alice",   "North", "Electronics", 250.00, 1, "2024-02-03 09:00:00", "credit_card"),
    (12, "T012", "Bob",     "South", "Food",         18.00, 6, "2024-02-04 17:00:00", "cash"),
    (13, "T013", "Charlie", "East",  "Clothing",     95.00, 1, "2024-02-05 11:45:00", "credit_card"),
    (14, "T014", "David",   "West",  "Food",          8.50, 2, "2024-02-06 08:30:00", "debit_card"),
    (15, "T015", "Eve",     "South", "Electronics", 320.00, 1, "2024-02-07 14:00:00", "credit_card"),
    (16, "T016", "Frank",   "North", "Food",         55.00, 3, "2024-03-01 10:15:00", "cash"),
    (17, "T017", "Grace",   "East",  "Electronics", 780.00, 2, "2024-03-02 16:00:00", "credit_card"),
    (18, "T018", "Heidi",   "West",  "Clothing",    200.00, 1, "2024-03-03 12:30:00", "debit_card"),
    (19, "T019", "Ivan",    "South", "Food",         40.00, 5, "2024-03-04 09:45:00", "cash"),
    (20, "T020", "Alice",   "North", "Electronics", 999.99, 1, "2024-03-05 11:00:00", "credit_card"),
]


schema = StructType([
    StructField("id",             IntegerType(), True),
    StructField("transaction_id", StringType(),  True),
    StructField("customer",       StringType(),  True),
    StructField("region",         StringType(),  True),
    StructField("category",       StringType(),  True),
    StructField("unit_price",     DoubleType(),  True),
    StructField("quantity",       IntegerType(), True),
    StructField("timestamp",      StringType(),  True),
    StructField("payment_method", StringType(),  True),
])

# Create DataFrame
df = spark.createDataFrame(transactions, schema)

# =========================
# BASIC TRANSFORMATION
# =========================

# Convert timestamp
df = df.withColumn("timestamp", F.to_timestamp("timestamp"))

# Add revenue column
df = df.withColumn("revenue", F.col("unit_price") * F.col("quantity"))

df.show()

# =========================
# PART 1 — DESCRIPTIVE
# =========================
print("=== PART 1 ===")
df.groupBy("category").sum("revenue").show()
df.groupBy("region").sum("revenue").show()

# =========================
# PART 2 — DIAGNOSTIC
# =========================
print("=== PART 2 ===")
df = df.withColumn("month", F.month("timestamp"))
df.groupBy("month").sum("revenue").show()

# =========================
# PART 3 — WINDOW FUNCTIONS
# =========================
print("=== PART 3 ===")
window_spec = Window.partitionBy("customer").orderBy("timestamp")

df = df.withColumn(
    "running_total",
    F.sum("revenue").over(window_spec)
)

df = df.withColumn(
    "prev_transaction_revenue",
    F.lag("revenue").over(window_spec)
)

# =========================
# PART 4 — FEATURE ENGINEERING
# =========================
print("=== PART 4 ===")
df = df.withColumn("hour", F.hour("timestamp"))
df = df.withColumn("high_quantity", F.col("quantity") > 3)

# =========================
# PART 5 — RFM
# =========================
print("=== PART 5 ===")
rfm = df.groupBy("customer").agg(
    F.max("timestamp").alias("last_purchase"),
    F.count("*").alias("frequency"),
    F.sum("revenue").alias("monetary")
)
rfm.show()

# =========================
# PART 6 — ANOMALY DETECTION
# =========================
print("=== PART 6 ===")
stats = df.select(
    F.mean("revenue").alias("mean"),
    F.stddev("revenue").alias("std")
).collect()[0]

mean = stats["mean"]
std = stats["std"]

df = df.withColumn(
    "z_score",
    (F.col("revenue") - mean) / std
)

df.filter(F.col("z_score") > 2).show()

# =========================
# PART 7 — SAVE OUTPUT
# =========================
print("=== PART 7 ===")
df.write.mode("overwrite").csv("output_csv/", header=True)
# =========================
# END
# =========================
spark.stop()
