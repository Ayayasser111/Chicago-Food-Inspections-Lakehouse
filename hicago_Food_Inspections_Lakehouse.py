# Databricks notebook source
from pyspark.sql import functions as F
from pyspark.sql import types as T
from pyspark.sql.window import Window

CATALOG = "workspace"
SCHEMA = "chicago_food_assignment"
VOLUME = "lakehouse_files"

DB = f"{CATALOG}.{SCHEMA}"
BASE = f"/Volumes/{CATALOG}/{SCHEMA}/{VOLUME}"

spark.sql(f"CREATE SCHEMA IF NOT EXISTS {DB}")
spark.sql(f"CREATE VOLUME IF NOT EXISTS {DB}.{VOLUME}")

dbutils.fs.mkdirs(f"{BASE}/raw")

print("Spark version:", spark.version)
print("Upload your CSV to:", BASE + "/raw/")

# COMMAND ----------

import json

config = json.loads(
    dbutils.fs.head(f"{BASE}/raw/config.json")
)

CSV_PATH = f"{BASE}/raw/{config['dataset']}"

columns = [
    "inspection_id",
    "dba_name",
    "aka_name",
    "license",
    "facility_type",
    "risk",
    "address",
    "city",
    "state",
    "zip",
    "inspection_date",
    "inspection_type",
    "results",
    "violations",
    "latitude",
    "longitude",
    "location"
]

schema = T.StructType([
    T.StructField(c, T.StringType(), True)
    for c in columns
] + [
    T.StructField(
        "_corrupt_record", T.StringType(), True
    )
])

raw = (
    spark.read
    .option("header", True)
    .option("multiLine", True)
    .option("escape", '"')
    .option("mode", "PERMISSIVE")
    .option("columnNameOfCorruptRecord", "_corrupt_record")
    .schema(schema)
    .csv(CSV_PATH)
)

raw.printSchema()
display(raw.limit(5))

# COMMAND ----------

data = raw.withColumn(
    "parsed_date",
    F.coalesce(
        F.try_to_timestamp(
            F.col("inspection_date"),
            F.lit("MM/dd/yyyy")
        ),
        F.try_to_timestamp(
            F.col("inspection_date"),
            F.lit("yyyy-MM-dd")
        )
    ).cast("date")
)

data = data.withColumn(
    "inspection_year",
    F.year("parsed_date")
)

profile = data.agg(
    F.count("*").alias("total_records"),
    F.min("parsed_date").alias("earliest_date"),
    F.max("parsed_date").alias("latest_date"),
    F.count(
        F.when(F.col("parsed_date").isNull(), 1)
    ).alias("unparsed_dates")
)

display(profile)

# COMMAND ----------

SNAPPY_YEAR = f"{BASE}/parquet_snappy_year"
GZIP_YEAR = f"{BASE}/parquet_gzip_year"
SNAPPY_FLAT = f"{BASE}/parquet_snappy_flat"

(
    data.coalesce(1)
    .write.mode("overwrite")
    .option("compression", "snappy")
    .partitionBy("inspection_year")
    .parquet(SNAPPY_YEAR)
)

(
    data.coalesce(1)
    .write.mode("overwrite")
    .option("compression", "gzip")
    .partitionBy("inspection_year")
    .parquet(GZIP_YEAR)
)

(
    data.coalesce(1)
    .write.mode("overwrite")
    .option("compression", "snappy")
    .parquet(SNAPPY_FLAT)
)

print("All three Parquet versions created.")

# COMMAND ----------

def file_stats(path):
    total_bytes = 0
    total_files = 0

    for item in dbutils.fs.ls(path):
        if item.isDir():
            size, count = file_stats(item.path)
            total_bytes += size
            total_files += count
        elif item.name.endswith((".csv", ".parquet")):
            total_bytes += item.size
            total_files += 1

    return total_bytes, total_files


storage_results = []

for name, path in [
    ("CSV", f"{BASE}/raw"),
    ("Partitioned Snappy", SNAPPY_YEAR),
    ("Partitioned Gzip", GZIP_YEAR),
    ("Unpartitioned Snappy", SNAPPY_FLAT)
]:
    size, files = file_stats(path)

    storage_results.append(
        (name, files, size, round(size / 1048576, 3))
    )

display(spark.createDataFrame(
    storage_results,
    ["Format", "Files", "Bytes", "MiB"]
))

# COMMAND ----------

parquet = spark.read.parquet(SNAPPY_YEAR)
gzip_data = spark.read.parquet(GZIP_YEAR)
flat_data = spark.read.parquet(SNAPPY_FLAT)

YEAR = config["query_year"]

assert parquet.count() == data.count()
assert gzip_data.count() == data.count()
assert flat_data.count() == data.count()


def query1(df):
    return (
        df.groupBy("inspection_year")
        .count()
        .orderBy("inspection_year")
    )


def query2(df):
    return (
        df.filter(F.col("inspection_year") == YEAR)
        .groupBy("results")
        .count()
        .orderBy("results")
    )


def query3(df):
    return (
        df.filter(F.lower(F.trim("results")) == "fail")
        .groupBy("facility_type", "risk")
        .count()
        .orderBy(
            F.desc("count"),
            "facility_type",
            "risk"
        )
        .limit(20)
    )

# COMMAND ----------

import time
import statistics


def compare_queries(name_a, make_a, name_b, make_b):

    # Warm-up and correctness check
    expected = make_a().collect()
    observed = make_b().collect()

    assert expected == observed, "Results do not match!"

    times_a = []
    times_b = []

    for i in range(config["benchmark_repeats"]):

        order = [
            (make_a, times_a),
            (make_b, times_b)
        ]

        if i % 2 == 1:
            order.reverse()

        for make_query, timings in order:

            start = time.perf_counter()
            result = make_query().collect()
            elapsed = time.perf_counter() - start

            assert result == expected
            timings.append(elapsed)

    median_a = statistics.median(times_a)
    median_b = statistics.median(times_b)

    print(name_a, "runs:", times_a)
    print(name_b, "runs:", times_b)

    print(name_a, "median:", round(median_a, 3))
    print(name_b, "median:", round(median_b, 3))

    print("Result rows:", len(expected))
    print("Results match: PASS")

    return median_a, median_b

# COMMAND ----------

for name, query in [
    ("Q1", query1),
    ("Q2", query2),
    ("Q3", query3)
]:

    print("\n", name)

    compare_queries(
        "CSV",
        lambda: query(data),
        "Parquet",
        lambda: query(parquet)
    )

    display(query(parquet))

# COMMAND ----------

print("CSV physical plan")
query2(data).explain("formatted")

print("Parquet physical plan")
query2(parquet).explain("formatted")

# COMMAND ----------

compare_queries(
    "Snappy",
    lambda: query2(parquet),
    "Gzip",
    lambda: query2(gzip_data)
)

# COMMAND ----------

cutoff1 = config["first_batch_cutoff"]
cutoff2 = config["second_batch_cutoff"]

batches = {
    1: parquet.filter(
        (F.col("parsed_date") < cutoff1) |
        F.col("parsed_date").isNull()
    ),

    2: parquet.filter(
        (F.col("parsed_date") >= cutoff1) &
        (F.col("parsed_date") < cutoff2)
    ),

    3: parquet.filter(
        F.col("parsed_date") >= cutoff2
    )
}

for batch_id, batch in batches.items():
    print("Batch", batch_id, "rows:", batch.count())

# COMMAND ----------

def prepare_silver(df):

    clean = (
        df
        .withColumn(
            "inspection_key",
            F.expr("try_cast(inspection_id AS BIGINT)")
        )
        .withColumn(
            "license_number",
            F.expr("try_cast(license AS BIGINT)")
        )
        .withColumn(
            "latitude_num",
            F.expr("try_cast(latitude AS DOUBLE)")
        )
        .withColumn(
            "longitude_num",
            F.expr("try_cast(longitude AS DOUBLE)")
        )
        .withColumn(
            "facility_clean",
            F.when(
                F.length(F.trim("facility_type")) > 0,
                F.initcap(F.trim("facility_type"))
            ).otherwise("Unknown")
        )
        .withColumn(
            "risk_group",
            F.regexp_extract("risk", r"Risk\s+([123])", 1)
        )
        .withColumn(
            "risk_group",
            F.when(
                F.length("risk_group") > 0,
                F.col("risk_group")
            ).otherwise("Unknown")
        )
        .withColumn(
            "outcome",
            F.when(
                F.lower(F.trim("results")).isin(
                    "pass w/ conditions",
                    "pass with conditions"
                ),
                "Pass with Conditions"
            ).otherwise(F.initcap(F.trim("results")))
        )
        .withColumn(
            "violations_clean",
            F.when(
                F.length(F.trim("violations")) > 0,
                F.trim("violations")
            )
        )
        .withColumn(
            "record_hash",
            F.sha2(
                F.to_json(F.struct(*columns)),
                256
            )
        )
    )

    valid_outcomes = [
        "Pass",
        "Fail",
        "Pass with Conditions",
        "Not Ready",
        "No Entry",
        "Out Of Business",
        "Business Not Located"
    ]

    clean = clean.withColumn(
        "review_reason",
        F.when(
            F.col("_corrupt_record").isNotNull(),
            "CSV parse error"
        ).when(
            F.col("inspection_key").isNull() |
            (F.col("inspection_key") <= 0),
            "Invalid inspection ID"
        ).when(
            F.col("parsed_date").isNull(),
            "Invalid inspection date"
        ).when(
            F.col("outcome").isNull() |
            ~F.col("outcome").isin(valid_outcomes),
            "Invalid inspection outcome"
        )
    )

    rejected = clean.filter(
        F.col("review_reason").isNotNull()
    )

    valid = clean.filter(
        F.col("review_reason").isNull()
    ).drop("review_reason")

    window = Window.partitionBy(
        "inspection_key"
    ).orderBy("parsed_date", "record_hash")

    ranked = valid.withColumn(
        "row_number",
        F.row_number().over(window)
    )

    accepted = ranked.filter(
        F.col("row_number") == 1
    ).drop("row_number")

    duplicates = (
        ranked.filter(F.col("row_number") > 1)
        .drop("row_number")
        .withColumn(
            "review_reason",
            F.lit("Duplicate inspection ID")
        )
    )

    rejected = rejected.unionByName(duplicates)

    return accepted, rejected

# COMMAND ----------

BRONZE = f"{DB}.bronze_inspections"
SILVER = f"{DB}.silver_inspections"
QUALITY = f"{DB}.quality_review"


def process_batch(batch_id, initialize=False):

    batch = batches[batch_id].withColumn(
        "batch_id", F.lit(batch_id)
    )

    accepted, rejected = prepare_silver(batch)

    if initialize:

        batch.write.format("delta").mode(
            "overwrite"
        ).saveAsTable(BRONZE)

        accepted.write.format("delta").mode(
            "overwrite"
        ).saveAsTable(SILVER)

        rejected.write.format("delta").mode(
            "overwrite"
        ).saveAsTable(QUALITY)

    else:

        previous_keys = (
            spark.table(SILVER)
            .filter(F.col("batch_id") != batch_id)
            .select("inspection_key")
        )

        cross_batch_duplicates = (
            accepted.join(
                previous_keys,
                "inspection_key",
                "left_semi"
            )
            .withColumn(
                "review_reason",
                F.lit("Duplicate ID from another batch")
            )
        )

        rejected = rejected.unionByName(
            cross_batch_duplicates
        )

        accepted = accepted.join(
            previous_keys,
            "inspection_key",
            "left_anti"
        )

        (
            batch.write.format("delta")
            .mode("overwrite")
            .option("replaceWhere", f"batch_id = {batch_id}")
            .saveAsTable(BRONZE)
        )

        accepted.createOrReplaceTempView(
            "incoming_inspections"
        )

        spark.sql(f"""
            MERGE INTO {SILVER} AS target
            USING incoming_inspections AS source
            ON target.inspection_key = source.inspection_key
            WHEN NOT MATCHED THEN INSERT *
        """)

        (
            rejected.write.format("delta")
            .mode("overwrite")
            .option("replaceWhere", f"batch_id = {batch_id}")
            .saveAsTable(QUALITY)
        )

    print("Completed batch:", batch_id)
    print("Bronze rows:", spark.table(BRONZE).count())
    print("Silver rows:", spark.table(SILVER).count())
    print("Quality review rows:", spark.table(QUALITY).count())

# COMMAND ----------

process_batch(1, initialize=True)
process_batch(2)
process_batch(3)

# COMMAND ----------

def table_version(table):
    return spark.sql(
        f"DESCRIBE HISTORY {table} LIMIT 1"
    ).first()["version"]


before = spark.table(SILVER).count()

old_silver_version = table_version(SILVER)
old_bronze_version = table_version(BRONZE)

process_batch(2)

after = spark.table(SILVER).count()

print("Before replay:", before)
print("After replay:", after)

assert before == after

duplicate_ids = (
    spark.table(SILVER)
    .groupBy("inspection_key")
    .count()
    .filter(F.col("count") > 1)
    .count()
)

assert duplicate_ids == 0


def same_contents(table, old_version):

    old = spark.sql(
        f"SELECT * FROM {table} VERSION AS OF {old_version}"
    )

    current = spark.table(table)

    return (
        old.exceptAll(current).limit(1).count() == 0
        and
        current.exceptAll(old).limit(1).count() == 0
    )


assert same_contents(SILVER, old_silver_version)
assert same_contents(BRONZE, old_bronze_version)

print("Duplicate IDs:", duplicate_ids)
print("Bronze and Silver content parity: PASS")
print("Idempotency test: PASS")

# COMMAND ----------

bronze_count = spark.table(BRONZE).count()
silver_count = spark.table(SILVER).count()
review_count = spark.table(QUALITY).count()

print("Bronze records:", bronze_count)
print("Silver records:", silver_count)
print("Rejected or duplicate records:", review_count)

assert bronze_count == silver_count + review_count

display(
    spark.table(QUALITY)
    .groupBy("review_reason")
    .count()
)

# COMMAND ----------

sample = (
    spark.table(SILVER)
    .select(*spark.table(BRONZE).columns)
    .limit(1)
)

invalid = sample.withColumn(
    "inspection_id", F.lit("-1")
)

test_data = sample.unionByName(
    sample
).unionByName(invalid)

test_clean, test_rejected = prepare_silver(test_data)

print("Accepted synthetic records:", test_clean.count())

display(
    test_rejected.groupBy("review_reason").count()
)

# COMMAND ----------

DEMO = f"{DB}.delta_operations_demo"

spark.sql(f"DROP TABLE IF EXISTS {DEMO}")

spark.sql(f"""
    CREATE TABLE {DEMO} (
        inspection_id BIGINT NOT NULL,
        outcome STRING NOT NULL
    )
    USING DELTA
""")

spark.sql(f"""
    ALTER TABLE {DEMO}
    ADD CONSTRAINT positive_inspection_id
    CHECK (inspection_id > 0)
""")

print("Demo table created.")

# COMMAND ----------

updates = spark.createDataFrame(
    [
        (1, "Pass with Conditions"),
        (3, "Pass")
    ],
    "inspection_id LONG, outcome STRING"
)

updates.createOrReplaceTempView("demo_updates")

display(spark.sql(f"""
    MERGE INTO {DEMO} AS target
    USING demo_updates AS source

    ON target.inspection_id = source.inspection_id

    WHEN MATCHED THEN
        UPDATE SET outcome = source.outcome

    WHEN NOT MATCHED THEN
        INSERT *
"""))

display(spark.table(DEMO))

# COMMAND ----------

spark.table(DEMO).printSchema()

new_data = spark.createDataFrame(
    [(4, "Pass", "New source field")],
    """
    inspection_id LONG,
    outcome STRING,
    source_note STRING
    """
)

(
    new_data.write.format("delta")
    .mode("append")
    .option("mergeSchema", "true")
    .saveAsTable(DEMO)
)

spark.table(DEMO).printSchema()

display(spark.table(DEMO))

# COMMAND ----------

DEMO = f"{DB}.delta_operations_demo"

# Check that the table exists
display(spark.sql(f"DESCRIBE HISTORY {DEMO}"))

# Capture the current version
historical_version = (
    spark.sql(f"DESCRIBE HISTORY {DEMO}")
    .agg(F.min("version").alias("version"))
    .first()["version"]
)

print("Historical version:", historical_version)

# COMMAND ----------

display(spark.sql(f"""
    SELECT *
    FROM {DEMO}
    VERSION AS OF {historical_version}
"""))

# COMMAND ----------

DEMO = f"{DB}.delta_operations_demo"

# 1. Recreate the demonstration table
spark.sql(f"DROP TABLE IF EXISTS {DEMO}")

spark.sql(f"""
    CREATE TABLE {DEMO} (
        inspection_id BIGINT NOT NULL,
        outcome STRING NOT NULL
    )
    USING DELTA
""")

# 2. Add a constraint
spark.sql(f"""
    ALTER TABLE {DEMO}
    ADD CONSTRAINT positive_inspection_id
    CHECK (inspection_id > 0)
""")

# 3. Insert the first record
spark.createDataFrame(
    [(1, "Pass")],
    "inspection_id LONG, outcome STRING"
).write.format("delta").mode("append").saveAsTable(DEMO)

# IMPORTANT: Capture version AFTER first insert
historical_version = (
    spark.sql(f"DESCRIBE HISTORY {DEMO}")
    .first()["version"]
)

print("Historical version:", historical_version)

# 4. Insert a second record
spark.createDataFrame(
    [(2, "Fail")],
    "inspection_id LONG, outcome STRING"
).write.format("delta").mode("append").saveAsTable(DEMO)

# 5. Show historical data
print("HISTORICAL TABLE:")
display(spark.sql(f"""
    SELECT *
    FROM {DEMO}
    VERSION AS OF {historical_version}
"""))

# 6. Show current data
print("CURRENT TABLE:")
display(spark.table(DEMO))

# COMMAND ----------

version_before = table_version(DEMO)

try:
    spark.sql(f"""
        INSERT INTO {DEMO}
        VALUES (-1, 'Fail', 'Invalid test')
    """)

except Exception as error:
    print("Invalid record rejected:")
    print(str(error)[:1500])

assert table_version(DEMO) == version_before

print("Constraint test: PASS")

display(spark.table(DEMO))

# COMMAND ----------

def table_version(table):
    return spark.sql(
        f"DESCRIBE HISTORY {table} LIMIT 1"
    ).first()["version"]

print("table_version function created successfully!")

# COMMAND ----------

print("DEMO version:", table_version(DEMO))

# COMMAND ----------

version_before = table_version(DEMO)

try:
    spark.sql(f"""
        INSERT INTO {DEMO}
        VALUES (-1, 'Fail', 'Invalid test')
    """)

except Exception as error:
    print("Invalid record rejected:")
    print(str(error)[:1500])

assert table_version(DEMO) == version_before

print("Constraint test: PASS")

display(spark.table(DEMO))

# COMMAND ----------

display(
    spark.sql(f"DESCRIBE HISTORY {DEMO}")
)

# COMMAND ----------

silver = spark.table(SILVER)

decisions = [
    "Pass",
    "Fail",
    "Pass with Conditions"
]

kpis = silver.agg(
    F.count("*").alias("total_inspections"),

    F.count(
        F.when(F.col("outcome").isin(decisions), 1)
    ).alias("decision_inspections"),

    F.count(
        F.when(F.col("outcome") == "Pass", 1)
    ).alias("passed"),

    F.count(
        F.when(F.col("outcome") == "Fail", 1)
    ).alias("failed"),

    F.count(
        F.when(
            F.col("outcome") == "Pass with Conditions",
            1
        )
    ).alias("conditional_pass"),

    F.count("violations_clean").alias(
        "reported_violation_text"
    ),

    F.countDistinct(
        F.when(
            F.col("license_number") > 0,
            F.col("license_number")
        )
    ).alias("distinct_licenses")
)

for numerator, name in [
    ("passed", "pass_rate"),
    ("failed", "failure_rate"),
    ("conditional_pass", "conditional_pass_rate")
]:
    kpis = kpis.withColumn(
        name,
        F.round(
            100 * F.col(numerator) /
            F.col("decision_inspections"), 2
        )
    )

kpis.write.format("delta").mode(
    "overwrite"
).saveAsTable(f"{DB}.gold_kpis")

display(kpis)

# COMMAND ----------

silver = silver.withColumn(
    "inspection_month",
    F.trunc("parsed_date", "month")
).withColumn(
    "rule_era",
    F.when(
        F.col("parsed_date") < "2018-07-01",
        "Before July 2018"
    ).otherwise("From July 2018")
)

decision_data = silver.filter(
    F.col("outcome").isin(decisions)
)


def outcome_summary(df, groups):

    return df.groupBy(*groups).agg(
        F.count("*").alias("decisions"),

        F.sum(
            F.when(F.col("outcome") == "Pass", 1)
            .otherwise(0)
        ).alias("passes"),

        F.sum(
            F.when(F.col("outcome") == "Fail", 1)
            .otherwise(0)
        ).alias("failures"),

        F.sum(
            F.when(
                F.col("outcome") == "Pass with Conditions",
                1
            ).otherwise(0)
        ).alias("conditional_passes")
    ).withColumn(
        "failure_rate",
        F.round(
            100 * F.col("failures") /
            F.col("decisions"), 2
        )
    )


monthly = outcome_summary(
    decision_data, ["inspection_month"]
)

risk_summary = outcome_summary(
    decision_data, ["rule_era", "risk_group"]
)

facility_summary = outcome_summary(
    decision_data, ["facility_clean"]
)

for name, df in [
    ("gold_monthly", monthly),
    ("gold_risk", risk_summary),
    ("gold_facility", facility_summary)
]:
    df.write.format("delta").mode(
        "overwrite"
    ).saveAsTable(f"{DB}.{name}")

display(monthly.orderBy("inspection_month"))

display(risk_summary.orderBy(
    "rule_era", F.desc("failure_rate")
))

display(facility_summary.filter(
    F.col("decisions") >= 100
).orderBy(F.desc("failure_rate")).limit(15))

# COMMAND ----------

violations = (
    silver.filter(
        F.col("violations_clean").isNotNull()
    )
    .withColumn(
        "violation_item",
        F.explode(
            F.split("violations_clean", r"\s*\|\s*")
        )
    )
    .withColumn(
        "violation_code",
        F.regexp_extract(
            "violation_item",
            r"^\s*(\d+)\s*\.",
            1
        )
    )
    .filter(F.length("violation_code") > 0)
    .select(
        "inspection_key",
        "rule_era",
        "outcome",
        "violation_code"
    )
    .dropDuplicates([
        "inspection_key", "violation_code"
    ])
)

violation_summary = violations.groupBy(
    "rule_era", "violation_code"
).agg(
    F.count("*").alias("inspections")
)

violation_summary.write.format("delta").mode(
    "overwrite"
).saveAsTable(f"{DB}.gold_violations")

display(
    violation_summary
    .filter(F.col("rule_era") == "Before July 2018")
    .orderBy(F.desc("inspections"))
    .limit(10)
)

display(
    violation_summary
    .filter(F.col("rule_era") == "From July 2018")
    .orderBy(F.desc("inspections"))
    .limit(10)
)

display(
    violations.filter(F.col("outcome") == "Fail")
    .groupBy("rule_era", "violation_code")
    .count()
    .orderBy(F.desc("count"))
    .limit(20)
)

# COMMAND ----------

print("Finding 1: Highest monthly failure rates")

display(
    monthly.filter(F.col("decisions") >= 100)
    .orderBy(F.desc("failure_rate"))
    .limit(5)
)

print("Finding 2: Risk-level failure rates")

display(
    risk_summary.filter(
        (F.col("rule_era") == "From July 2018") &
        (F.col("decisions") >= 100)
    ).orderBy(F.desc("failure_rate"))
)

print("Finding 3: Most frequent violations in failures")

display(
    violations.filter(
        (F.col("rule_era") == "From July 2018") &
        (F.col("outcome") == "Fail")
    )
    .groupBy("violation_code")
    .count()
    .orderBy(F.desc("count"))
    .limit(10)
)

# COMMAND ----------

compare_queries(
    "Unpartitioned Snappy",
    lambda: query2(flat_data),
    "Year-partitioned Snappy",
    lambda: query2(parquet)
)

# COMMAND ----------

print("BEFORE: Unpartitioned Parquet")

query2(flat_data).explain("formatted")

print("AFTER: Year-partitioned Parquet")

query2(parquet).explain("formatted")

# COMMAND ----------

risk_lookup = spark.createDataFrame(
    [
        ("1", "High"),
        ("2", "Medium"),
        ("3", "Low"),
        ("Unknown", "Unknown")
    ],
    ["risk_group", "risk_description"]
)

silver.createOrReplaceTempView("silver_data")
risk_lookup.createOrReplaceTempView("risk_lookup")

sort_merge_sql = """
    SELECT /*+ MERGE(s, r) */
           r.risk_description,
           s.outcome,
           COUNT(*) AS total

    FROM silver_data s

    JOIN risk_lookup r
    ON s.risk_group = r.risk_group

    GROUP BY r.risk_description, s.outcome

    ORDER BY r.risk_description, s.outcome
"""

broadcast_sql = """
    SELECT /*+ BROADCAST(r) */
           r.risk_description,
           s.outcome,
           COUNT(*) AS total

    FROM silver_data s

    JOIN risk_lookup r
    ON s.risk_group = r.risk_group

    GROUP BY r.risk_description, s.outcome

    ORDER BY r.risk_description, s.outcome
"""

compare_queries(
    "Sort-merge join",
    lambda: spark.sql(sort_merge_sql),
    "Broadcast join",
    lambda: spark.sql(broadcast_sql)
)

# COMMAND ----------

print("BEFORE: Sort-merge join")

spark.sql(sort_merge_sql).explain("formatted")

print("AFTER: Broadcast join")

spark.sql(broadcast_sql).explain("formatted")