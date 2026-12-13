from pyspark.sql import DataFrame, functions as F
from pyspark.sql.window import Window


def standardize_orders(df: DataFrame) -> DataFrame:
    """Rename raw columns, fix data types, trim text.
    try_cast returns null for bad values instead of failing (ANSI mode)."""
    return df.select(
        F.expr("try_cast(o_orderkey AS BIGINT)").alias("order_key"),
        F.expr("try_cast(o_custkey AS BIGINT)").alias("customer_key"),
        F.upper(F.trim(F.col("o_orderstatus"))).alias("order_status"),
        F.expr("try_cast(o_totalprice AS DECIMAL(18,2))").alias("total_price"),
        F.expr("try_cast(o_orderdate AS DATE)").alias("order_date"),
        F.trim(F.col("o_orderpriority")).alias("order_priority"),
        F.col("_ingested_at"),
    )


def add_quality_flags(df: DataFrame) -> DataFrame:
    """Add dq_issues: a comma list of broken rules. Empty string = clean row."""
    issues = F.concat_ws(
        ",",
        F.when(F.col("order_key").isNull(), F.lit("missing_order_key")),
        F.when(F.col("customer_key").isNull(), F.lit("missing_customer_key")),
        F.when(F.col("total_price") < 0, F.lit("negative_price")),
        F.when(F.col("order_date").isNull(), F.lit("bad_order_date")),
    )
    return df.withColumn("dq_issues", issues)


def split_valid_invalid(df: DataFrame):
    """Return (valid_rows, invalid_rows)."""
    valid = df.filter(F.col("dq_issues") == "").drop("dq_issues")
    invalid = df.filter(F.col("dq_issues") != "")
    return valid, invalid


def deduplicate_latest(df: DataFrame, key_col: str, order_col: str) -> DataFrame:
    """Keep one row per key: the one with the highest order_col."""
    w = Window.partitionBy(key_col).orderBy(F.col(order_col).desc())
    return (df.withColumn("_rn", F.row_number().over(w))
              .filter(F.col("_rn") == 1)
              .drop("_rn"))


def standardize_customers(df: DataFrame) -> DataFrame:
    return df.select(
        F.col("c_custkey").cast("bigint").alias("customer_key"),
        F.trim(F.col("c_name")).alias("customer_name"),
        F.upper(F.trim(F.col("c_mktsegment"))).alias("market_segment"),
        F.col("c_nationkey").cast("int").alias("nation_key"),
    )


def daily_revenue_by_segment(orders: DataFrame, customers: DataFrame) -> DataFrame:
    """Gold report: orders and revenue per day per market segment."""
    return (orders.join(customers, on="customer_key", how="inner")
                  .groupBy("order_date", "market_segment")
                  .agg(F.count("order_key").alias("order_count"),
                       F.sum("total_price").alias("revenue")))