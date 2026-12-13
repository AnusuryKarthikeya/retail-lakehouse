import datetime as dt
from decimal import Decimal

from pyspark.sql import Row
from pyspark.testing import assertDataFrameEqual

from retail.transformations import (
    standardize_orders, add_quality_flags, split_valid_invalid,
    deduplicate_latest, daily_revenue_by_segment,
)

RAW_SCHEMA = ("o_orderkey string, o_custkey string, o_orderstatus string, "
              "o_totalprice string, o_orderdate string, o_orderpriority string, "
              "_ingested_at timestamp")
TS = dt.datetime(2026, 1, 1, 6, 0)


def test_standardize_orders_fixes_types_and_names(spark):
    # Arrange: raw values arrive as text, like bronze
    raw = spark.createDataFrame(
        [("1", "10", " o ", "100.50", "1995-01-15", " 1-URGENT ", TS)], RAW_SCHEMA)
    # Act
    actual = standardize_orders(raw)
    # Assert
    expected = [Row(order_key=1, customer_key=10, order_status="O",
                    total_price=Decimal("100.50"), order_date=dt.date(1995, 1, 15),
                    order_priority="1-URGENT", _ingested_at=TS)]
    assertDataFrameEqual(actual, expected)


def test_bad_values_become_null_not_errors(spark):
    raw = spark.createDataFrame(
        [("x", "y", "O", "abc", "not-a-date", "1", TS)], RAW_SCHEMA)
    actual = standardize_orders(raw).select("order_key", "customer_key",
                                            "total_price", "order_date")
    assertDataFrameEqual(actual, [Row(order_key=None, customer_key=None,
                                      total_price=None, order_date=None)])


def test_quality_flags_catch_each_rule(spark):
    raw = spark.createDataFrame([
        ("1", "10", "O", "100", "1995-01-15", "1", TS),      # clean
        ("2", None, "O", "100", "1995-01-15", "1", TS),      # missing customer
        ("3", "10", "O", "-5", "1995-01-15", "1", TS),       # negative price
        ("4", "10", "O", "100", "not-a-date", "1", TS),      # bad date
    ], RAW_SCHEMA)
    actual = add_quality_flags(standardize_orders(raw)).select("order_key", "dq_issues")
    expected = [Row(order_key=1, dq_issues=""),
                Row(order_key=2, dq_issues="missing_customer_key"),
                Row(order_key=3, dq_issues="negative_price"),
                Row(order_key=4, dq_issues="bad_order_date")]
    assertDataFrameEqual(actual, expected)


def test_split_valid_invalid(spark):
    raw = spark.createDataFrame([
        ("1", "10", "O", "100", "1995-01-15", "1", TS),
        ("2", None, "O", "100", "1995-01-15", "1", TS),
    ], RAW_SCHEMA)
    valid, invalid = split_valid_invalid(add_quality_flags(standardize_orders(raw)))
    assertDataFrameEqual(valid.select("order_key"), [Row(order_key=1)])
    assertDataFrameEqual(invalid.select("order_key"), [Row(order_key=2)])
    assert "dq_issues" not in valid.columns


def test_deduplicate_keeps_latest(spark):
    df = spark.createDataFrame([
        (1, "old", dt.datetime(2026, 1, 1)),
        (1, "new", dt.datetime(2026, 1, 2)),
        (2, "only", dt.datetime(2026, 1, 1)),
    ], "order_key bigint, value string, _ingested_at timestamp")
    actual = deduplicate_latest(df, "order_key", "_ingested_at").select("order_key", "value")
    assertDataFrameEqual(actual, [Row(order_key=1, value="new"),
                                  Row(order_key=2, value="only")])


def test_daily_revenue_by_segment(spark):
    orders = spark.createDataFrame([
        (1, 10, Decimal("100.00"), dt.date(1995, 1, 1)),
        (2, 10, Decimal("50.00"), dt.date(1995, 1, 1)),
        (3, 20, Decimal("30.00"), dt.date(1995, 1, 1)),
        (4, 99, Decimal("999.00"), dt.date(1995, 1, 1)),   # unknown customer: dropped
    ], "order_key bigint, customer_key bigint, total_price decimal(18,2), order_date date")
    customers = spark.createDataFrame(
        [(10, "BUILDING"), (20, "MACHINERY")], "customer_key bigint, market_segment string")
    actual = daily_revenue_by_segment(orders, customers).select(
        "order_date", "market_segment", "order_count", "revenue")
    expected = [Row(order_date=dt.date(1995, 1, 1), market_segment="BUILDING",
                    order_count=2, revenue=Decimal("150.00")),
                Row(order_date=dt.date(1995, 1, 1), market_segment="MACHINERY",
                    order_count=1, revenue=Decimal("30.00"))]
    assertDataFrameEqual(actual, expected)