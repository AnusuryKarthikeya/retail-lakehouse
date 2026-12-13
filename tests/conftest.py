import os
import pytest
from pyspark.sql import SparkSession


@pytest.fixture(scope="session")
def spark():
    # Inside Databricks: reuse the existing serverless session
    if "DATABRICKS_RUNTIME_VERSION" in os.environ:
        yield SparkSession.builder.getOrCreate()
        return
    # On GitHub's servers: start a small local Spark
    session = (SparkSession.builder
               .master("local[1]")
               .appName("unit-tests")
               .config("spark.sql.shuffle.partitions", "1")
               .getOrCreate())
    yield session
    session.stop()