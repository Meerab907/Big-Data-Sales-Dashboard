from pyspark.sql import SparkSession
from pyspark.sql.functions import col, to_date
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.regression import LinearRegression
from pyspark.ml.clustering import KMeans

# ======================
# SPARK SESSION
# ======================

def create_spark_session():
    spark = SparkSession.builder \
        .appName("SalesAnalysis") \
        .getOrCreate()

    return spark


# ======================
# LOAD DATA
# ======================

def load_data(spark):

    # Read CSV safely
    df = spark.read.csv(
        "sales.csv",
        header=True,
        inferSchema=False,
        multiLine=True,
        escape='"'
    )

    return df


# ======================
# PREPROCESSING
# ======================

def preprocess_data(df):

    # Remove null rows
    df = df.dropna()

    # ======================
    # DATE FIX
    # ======================

    df = df.withColumn(
        "Order Date",
        to_date(col("Order Date"), "M/d/yyyy")
    )

    df = df.withColumn(
        "Ship Date",
        to_date(col("Ship Date"), "M/d/yyyy")
    )

    # ======================
    # STRING COLUMNS
    # ======================

    df = df.withColumn(
        "Region",
        col("Region").cast("string")
    )

    df = df.withColumn(
        "Category",
        col("Category").cast("string")
    )

    df = df.withColumn(
        "City",
        col("City").cast("string")
    )

    df = df.withColumn(
        "Product Name",
        col("Product Name").cast("string")
    )

    df = df.withColumn(
        "Customer ID",
        col("Customer ID").cast("string")
    )

    # ======================
    # NUMERIC FIX
    # ======================

    df = df.withColumn(
        "Sales",
        col("Sales").cast("double")
    )

    df = df.withColumn(
        "Profit",
        col("Profit").cast("double")
    )

    df = df.withColumn(
        "Discount",
        col("Discount").cast("double")
    )

    df = df.withColumn(
        "Quantity",
        col("Quantity").cast("int")
    )

    # Revenue = Sales
    df = df.withColumn(
        "Revenue",
        col("Sales")
    )

    # Remove bad rows after casting
    df = df.dropna()

    return df


# ======================
# ML - REGRESSION
# ======================

def train_model(df):

    ml_df = df.select(
        "Quantity",
        "Discount",
        "Revenue"
    ).dropna()

    assembler = VectorAssembler(
        inputCols=[
            "Quantity",
            "Discount"
        ],
        outputCol="features"
    )

    data = assembler.transform(ml_df)

    train_data, test_data = data.randomSplit(
        [0.8, 0.2],
        seed=42
    )

    lr = LinearRegression(
        featuresCol="features",
        labelCol="Revenue"
    )

    model = lr.fit(train_data)

    predictions = model.transform(test_data)

    return predictions


# ======================
# ML - CLUSTERING
# ======================

def customer_segmentation(df):

    seg_df = df.select(
        "Quantity",
        "Discount",
        "Revenue"
    ).dropna()

    assembler = VectorAssembler(
        inputCols=[
            "Quantity",
            "Discount",
            "Revenue"
        ],
        outputCol="features"
    )

    data = assembler.transform(seg_df)

    kmeans = KMeans(
        k=3,
        seed=1
    )

    model = kmeans.fit(data)

    clustered = model.transform(data)

    return clustered

    