import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

from pyspark.sql.functions import sum, col
from sales_analysis import *

# ======================
# PAGE CONFIG
# ======================

st.set_page_config(layout="wide")
st.title("📊 Superstore Sales Dashboard")

# ======================
# SPARK
# ======================

spark = create_spark_session()
df = load_data(spark)
df = preprocess_data(df)

# ======================
# SIDEBAR FILTERS
# ======================

st.sidebar.header("Filters")

regions = df.select("Region").distinct().toPandas()["Region"]
selected_region = st.sidebar.selectbox("Select Region", regions)

df = df.filter(df["Region"] == selected_region)

# ✅ SAFE DATE FILTER
dates = df.select("Order Date").dropna().toPandas()

min_date = dates["Order Date"].min()
max_date = dates["Order Date"].max()

start_date, end_date = st.sidebar.date_input(
    "Select Date Range",
    [min_date, max_date]
)

df = df.filter((col("Order Date") >= str(start_date)) &
               (col("Order Date") <= str(end_date)))

# ======================
# METRICS
# ======================

total_revenue = df.select(sum("Revenue")).toPandas().iloc[0, 0]
orders = df.count()
customers = df.select("Customer ID").distinct().count()

col1, col2, col3 = st.columns(3)
col1.metric("💰 Revenue", int(total_revenue))
col2.metric("📦 Orders", orders)
col3.metric("👥 Customers", customers)

st.markdown("---")

pdf = df.toPandas()

# ======================
# CATEGORY REVENUE
# ======================

st.subheader("📦 Revenue by Category")

cat_data = pdf.groupby("Category")["Revenue"].sum().reset_index()

fig1, ax1 = plt.subplots()
sns.barplot(data=cat_data, x="Category", y="Revenue", ax=ax1)
plt.xticks(rotation=45)
st.pyplot(fig1)

# ======================
# TOP PRODUCTS (FIXED)
# ======================

st.subheader("🏆 Top Products")

top_products = pdf.groupby("Product Name")["Quantity"] \
    .sum().sort_values(ascending=False).head(10)

st.dataframe(top_products)

# ======================
# TOP CITIES
# ======================

st.subheader("🌆 Top 5 Cities")

city_data = pdf.groupby("City")["Revenue"] \
    .sum().sort_values(ascending=False).head(5).reset_index()

fig2, ax2 = plt.subplots()
sns.barplot(data=city_data, x="City", y="Revenue", ax=ax2)
plt.xticks(rotation=45)
st.pyplot(fig2)

# ======================
# PROFIT VS REVENUE
# ======================

st.subheader("📈 Profit vs Revenue")

fig3, ax3 = plt.subplots()
sns.scatterplot(data=pdf, x="Revenue", y="Profit", ax=ax3)
st.pyplot(fig3)

# ======================
# SALES OVER TIME
# ======================

st.subheader("📅 Sales Over Time")

time_data = pdf.groupby("Order Date")["Revenue"].sum().reset_index()

fig4, ax4 = plt.subplots()
sns.lineplot(data=time_data, x="Order Date", y="Revenue", ax=ax4)
plt.xticks(rotation=45)
st.pyplot(fig4)

# ======================
# GROWTH RATE
# ======================

st.subheader("📈 Revenue Growth")

time_data["Growth"] = time_data["Revenue"].pct_change()

fig5, ax5 = plt.subplots()
sns.lineplot(data=time_data, x="Order Date", y="Growth", ax=ax5)
st.pyplot(fig5)

# ======================
# ML - REGRESSION
# ======================

st.subheader("🤖 Revenue Prediction")

predictions = train_model(df)

st.dataframe(predictions.select(
    "Quantity", "Discount", "Revenue", "prediction"
).limit(10).toPandas())

# ======================
# ML - CLUSTERING
# ======================

st.subheader("👥 Customer Segmentation")

clustered = customer_segmentation(df)

st.dataframe(clustered.select(
    "Quantity", "Revenue", "prediction"
).limit(10).toPandas())

# ======================
# FOOTER
# ======================

st.markdown("---")
st.markdown("Built using PySpark + Streamlit + ML 🚀")