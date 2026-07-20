import streamlit as st
import pandas as pd
import numpy as np
import pickle

import plotly.express as px
import plotly.graph_objects as go

# ==========================================
# PAGE CONFIG
# ==========================================

st.set_page_config(
    page_title="Customer Segmentation",
    page_icon="🛍️",
    layout="wide"
)

# ==========================================
# LOAD MODEL
# ==========================================

@st.cache_resource
def load_model():

    with open("model/kmeans_model.pkl", "rb") as f:
        model = pickle.load(f)

    with open("model/scaler.pkl", "rb") as f:
        scaler = pickle.load(f)

    return model, scaler


model, scaler = load_model()

# ==========================================
# LOAD DATA
# ==========================================

@st.cache_data
def load_data():

    df = pd.read_csv("data/customer_cluster.csv")

    return df


df = load_data()

# ==========================================
# HEADER
# ==========================================

st.title("🛍️ Customer Segmentation Dashboard")

st.markdown("""
Segmentasi pelanggan menggunakan **K-Means Clustering**
berdasarkan:

- Age
- Annual Income
- Spending Score
""")

# ==========================================
# SIDEBAR
# ==========================================

st.sidebar.header("About Project")

st.sidebar.info("""
Dataset: Store Customers

Algorithm:
- K-Means Clustering
- StandardScaler

Features:

- Age
- Annual Income
- Spending Score
""")

# ==========================================
# SINGLE PREDICTION
# ==========================================

st.divider()

st.subheader("🎯 Predict Customer Cluster")

col1, col2, col3 = st.columns(3)

with col1:

    age = st.slider(
        "Age",
        18,
        80,
        35
    )

with col2:

    income = st.slider(
        "Annual Income",
        15.0,
        145.0,
        50.0
    )

with col3:

    spending = st.slider(
        "Spending Score",
        1,
        100,
        50
    )

if st.button("Predict Cluster"):

    sample = np.array([[
        age,
        income,
        spending
    ]])

    sample_scaled = scaler.transform(sample)

    cluster = model.predict(
        sample_scaled
    )[0]

    st.success(
        f"Customer belongs to Cluster {cluster}"
    )

# ==========================================
# BATCH PREDICTION
# ==========================================

st.divider()

st.subheader("📂 Batch Prediction")

uploaded_file = st.file_uploader(

    "Upload CSV",

    type=["csv"]

)

if uploaded_file:

    batch = pd.read_csv(
        uploaded_file
    )

    features = batch[
        [
            "Age",
            "Annual Income (k$)",
            "Spending Score (1-100)"
        ]
    ]

    scaled = scaler.transform(
        features
    )

    batch["Cluster"] = model.predict(
        scaled
    )

    st.dataframe(batch)

    csv = batch.to_csv(
        index=False
    )

    st.download_button(

        "Download Result",

        csv,

        "cluster_result.csv",

        "text/csv"
    )

# ==========================================
# CLUSTER INTERPRETATION
# ==========================================

st.divider()

st.subheader("📌 Cluster Interpretation")

c1, c2 = st.columns(2)

with c1:

    st.info(
        """
        🟢 Cluster 0

        Wealthy but Frugal Seniors

        - Very high income
        - Very low spending
        - Senior customers
        - Highly selective buyers
        """
    )

    st.success(
        """
        🔵 Cluster 1

        Regular Customers

        - Average income
        - Average spending
        - Middle-aged customers
        - Stable purchasing behavior
        """
    )

with c2:

    st.warning(
        """
        🟠 Cluster 2

        Careful Customers

        - High income
        - Low spending
        - Mature customers
        - Prefer planned purchases
        """
    )

    st.error(
        """
        🔴 Cluster 3

        Young Impulsive Customers

        - Young customers
        - Lower income
        - High spending
        - More spontaneous purchases
        """
    )

# ==========================================
# DATA OVERVIEW
# ==========================================

st.divider()

st.subheader("📊 Dataset Overview")

col1, col2, col3 = st.columns(3)

col1.metric(
    "Total Customers",
    len(df)
)

col2.metric(
    "Average Income",
    f"{df['Annual Income (k$)'].mean():.1f} k$"
)

col3.metric(
    "Average Spending",
    f"{df['Spending Score (1-100)'].mean():.1f}"
)

st.dataframe(df.head())

# ==========================================
# CLUSTER VISUALIZATION
# ==========================================

st.divider()

st.subheader("📈 Customer Distribution")

fig = px.scatter(

    df,

    x="Annual Income (k$)",

    y="Spending Score (1-100)",

    color="Cluster",

    size="Age",

    hover_data=["CustomerID"]

)

st.plotly_chart(
    fig,
    use_container_width=True
)