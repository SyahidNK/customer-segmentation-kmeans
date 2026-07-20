# Customer Segmentation using K-Means Clustering

## Project Overview

This project applies K-Means Clustering to segment customers based on:

- Age
- Annual Income
- Spending Score

The objective is to identify customer groups that can help businesses improve marketing strategies and customer targeting.

---

## Dataset

The dataset contains 1,000 customers with the following attributes:

| Feature | Description |
|----------|----------|
| CustomerID | Customer identifier |
| Gender | Customer gender |
| Age | Customer age |
| Annual Income (k$) | Annual income |
| Spending Score (1-100) | Spending score |

---

## Exploratory Data Analysis

The project includes:

- Distribution analysis
- Correlation heatmap
- Outlier detection
- Gender distribution
- Income vs spending visualization

---

## Machine Learning Pipeline

### Data Preprocessing

- Missing value handling
- Label encoding
- Feature scaling
- Feature selection

### Modeling

- K-Means Clustering
- Elbow Method
- Silhouette Score

---

## Streamlit Features

- Interactive dashboard
- Dataset overview
- Cluster visualization
- Single prediction
- Batch prediction
- Download prediction results

---

## Run Locally

Clone repository:

```bash
git clone https://github.com/username/customer-segmentation-kmeans.git
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run application:

```bash
streamlit run app.py
```

---

## Author

Syahid Nur Khomsyi

Bachelor of Data Science

Telkom University Purwokerto

- LinkedIn:
  https://www.linkedin.com/in/syahid-nur-khomsyi/
