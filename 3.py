# ================================
# 1. Import Libraries
# ================================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

sns.set(style="whitegrid")

# ================================
# 2. Load Dataset
# ================================
df = pd.read_csv("Market.csv")

print(df.head())
print(df.info())

# ================================
# 3. Data Cleaning
# ================================

# Missing values
print("\nMissing Values:\n", df.isnull().sum())

# Fill missing values
df.fillna(method='ffill', inplace=True)
df.fillna(method='bfill', inplace=True)

# Remove duplicates
df.drop_duplicates(inplace=True)

# ================================
# 4. Basic EDA
# ================================

print("\nStatistical Summary:\n", df.describe())

# ================================
# 5. Identify Key Columns (EDIT HERE)
# ================================
# 👉 CHANGE these based on your dataset columns
sales_col = 'Sales'
profit_col = 'Profit'
category_col = 'Category'
region_col = 'Region'
date_col = 'Order Date'

# Convert date
if date_col in df.columns:
    df[date_col] = pd.to_datetime(df[date_col], errors='coerce')

# ================================
# 6. Sales by Category
# ================================

if category_col in df.columns:
    cat_sales = df.groupby(category_col)[sales_col].sum().sort_values(ascending=False)

    plt.figure(figsize=(10,6))
    sns.barplot(x=cat_sales.values, y=cat_sales.index)
    plt.title("Sales by Category")
    plt.show()

# ================================
# 7. Region-wise Performance
# ================================

if region_col in df.columns:
    region_sales = df.groupby(region_col)[sales_col].sum()

    plt.figure(figsize=(8,5))
    sns.barplot(x=region_sales.index, y=region_sales.values)
    plt.title("Sales by Region")
    plt.xticks(rotation=45)
    plt.show()

# ================================
# 8. Time Series Analysis
# ================================

if date_col in df.columns:
    time_trend = df.groupby(df[date_col].dt.year)[sales_col].sum()

    plt.figure(figsize=(10,5))
    plt.plot(time_trend.index, time_trend.values)
    plt.title("Yearly Sales Trend")
    plt.xlabel("Year")
    plt.ylabel("Sales")
    plt.show()

# ================================
# 9. Profit vs Sales
# ================================

if sales_col in df.columns and profit_col in df.columns:
    plt.figure(figsize=(8,6))
    sns.scatterplot(x=df[sales_col], y=df[profit_col])
    plt.title("Sales vs Profit")
    plt.show()

# ================================
# 10. Correlation Heatmap
# ================================

plt.figure(figsize=(10,6))
sns.heatmap(df.corr(numeric_only=True), annot=True, cmap='coolwarm')
plt.title("Correlation Heatmap")
plt.show()

# ================================
# 11. Outlier Detection (IQR)
# ================================

if sales_col in df.columns:
    Q1 = df[sales_col].quantile(0.25)
    Q3 = df[sales_col].quantile(0.75)
    IQR = Q3 - Q1

    outliers = df[(df[sales_col] < Q1 - 1.5*IQR) | (df[sales_col] > Q3 + 1.5*IQR)]

    print("\nOutliers in Sales:\n", outliers.shape)

# ================================
# 12. Visualization (Extra)
# ================================

# Distribution plot
if sales_col in df.columns:
    plt.figure(figsize=(8,5))
    sns.histplot(df[sales_col], bins=30, kde=True)
    plt.title("Sales Distribution")
    plt.show()

# Boxplot
if sales_col in df.columns:
    plt.figure(figsize=(8,5))
    sns.boxplot(x=df[sales_col])
    plt.title("Sales Boxplot")
    plt.show()

# ================================
# 13. Key Insight
# ================================

print("\n📊 Insight:")
print("Sales and profit trends reveal performance differences across categories and regions.")
print("Certain segments contribute more revenue, while others may show inefficiencies.")