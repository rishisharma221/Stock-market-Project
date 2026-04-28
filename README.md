# Project-Stock-market-analysis


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error

from scipy.stats import ttest_ind

sns.set(style="whitegrid")


df = pd.read_csv("Market.csv")

print(df.head())
print(df.info())

# Data Cleaning

df['Date'] = pd.to_datetime(df['Date'], errors='coerce')

print("\nMissing Values:\n", df.isnull().sum())

df = df.ffill()
df = df.bfill()

df.drop_duplicates(inplace=True)
df = df.sort_values('Date')


# Basic EDA
print("\nStatistical Summary:\n", df.describe())

print("\nSkewness:\n", df[['Open','High','Low','Close','Volume']].skew())

print("\nCorrelation:\n", df[['Open','High','Low','Close','Volume']].corr())


# Feature Engineering

df['Daily Return'] = (df['Close'] - df['Open']) / df['Open']
df['MA50'] = df['Close'].rolling(50).mean()
df['Year'] = df['Date'].dt.year


# Visualizations

# 1. Close Price Trend
plt.figure()
plt.plot(df['Date'], df['Close'])
plt.title("Close Price Trend")
plt.show()

# 2. Moving Average
plt.figure()
plt.plot(df['Date'], df['Close'])
plt.plot(df['Date'], df['MA50'])
plt.title("Moving Average (50 Days)")
plt.show()

# 3. Volume Analysis
plt.figure()
plt.bar(df['Date'], df['Volume'])
plt.title("Volume Analysis")
plt.show()

# 4. Daily Return
plt.figure()
plt.plot(df['Date'], df['Daily Return'])
plt.title("Daily Return")
plt.show()

# 5. Yearly Volume
yearly = df.groupby('Year')['Volume'].sum()
plt.figure()
yearly.plot(kind='bar')
plt.title("Yearly Volume")
plt.show()


#Correlation Heatmap

plt.figure()
sns.heatmap(df[['Open','High','Low','Close','Volume']].corr(), annot=True)
plt.title("Correlation Heatmap")
plt.show()


# Outlier Detection (IQR)

Q1 = df['Close'].quantile(0.25)
Q3 = df['Close'].quantile(0.75)
IQR = Q3 - Q1

outliers = df[(df['Close'] < Q1 - 1.5*IQR) | (df['Close'] > Q3 + 1.5*IQR)]
print("\nOutliers:", outliers.shape)


# Distribution + Boxplot
plt.figure()
sns.histplot(df['Close'], bins=30, kde=True)
plt.title("Close Distribution")
plt.show()

plt.figure()
sns.boxplot(x=df['Close'])
plt.title("Boxplot")
plt.show()


# T-TEST (Year Comparison)

years = df['Year'].dropna().unique()

if len(years) >= 2:
    year1 = years[0]
    year2 = years[1]

    group1 = df[df['Year'] == year1]['Daily Return'].dropna()
    group2 = df[df['Year'] == year2]['Daily Return'].dropna()

    t_stat, p_value = ttest_ind(group1, group2)

    print(f"\nT-Test between {year1} and {year2}")
    print("T-statistic:", t_stat)
    print("P-value:", p_value)

    if p_value < 0.05:
        print("Result: Significant difference between years")
    else:
        print("Result: No significant difference")
else:
    print("Not enough years for T-test")


# Linear Regression

X = df[['Open','High','Low','Volume']]
y = df['Close']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("\nModel Performance:")
print("R2 Score:", r2_score(y_test, y_pred))
print("MAE:", mean_absolute_error(y_test, y_pred))


#  Predicted vs Actual

plt.figure()
plt.scatter(y_test, y_pred)
plt.xlabel("Actual")
plt.ylabel("Predicted")
plt.title("Actual vs Predicted")
plt.show()


# Final Insights

print("\nInsights:")
print("Price trend shows overall market direction.")
print("Moving average smooths fluctuations.")
print("Strong correlation exists among price variables.")
print("T-test compares returns between years.")
print("Model predicts close price with reasonable accuracy.")
