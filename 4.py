# ================================
# 1. Import Libraries
# ================================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error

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
df['Date'] = pd.to_datetime(df['Date'], errors='coerce')

print("\nMissing Values:\n", df.isnull().sum())

df = df.ffill()
df = df.bfill()

df.drop_duplicates(inplace=True)
df = df.sort_values('Date')

# ================================
# 4. Basic EDA
# ================================
print("\nStatistical Summary:\n", df.describe())

print("\nSkewness:\n", df[['Open','High','Low','Close','Volume']].skew())

print("\nCorrelation:\n", df[['Open','High','Low','Close','Volume']].corr())

# ================================
# 5. Feature Engineering
# ================================
df['Daily Return'] = (df['Close'] - df['Open']) / df['Open']
df['MA50'] = df['Close'].rolling(50).mean()
df['Year'] = df['Date'].dt.year

# ================================
# 6. Visualizations
# ================================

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

# 3. Volume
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

# ================================
# 7. Correlation Heatmap
# ================================
plt.figure()
sns.heatmap(df[['Open','High','Low','Close','Volume']].corr(), annot=True)
plt.title("Correlation Heatmap")
plt.show()

# ================================
# 8. Outlier Detection (IQR)
# ================================
Q1 = df['Close'].quantile(0.25)
Q3 = df['Close'].quantile(0.75)
IQR = Q3 - Q1

outliers = df[(df['Close'] < Q1 - 1.5*IQR) | (df['Close'] > Q3 + 1.5*IQR)]
print("\nOutliers:", outliers.shape)

# ================================
# 9. Distribution + Boxplot
# ================================
plt.figure()
sns.histplot(df['Close'], bins=30, kde=True)
plt.title("Close Distribution")
plt.show()

plt.figure()
sns.boxplot(x=df['Close'])
plt.title("Boxplot")
plt.show()

# ================================
# 10. Linear Regression
# ================================

# Features and target
X = df[['Open','High','Low','Volume']]
y = df['Close']

# Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Model
model = LinearRegression()
model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)

# Metrics
print("\nModel Performance:")
print("R2 Score:", r2_score(y_test, y_pred))
print("MAE:", mean_absolute_error(y_test, y_pred))

# ================================
# 11. Predicted vs Actual
# ================================
plt.figure()
plt.scatter(y_test, y_pred)
plt.xlabel("Actual")
plt.ylabel("Predicted")
plt.title("Actual vs Predicted")
plt.show()

# ================================
# 12. Final Insights
# ================================
print("\nInsights:")
print("Price trend shows overall market direction.")
print("Moving average smooths fluctuations.")
print("High correlation exists among price features.")
print("Model predicts close price with decent accuracy.")
print("Outliers indicate unusual market movements.")