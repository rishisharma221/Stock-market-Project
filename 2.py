import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

# 1. DATA LOADING 
df = pd.read_csv('Market.csv')

# 2. DESCRIBE & INFO 
print("INFO:\n")
print(df.info())

print("\nDESCRIBE:\n")
print(df.describe())

#  3. DATA CLEANING & PREPROCESSING 
df['Date'] = pd.to_datetime(df['Date'])
df = df.sort_values('Date')

# Remove missing values
df = df.dropna()

# 4. EDA 

# Daily Return
df['Daily Return'] = (df['Close'] - df['Open']) / df['Open']

# Moving Average
df['MA50'] = df['Close'].rolling(50).mean()

# 5. OUTLIER ANALYSIS 

# Boxplot for outliers
plt.figure()
sns.boxplot(data=df[['Open','High','Low','Close']])
plt.title("Outlier Detection (Boxplot)")
plt.show()

# 6. CORRELATION HEATMAP
plt.figure()
corr = df[['Open','High','Low','Close','Volume']].corr()
sns.heatmap(corr, annot=True)
plt.title("Correlation Heatmap")
plt.show()

# 7. IQR TESTING 
Q1 = df['Close'].quantile(0.25)
Q3 = df['Close'].quantile(0.75)
IQR = Q3 - Q1

lower = Q1 - 1.5 * IQR
upper = Q3 + 1.5 * IQR

outliers = df[(df['Close'] < lower) | (df['Close'] > upper)]

print("\nIQR Outliers:\n")
print(outliers[['Date','Close']])

#  8. LINEAR REGRESSION MODEL 

# Features and target
X = df[['Open','High','Low','Volume']]
y = df['Close']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Model
model = LinearRegression()
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# 9. PLOT PREDICTED VS ACTUAL 
plt.figure()
plt.scatter(y_test, y_pred)
plt.xlabel("Actual Close Price")
plt.ylabel("Predicted Close Price")
plt.title("Actual vs Predicted")
plt.show()

# 10. 5 VISUALIZATIONS 

# 1. Line chart (Close price)
plt.figure()
plt.plot(df['Date'], df['Close'])
plt.title("Close Price Over Time")
plt.show()

# 2. Moving Average
plt.figure()
plt.plot(df['Date'], df['Close'])
plt.plot(df['Date'], df['MA50'])
plt.title("Moving Average (50 Days)")
plt.show()

# 3. Bar chart (Yearly Volume)
df['Year'] = df['Date'].dt.year
yearly = df.groupby('Year')['Volume'].sum()

plt.figure()
yearly.plot(kind='bar')
plt.title("Yearly Volume")
plt.show()

# 4. Histogram (Daily Return)
plt.figure()
plt.hist(df['Daily Return'])
plt.title("Daily Return Distribution")
plt.show()

# 5. Volume plot
plt.figure()
plt.bar(df['Date'], df['Volume'])
plt.title("Volume Analysis")
plt.show()





