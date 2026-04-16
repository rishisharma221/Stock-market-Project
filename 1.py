import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load data
df = pd.read_csv('Market.csv')

# Data cleaning
df['Date'] = pd.to_datetime(df['Date'])
df = df.sort_values('Date')
df = df.dropna()

# ---------------- LINE CHART (Close + Moving Avg) ----------------
df['MA50'] = df['Close'].rolling(50).mean()
df['MA200'] = df['Close'].rolling(200).mean()

plt.figure()
plt.plot(df['Date'], df['Close'])
plt.plot(df['Date'], df['MA50'])
plt.plot(df['Date'], df['MA200'])
plt.title('Close Price with Moving Average')
plt.xlabel('Date')
plt.ylabel('Price')
plt.show()

# ---------------- BAR GRAPH (Yearly Volume) ----------------
df['Year'] = df['Date'].dt.year
yearly = df.groupby('Year')['Volume'].sum()

plt.figure()
yearly.plot(kind='bar')
plt.title('Yearly Volume')
plt.xlabel('Year')
plt.ylabel('Volume')
plt.show()

# ---------------- HEATMAP ----------------
plt.figure()
corr = df[['Open','High','Low','Close','Volume']].corr()
sns.heatmap(corr, annot=True)
plt.title('Correlation Heatmap')
plt.show()

# ---------------- DAILY RETURN ----------------
df['Daily Return'] = (df['Close'] - df['Open']) / df['Open']

plt.figure()
plt.plot(df['Date'], df['Daily Return'])
plt.title('Daily Return')
plt.xlabel('Date')
plt.ylabel('Return')
plt.show()

# ---------------- VOLUME ----------------
plt.figure()
plt.bar(df['Date'], df['Volume'])
plt.title('Volume Analysis')
plt.xlabel('Date')
plt.ylabel('Volume')
plt.show()

# ---------------- SIMPLE OHLC STYLE (instead of candlestick) ----------------
plt.figure()
plt.plot(df['Date'], df['High'])
plt.plot(df['Date'], df['Low'])
plt.title('High vs Low Price Range')
plt.xlabel('Date')
plt.ylabel('Price')
plt.show()

# ---------------- MAX / MIN ----------------
max_price = df['Close'].max()
min_price = df['Close'].min()

max_date = df.loc[df['Close'].idxmax(), 'Date']
min_date = df.loc[df['Close'].idxmin(), 'Date']

print("Max Close:", max_price, "on", max_date)
print("Min Close:", min_price, "on", min_date)