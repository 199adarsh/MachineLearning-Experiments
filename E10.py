# Experiment 10: Sales Forecasting Using ARIMA

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import adfuller
from sklearn.metrics import mean_squared_error, mean_absolute_error

# 1. Load and prepare the dataset
df = pd.read_csv("sales.csv", parse_dates=["Date"])

df = df[["Date", "Sales"]].dropna()
df["Sales"] = pd.to_numeric(df["Sales"], errors="coerce")
df = df.dropna(subset=["Sales"])
df = df.sort_values("Date").set_index("Date")

series = df["Sales"].astype(float)

if len(series) < 10:
    raise ValueError("Dataset must contain at least 10 valid sales records.")

# 2. Visualize historical sales
plt.figure(figsize=(9, 4))
series.plot()
plt.title("Historical Sales")
plt.xlabel("Date")
plt.ylabel("Sales")
plt.tight_layout()
plt.show()

# 3. Check stationarity using the ADF test
adf_result = adfuller(series)

print("ADF Statistic:", adf_result[0])
print("ADF p-value:", adf_result[1])

if adf_result[1] < 0.05:
    print("The series is stationary.")
else:
    print("The series may be non-stationary.")

# 4. Chronological train-test split (80:20)
split = int(len(series) * 0.8)
train = series.iloc[:split]
test = series.iloc[split:]

if len(test) == 0:
    raise ValueError("Not enough data for testing.")

# 5. Fit the ARIMA model
model = ARIMA(train, order=(2, 1, 2))
model_fit = model.fit()

# 6. Forecast the test period
predictions = model_fit.forecast(steps=len(test))
predictions.index = test.index
