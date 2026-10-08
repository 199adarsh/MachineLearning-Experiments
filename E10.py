# Kaggle Dataset: https://www.kaggle.com/datasets/rohitsahoo/sales-forecasting (aggregated monthly to Date, Sales)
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

# 7. Evaluate the forecast
mse = mean_squared_error(test, predictions)
rmse = np.sqrt(mse)
mae = mean_absolute_error(test, predictions)

print("\nModel Evaluation")
print("MSE:", mse)
print("RMSE:", rmse)
print("MAE:", mae)

# 8. Plot actual sales versus forecast sales
plt.figure(figsize=(9, 4))
plt.plot(train.index, train, label="Training Sales")
plt.plot(test.index, test, label="Actual Sales")
plt.plot(test.index, predictions, label="Forecast Sales")
plt.title("Actual vs Forecast Sales")
plt.xlabel("Date")
plt.ylabel("Sales")
plt.legend()
plt.tight_layout()
plt.show()

# 9. Plot forecast residuals
residuals = test - predictions

plt.figure(figsize=(9, 3))
plt.plot(test.index, residuals, label="Forecast Residuals")
plt.axhline(0, linestyle="--")
plt.title("Forecast Residuals")
plt.xlabel("Date")
plt.ylabel("Actual - Forecast")
plt.legend()
plt.tight_layout()
plt.show()

# 10. Refit on all data and forecast the next 12 periods
final_model = ARIMA(series, order=(2, 1, 2)).fit()
future_forecast = final_model.forecast(steps=12)

print("\nNext 12-Period Sales Forecast:")
print(future_forecast)

print("\nExperiment completed successfully.")


# --- Summary ---
# This program forecasts future sales over time using the ARIMA model,
# checks accuracy against past data, and predicts the next 12 periods.
#
# Important Functions:
# - pd.read_csv(parse_dates=["Date"]): Loads sales.csv and reads Date as a real date.
# - adfuller()         : Checks if the sales trend is steady (stationary) over time.
# - iloc[:split] / iloc[split:]: Splits data in time order (first 80% train, last 20% test).
# - ARIMA(order=(2,1,2)).fit(): Learns patterns from past sales data.
# - forecast()         : Predicts test sales and the next 12 future periods.
# - mean_squared_error() / mean_absolute_error(): Measures forecast error.
