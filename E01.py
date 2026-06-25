# Kaggle Dataset: https://www.kaggle.com/datasets/camnugent/california-housing-prices
# Experiment 1: Linear Regression for Housing Price Prediction


# Import the required libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score


# Load the housing dataset from housing.csv
df = pd.read_csv("housing.csv")


# Display the first 5 records of the dataset
print("First 5 records:")
print(df.head())


# Display the shape of the dataset
print("\nShape of the dataset:")
print(df.shape)


# Check for missing values in each column
print("\nMissing values in each column:")
print(df.isnull().sum())


# Handle missing values using an appropriate imputation method
# Fill missing numerical values with their median
numeric_columns = df.select_dtypes(include=np.number).columns

for column in numeric_columns:
    df[column] = df[column].fillna(df[column].median())


# Fill missing categorical values with the mode
categorical_columns = df.select_dtypes(include="object").columns

for column in categorical_columns:
    df[column] = df[column].fillna(df[column].mode()[0])


# Convert the categorical column ocean_proximity into numerical values
df = pd.get_dummies(
    df,
    columns=["ocean_proximity"],
    drop_first=True
)


# Separate the input features (X) and target variable (y)
# Target variable: median_house_value
X = df.drop("median_house_value", axis=1)
y = df["median_house_value"]


# Convert Boolean columns created by get_dummies to integers
X = X.astype(float)


# Standardize the input features using StandardScaler
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)


# Split the dataset into training and testing sets
# Use 20% of the data for testing
# Set random_state to 42
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled,
    y,
    test_size=0.20,
    random_state=42
)


# Create a Linear Regression model
model = LinearRegression()


# Train the Linear Regression model using the training data
model.fit(X_train, y_train)


# Predict housing prices for the test data
y_pred = model.predict(X_test)


# Calculate Mean Squared Error (MSE)
mse = mean_squared_error(y_test, y_pred)


# Calculate Root Mean Squared Error (RMSE)
rmse = np.sqrt(mse)


# Calculate R2 Score
r2 = r2_score(y_test, y_pred)


# Display the model performance results
print("\nModel Performance:")
print("Mean Squared Error (MSE):", mse)
print("Root Mean Squared Error (RMSE):", rmse)
print("R2 Score:", r2)


# Display the first 10 actual and predicted house prices
results = pd.DataFrame({
    "Actual Price": y_test.values[:10],
    "Predicted Price": y_pred[:10]
})

print("\nFirst 10 Actual and Predicted House Prices:")
print(results)


# Create a scatter plot of Actual Prices vs Predicted Prices
plt.figure(figsize=(8, 6))
plt.scatter(y_test, y_pred, alpha=0.5)

plt.xlabel("Actual House Prices")
plt.ylabel("Predicted House Prices")
plt.title("Actual vs Predicted House Prices")

plt.tight_layout()
plt.show()


# Calculate residuals
# Residual = Actual Price - Predicted Price
residuals = y_test - y_pred


# Create a residual plot
plt.figure(figsize=(8, 6))
plt.scatter(y_pred, residuals, alpha=0.5)

# Zero reference line
plt.axhline(y=0, linestyle="--")

plt.xlabel("Predicted House Prices")
plt.ylabel("Residuals")
plt.title("Residual Plot")

plt.tight_layout()
plt.show()


# --- Summary ---
# This program predicts house prices using Linear Regression.
# It cleans missing data, converts text columns to numbers, scales values,
# trains the model on 80% of the data, tests on 20%, and plots the results.
#
# Important Functions:
# - pd.read_csv()      : Reads data from housing.csv.
# - fillna()           : Fills missing numbers with median and text with mode.
# - pd.get_dummies()   : Converts 'ocean_proximity' text into 0/1 columns.
# - StandardScaler()   : Scales all features to a similar range.
# - train_test_split() : Splits data into training (80%) and testing (20%).
# - LinearRegression() : Learns the best line to predict house prices.
# - mean_squared_error() / r2_score() : Checks how accurate the predictions are.
# - plt.scatter()      : Draws graphs comparing actual vs predicted prices.