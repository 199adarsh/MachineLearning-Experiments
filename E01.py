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
