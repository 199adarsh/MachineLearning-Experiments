import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, roc_curve, confusion_matrix
)

# 1. Load Data
df = pd.read_csv("Telco-Customer-Churn.csv")

print("First 5 Rows:")
print(df.head())
print("\nDataset Shape:", df.shape)

# 2. Preprocess Data
df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"].astype(str).str.strip(),
    errors="coerce"
)

print("\nMissing Values:")
print(df.isnull().sum())

df.dropna(inplace=True)
df.drop("customerID", axis=1, inplace=True)
df = pd.get_dummies(df, drop_first=True)

print("\nProcessed Data:")
print(df.head())
print("\nProcessed Shape:", df.shape)

print("\nChurn Distribution:")
print(df["Churn_Yes"].value_counts())

# 3. Split Data
X = df.drop("Churn_Yes", axis=1)
y = df["Churn_Yes"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("\nTraining Samples:", len(X_train))
print("Testing Samples:", len(X_test))

# 4. Train Decision Tree
dt = DecisionTreeClassifier(
    max_depth=5,
    min_samples_leaf=10,
    random_state=42
)
dt.fit(X_train, y_train)

dt_pred = dt.predict(X_test)
dt_prob = dt.predict_proba(X_test)[:, 1]

# 5. Train Random Forest
rf = RandomForestClassifier(
    n_estimators=100,
    max_depth=12,
    min_samples_leaf=5,
    random_state=42
)
rf.fit(X_train, y_train)

rf_pred = rf.predict(X_test)
rf_prob = rf.predict_proba(X_test)[:, 1]

# 6. Evaluation
def evaluate(name, model, pred, prob):
    train_acc = accuracy_score(
        y_train, model.predict(X_train)
    )
    test_acc = accuracy_score(y_test, pred)
    precision = precision_score(
        y_test, pred, zero_division=0
    )
    recall = recall_score(
        y_test, pred, zero_division=0
    )
    f1 = f1_score(y_test, pred, zero_division=0)
    auc = roc_auc_score(y_test, prob)

    print("\n==========", name, "==========")
    print("Accuracy :", round(test_acc, 4))
    print("Precision:", round(precision, 4))
    print("Recall   :", round(recall, 4))
    print("F1 Score :", round(f1, 4))
    print("ROC-AUC  :", round(auc, 4))
    print("Confusion Matrix:\n", confusion_matrix(y_test, pred))
    print("Training Accuracy:", round(train_acc, 4))
    print("Testing Accuracy :", round(test_acc, 4))
    print("Train-Test Gap   :", round(train_acc - test_acc, 4))

    return [
        name, train_acc, test_acc, precision,
        recall, f1, auc
    ]
