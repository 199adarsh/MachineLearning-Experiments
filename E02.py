# Kaggle Dataset: https://www.kaggle.com/datasets/blastchar/telco-customer-churn
import os, pandas as pd, matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, roc_curve, confusion_matrix

dataset_file = "Telco-Customer-Churn.csv"
df = pd.read_csv(dataset_file)
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
df = df.dropna()
df = pd.get_dummies(df, drop_first=True)

X = df.drop("Churn_Yes", axis=1)
y = df["Churn_Yes"]
if "customerID" in X.columns: X = X.drop("customerID", axis=1)

scaler = StandardScaler()
X = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

accuracy = accuracy_score(y_test, y_pred)
print("Accuracy:", accuracy)

precision = precision_score(y_test, y_pred)
print("Precision:", precision)

recall = recall_score(y_test, y_pred)
print("Recall:", recall)

f1 = f1_score(y_test, y_pred)
print("F1 Score:", f1)

roc_auc = roc_auc_score(y_test, y_prob)
print("ROC-AUC Score:", roc_auc)

fpr, tpr, thresholds = roc_curve(y_test, y_prob)
print("\nFalse Positive Rate:", fpr)
print("True Positive Rate:", tpr)

plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, label="Logistic Regression")
plt.plot([0, 1], [0, 1], linestyle="--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()
plt.savefig("roc.png")
plt.close()

cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6, 5))
plt.matshow(cm, cmap=plt.cm.Blues)
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.savefig("confusion_matrix.png")
plt.close()

print("\n----- Final Results -----")
print("Accuracy :", accuracy)
print("Precision:", precision)
print("Recall   :", recall)
print("F1 Score :", f1)
print("ROC-AUC  :", roc_auc)


# --- Summary ---
# This program predicts whether a telecom customer will leave (churn) or stay
# using Logistic Regression, then prints scores and saves result charts.
#
# Important Functions:
# - pd.read_csv()       : Reads data from Telco-Customer-Churn.csv.
# - pd.to_numeric()     : Converts TotalCharges text into numbers.
# - dropna()            : Removes rows that have missing values.
# - pd.get_dummies()    : Converts text columns into 0/1 columns.
# - StandardScaler()    : Scales all features to a similar range.
# - train_test_split()  : Splits data into 80% training and 20% testing.
# - LogisticRegression(): Trains a binary (Yes/No) classification model.
# - accuracy_score() / precision_score() / recall_score() / f1_score() / roc_auc_score():
#   Measures how well the model predicts customer churn.
# - roc_curve() / confusion_matrix(): Builds data for ROC and matrix charts.