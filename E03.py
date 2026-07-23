# Kaggle Dataset: https://www.kaggle.com/datasets/blastchar/telco-customer-churn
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

dt_results = evaluate("Decision Tree", dt, dt_pred, dt_prob)
rf_results = evaluate("Random Forest", rf, rf_pred, rf_prob)

# 7. Compare Models
results = pd.DataFrame(
    [dt_results, rf_results],
    columns=[
        "Model", "Train Accuracy", "Test Accuracy",
        "Precision", "Recall", "F1 Score", "ROC-AUC"
    ]
)

print("\n========== MODEL COMPARISON ==========")
print(results.round(4).to_string(index=False))

print("\n========== INTERPRETATION ==========")

if rf_results[6] > dt_results[6]:
    print("Random Forest has better ROC-AUC.")
else:
    print("Decision Tree has equal or better ROC-AUC.")

if rf_results[2] > dt_results[2]:
    print("Random Forest has better test accuracy.")
else:
    print("Decision Tree has equal or better test accuracy.")

if dt_results[1] - dt_results[2] > 0.10:
    print("Decision Tree shows a large train-test gap.")
else:
    print("Decision Tree has a smaller train-test gap.")

if rf_results[1] - rf_results[2] > 0.10:
    print("Random Forest shows a large train-test gap.")
else:
    print("Random Forest has a smaller train-test gap.")

# 8. Feature Importance Graph
importance = rf.feature_importances_
features = X.columns
indices = np.argsort(importance)[::-1]

plt.figure(figsize=(14, 7))
plt.bar(range(len(features)), importance[indices])
plt.xticks(
    range(len(features)),
    features[indices],
    rotation=90
)
plt.xlabel("Features")
plt.ylabel("Importance")
plt.title("Random Forest Feature Importances")
plt.tight_layout()
plt.savefig("feature_importance.png", dpi=150)
plt.show()
plt.close()

print("\nTop 10 Important Features:")
for i in indices[:10]:
    print(features[i], ":", round(importance[i], 4))

# 9. ROC Curves
dt_fpr, dt_tpr, _ = roc_curve(y_test, dt_prob)
rf_fpr, rf_tpr, _ = roc_curve(y_test, rf_prob)

plt.figure(figsize=(8, 6))
plt.plot(
    dt_fpr, dt_tpr,
    label="Decision Tree (AUC = {:.2f})".format(dt_results[6])
)
plt.plot(
    rf_fpr, rf_tpr,
    label="Random Forest (AUC = {:.2f})".format(rf_results[6])
)
plt.plot([0, 1], [0, 1], "k--", label="Random Classifier")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curves")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("roc_curves.png", dpi=150)
plt.show()
plt.close()


# --- Summary ---
# This program predicts customer churn using two models (Decision Tree and
# Random Forest), compares their accuracy, and saves importance and ROC charts.
#
# Important Functions:
# - pd.read_csv()           : Reads data from Telco-Customer-Churn.csv.
# - pd.to_numeric()         : Converts TotalCharges to numbers; dropna() removes blanks.
# - pd.get_dummies()        : Converts text columns into 0/1 columns.
# - train_test_split()      : Splits data into 80% training and 20% testing.
# - DecisionTreeClassifier(): Trains a single tree model to predict churn.
# - RandomForestClassifier(): Trains 100 trees together for better accuracy.
# - evaluate()              : Prints accuracy, precision, recall, F1, and ROC-AUC.
# - roc_curve()             : Compares both models on an ROC graph.
