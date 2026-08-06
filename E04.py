# Kaggle Dataset: https://www.kaggle.com/datasets/team-ai/spam-text-message-classification
# Step 1: Import the required libraries
import pandas as pd
import re
import matplotlib.pyplot as plt

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, ConfusionMatrixDisplay


# Step 2: Load the email spam dataset
df = pd.read_csv("email_data.csv")


# Step 3: Rename the dataset columns
df.columns = ["label", "message"]


# Step 4: Remove missing values
df = df.dropna()


# Step 5: Clean the email text
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

df["message"] = df["message"].apply(clean_text)


# Step 6: Convert class labels into numeric values
# spam = 1, ham = 0
df["label"] = df["label"].map({"spam": 1, "ham": 0})


# Step 7: Convert text into TF-IDF features
tfidf = TfidfVectorizer()
X = tfidf.fit_transform(df["message"])
y = df["label"]


# Step 8: Split the dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# Step 9: Create the Naïve Bayes classifier
model = MultinomialNB()


# Step 10: Train the model
model.fit(X_train, y_train)


# Step 11: Predict the class labels
y_pred = model.predict(X_test)


# Step 12: Calculate Accuracy, Precision, Recall and F1 Score
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print("Accuracy :", accuracy)
print("Precision:", precision)
print("Recall   :", recall)
print("F1 Score :", f1)


# Step 13: Generate and display the Confusion Matrix using Matplotlib
cm = confusion_matrix(y_test, y_pred)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Ham", "Spam"]
)

disp.plot()
plt.title("Confusion Matrix - Naïve Bayes")
plt.show()


# --- Summary ---
# This program detects whether an email/message is Spam or Ham (not spam)
# using Naive Bayes, then prints accuracy scores and shows a confusion matrix.
#
# Important Functions:
# - pd.read_csv()      : Reads messages and labels from email_data.csv.
# - clean_text()       : Makes text lowercase and removes symbols/extra spaces.
# - map()              : Changes "spam" to 1 and "ham" to 0.
# - TfidfVectorizer()  : Converts words into numbers based on word importance.
# - train_test_split() : Splits data into 80% training and 20% testing.
# - MultinomialNB()    : Trains the Naive Bayes model to classify spam vs ham.
# - accuracy_score() / precision_score() / recall_score() / f1_score():
#   Checks how accurate the spam detector is.
# - ConfusionMatrixDisplay(): Draws the confusion matrix chart.