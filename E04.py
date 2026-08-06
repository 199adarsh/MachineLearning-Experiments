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
