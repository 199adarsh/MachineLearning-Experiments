# Experiment 9: NLP Text Classification - IMDb Sentiment Analysis

import os
import re
import sys
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report

DATA_FILE = "IMDB Dataset.csv"


def clean_text(text):
    """Lowercase text and remove HTML tags, unwanted characters, and extra spaces."""
    text = str(text).lower()
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def main():
    if not os.path.exists(DATA_FILE):
        print(f"ERROR: Required dataset '{DATA_FILE}' was not found.")
        print("Place IMDB Dataset.csv beside main.py.")
        sys.exit(1)

    df = pd.read_csv(DATA_FILE)

    required = {"review", "sentiment"}
    if not required.issubset(df.columns):
        print("ERROR: CSV must contain 'review' and 'sentiment' columns.")
        sys.exit(1)

    print("Experiment 9: NLP Sentiment Classification")
    print("Dataset size before cleaning:", df.shape)
    print("Sample records:")
    print(df.head(3).to_string(index=False))

    df = df.dropna(subset=["review", "sentiment"]).copy()
    df["review"] = df["review"].apply(clean_text)
    df["sentiment"] = df["sentiment"].astype(str).str.strip().str.lower()

    df = df[df["sentiment"].isin(["positive", "negative"])]
    df = df[df["review"].str.len() > 0]

    if len(df) < 5 or df["sentiment"].nunique() < 2:
        print("ERROR: Dataset must contain at least 5 valid rows and both sentiment classes.")
        sys.exit(1)

    X = df["review"]
    y = df["sentiment"]

    # Stratification preserves class proportions where possible.
    stratify = y if y.value_counts().min() >= 2 else None

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=stratify
    )

    # TF-IDF and Logistic Regression pipeline
    model = Pipeline([
        ("tfidf", TfidfVectorizer(
            max_features=10000,
            stop_words="english"
        )),
        ("classifier", LogisticRegression(
            max_iter=1000,
            random_state=42
        ))
    ])
