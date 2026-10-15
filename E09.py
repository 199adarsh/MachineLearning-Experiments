# Kaggle Dataset: https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews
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

    # Train the pipeline
    model.fit(X_train, y_train)

    # Predict test labels
    y_pred = model.predict(X_test)

    # Evaluate model
    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(
        y_test,
        y_pred,
        zero_division=0
    )

    print("\nValid dataset rows:", len(df))
    print("Training rows:", len(X_train))
    print("Testing rows:", len(X_test))
    print("TF-IDF feature extraction: completed")
    print("Logistic Regression training: completed")
    print(f"Accuracy: {accuracy:.4f}")
    print("\nClassification Report:")
    print(report)

    # Save predictions
    pd.DataFrame({
        "review": X_test.reset_index(drop=True),
        "actual_sentiment": y_test.reset_index(drop=True),
        "predicted_sentiment": y_pred
    }).to_csv("predictions.csv", index=False)

    # Save metrics
    with open("metrics.txt", "w", encoding="utf-8") as f:
        f.write(f"Accuracy: {accuracy:.4f}\n")
        f.write("Classification Report:\n")
        f.write(report)

    # Predict sentiment for new reviews
    new_reviews = [
        "This movie was fantastic and I really enjoyed it.",
        "The movie was boring and a complete waste of time."
    ]

    print("\nSentiment Predictions:")

    for review in new_reviews:
        prediction = model.predict([clean_text(review)])[0]
        print("Review:", review)
        print("Predicted sentiment:", prediction.upper())

    print("\nGenerated files: predictions.csv, metrics.txt")


if __name__ == "__main__":
    main()


# --- Summary ---
# This program reads IMDb movie reviews and predicts whether each review is
# positive or negative using TF-IDF and Logistic Regression.
#
# Important Functions:
# - clean_text()       : Lowercases text and removes HTML tags and symbols.
# - train_test_split() : Splits reviews into 80% training and 20% testing.
# - Pipeline()         : Runs two steps together: converts text to numbers
#                        (TfidfVectorizer) and classifies sentiment (LogisticRegression).
# - accuracy_score() / classification_report(): Checks prediction accuracy.
# - main()             : Runs the full flow, saves predictions.csv and metrics.txt,
#                        and tests 2 sample reviews.
