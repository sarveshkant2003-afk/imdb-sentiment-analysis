"""
Step 2: train and compare classic text classifiers, then pick the best one.

Models (all scikit-learn, all fast on a laptop CPU):
  1. Bag-of-Words  + Multinomial Naive Bayes   (simplest baseline)
  2. TF-IDF (1-2 grams) + Multinomial Naive Bayes
  3. TF-IDF (1-2 grams) + Logistic Regression
  4. TF-IDF (1-2 grams) + Linear SVM

Each model's key hyper-parameter is tuned with 5-fold cross-validation on the training set only;
the 20% test set is touched exactly once, at the end.

Outputs: models/best_model.pkl, results/metrics.csv, results/*.png
"""
import pickle
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parent.parent
DATA_FILE = ROOT / "data" / "reviews_clean.csv"
MODEL_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
SEED = 42



def tfidf() -> TfidfVectorizer:
    """Unigrams + bigrams so phrases like "not good" become features.
    Stop-words are kept on purpose: "not" and "no" carry sentiment."""
    return TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_df=0.9,
                           max_features=200_000, sublinear_tf=True)


def build_candidates() -> dict:
    """Each entry: (pipeline, small parameter grid for 5-fold CV)."""
    return {
        "BoW + Naive Bayes": (
            Pipeline([("vec", CountVectorizer(min_df=3, max_features=50_000)),
                      ("clf", MultinomialNB())]),
            {"clf__alpha": [0.5, 1.0]},
        ),
        "TF-IDF + Naive Bayes": (
            Pipeline([("vec", tfidf()), ("clf", MultinomialNB())]),
            {"clf__alpha": [0.1, 0.5]},
        ),
        "TF-IDF + Logistic Regression": (
            Pipeline([("vec", tfidf()),
                      ("clf", LogisticRegression(max_iter=2000, solver="liblinear"))]),
            {"clf__C": [1, 4, 10]},
        ),
        "TF-IDF + Linear SVM": (
            Pipeline([("vec", tfidf()), ("clf", LinearSVC())]),
            {"clf__C": [0.1, 0.5, 1]},
        ),
    }


def evaluate(y_true, y_pred) -> dict:
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred),
        "recall": recall_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred),
    }


def plot_top_words(pipe: Pipeline, path: Path, k: int = 15) -> None:
    """Most positive / most negative n-grams according to the linear model's weights."""
    words = pipe.named_steps["vec"].get_feature_names_out()
    coefs = pipe.named_steps["clf"].coef_.ravel()
    order = np.argsort(coefs)
    idx = np.concatenate([order[:k], order[-k:]])
    colors = ["#c0392b"] * k + ["#27ae60"] * k
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.barh(range(2 * k), coefs[idx], color=colors)
    ax.set_yticks(range(2 * k))
    ax.set_yticklabels(words[idx])
    ax.axvline(0, color="black", lw=0.8)
    ax.set_title("Words that push a review negative (red) or positive (green)")
    ax.set_xlabel("Model weight")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    MODEL_DIR.mkdir(exist_ok=True)
    RESULTS_DIR.mkdir(exist_ok=True)

    df = pd.read_csv(DATA_FILE)
    X_train, X_test, y_train, y_test = train_test_split(
        df["clean_review"], df["sentiment"],
        test_size=0.2, stratify=df["sentiment"], random_state=SEED)
    print(f"Train: {len(X_train):,}  |  Test: {len(X_test):,}\n")

    rows, fitted = [], {}
    for name, (pipe, grid) in build_candidates().items():
        start = time.time()
        search = GridSearchCV(pipe, grid, cv=5, scoring="f1", n_jobs=-1)
        search.fit(X_train, y_train)
        y_pred = search.predict(X_test)
        scores = evaluate(y_test, y_pred)
        scores.update(model=name, cv_f1=search.best_score_,
                      best_params=str(search.best_params_),
                      train_seconds=round(time.time() - start, 1))
        rows.append(scores)
        fitted[name] = search.best_estimator_
        print(f"{name:<30} CV F1 {search.best_score_:.4f} | test acc {scores['accuracy']:.4f} "
              f"| test F1 {scores['f1']:.4f} | {search.best_params_}")

    metrics = (pd.DataFrame(rows)
               .set_index("model")[["accuracy", "precision", "recall", "f1", "cv_f1",
                                    "best_params", "train_seconds"]]
               .sort_values("f1", ascending=False))
    metrics.to_csv(RESULTS_DIR / "metrics.csv", float_format="%.4f")

    best_name = metrics.index[0]
    best = fitted[best_name]
    print(f"\nBest model: {best_name}")
    with open(MODEL_DIR / "best_model.pkl", "wb") as f:
        pickle.dump(best, f)

    # --- plots -------------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8, 4))
    metrics[["accuracy", "f1"]].iloc[::-1].plot.barh(ax=ax, color=["#2c7fb8", "#7fcdbb"])
    lo = metrics[["accuracy", "f1"]].values.min() - 0.02
    ax.set_xlim(lo, 0.93)
    ax.set_title("Test-set accuracy and F1 by model")
    ax.set_ylabel("")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "model_comparison.png", dpi=150)
    plt.close(fig)

    y_pred = best.predict(X_test)
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ConfusionMatrixDisplay.from_predictions(y_test, y_pred, display_labels=["negative", "positive"],
                                            cmap="Blues", ax=ax, colorbar=False)
    ax.set_title(best_name)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    if hasattr(best.named_steps["clf"], "coef_"):
        plot_top_words(best, RESULTS_DIR / "top_words.png")

    print("\n" + metrics.drop(columns="best_params").round(4).to_string())


if __name__ == "__main__":
    main()
