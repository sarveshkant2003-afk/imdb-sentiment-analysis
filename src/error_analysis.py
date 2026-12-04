"""
Step 3: understand *where* the best model goes wrong.

1. Confidence: the SVM's decision score tells us how sure it is. Are the mistakes concentrated in
   low-confidence predictions? If yes, a real system could send just those reviews to a human.
2. Examples: save the most confident mistakes so they can be read by eye (sarcasm, mixed opinions...).

Run after train.py (re-creates the exact same 80/20 split with the same random seed).
"""
import pickle
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"
SEED = 42
REVIEW_SHARE = 0.10   # share of least-confident reviews we would hand to a human


def main() -> None:
    df = pd.read_csv(ROOT / "data" / "reviews_clean.csv")
    _, test = train_test_split(df, test_size=0.2, stratify=df["sentiment"], random_state=SEED)
    with open(ROOT / "models" / "best_model.pkl", "rb") as f:
        model = pickle.load(f)

    test = test.copy()
    test["score"] = model.decision_function(test["clean_review"])   # >0 positive, <0 negative
    test["predicted"] = (test["score"] > 0).astype(int)
    test["confidence"] = test["score"].abs()
    test["correct"] = test["predicted"] == test["sentiment"]

    n, n_wrong = len(test), int((~test["correct"]).sum())
    print(f"Test reviews: {n:,} | accuracy {test['correct'].mean():.2%} | errors {n_wrong}")

    # --- 1. confidence buckets ---------------------------------------------------------
    cutoff = test["confidence"].quantile(REVIEW_SHARE)
    unsure = test["confidence"] <= cutoff
    share_of_errors = (~test.loc[unsure, "correct"]).sum() / n_wrong
    auto_acc = test.loc[~unsure, "correct"].mean()
    print(f"\nLeast-confident {REVIEW_SHARE:.0%} of reviews contain {share_of_errors:.0%} of all errors")
    print(f"Accuracy on the other {1 - REVIEW_SHARE:.0%} (auto-labelled): {auto_acc:.2%}")
    print(f"Accuracy inside the least-confident bucket: {test.loc[unsure, 'correct'].mean():.2%}")

    test["decile"] = pd.qcut(test["confidence"], 10, labels=[f"D{i}" for i in range(1, 11)])
    by_decile = test.groupby("decile", observed=True)["correct"].mean()
    print("\nAccuracy by confidence decile (D1 = least confident):")
    print(by_decile.map("{:.1%}".format).to_string())

    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.bar(by_decile.index.astype(str), by_decile.values * 100, color="#2c7fb8")
    ax.set_ylim(by_decile.min() * 100 - 5, 100.5)
    ax.set_ylabel("Accuracy (%)")
    ax.set_xlabel("Model confidence decile (D1 = least confident)")
    ax.set_title("Mistakes cluster where the model is unsure")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "accuracy_by_confidence.png", dpi=150)
    plt.close(fig)

    # --- 2. most confident mistakes, for reading by eye ----------------------------------
    worst = (test[~test["correct"]].sort_values("confidence", ascending=False)
             .head(30)[["sentiment", "predicted", "confidence", "review"]])
    worst.to_csv(RESULTS_DIR / "confident_mistakes.csv", index=False)
    print(f"\nSaved the 30 most confident mistakes -> results/confident_mistakes.csv")


if __name__ == "__main__":
    main()
