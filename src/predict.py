"""
Step 4: classify your own review from the command line.

    python src/predict.py "The acting was wooden but the story kept me hooked till the end."
"""
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prepare_data import clean_text  # noqa: E402  (same cleaning as training)

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    if len(sys.argv) < 2:
        print('Usage: python src/predict.py "your review text"')
        sys.exit(1)

    with open(ROOT / "models" / "best_model.pkl", "rb") as f:
        model = pickle.load(f)

    review = " ".join(sys.argv[1:])
    score = model.decision_function([clean_text(review)])[0]
    label = "POSITIVE" if score > 0 else "NEGATIVE"
    strength = "confident" if abs(score) > 0.5 else "unsure - worth a human look"
    print(f"{label}  (score {score:+.2f}, {strength})")


if __name__ == "__main__":
    main()
