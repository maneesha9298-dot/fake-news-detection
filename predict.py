"""Classify a news article using an already-trained model.

Usage (from project root):
    python -m src.predict "Some news headline or article text"
    python -m src.predict            # interactive mode
"""
import sys
import joblib
import numpy as np
from . import config
from .preprocess import clean_text


NO_MODEL_MESSAGE = (
    "No trained model found.\n"
    "Run:\n"
    "python -m src.train --data data/news.csv\n"
    "before making predictions."
)


def load_model():
    if not config.MODEL_PATH.exists():
        sys.exit(NO_MODEL_MESSAGE)
    return joblib.load(config.MODEL_PATH)


def predict(model, text: str):
    cleaned = clean_text(text)
    if not cleaned:
        return None, None
    label = int(model.predict([cleaned])[0])
    clf = model.named_steps["clf"]
    if hasattr(clf, "predict_proba"):
        classes = np.asarray(clf.classes_)
        matching_classes = np.flatnonzero(classes == label)
        if len(matching_classes) != 1:
            raise ValueError(f"Predicted label {label} is not present in classifier classes.")
        probability = float(model.predict_proba([cleaned])[0, matching_classes[0]])
        if not np.isfinite(probability) or not 0 <= probability <= 1:
            raise ValueError(f"Classifier returned an invalid probability: {probability}")
    else:
        probability = None
    return config.LABEL_NAMES[label], probability


def show(model, text):
    label, probability = predict(model, text)
    if label is None:
        print("Please enter a headline or article with meaningful text.")
        return
    print("\n---")
    print(f"Model prediction: {label}")
    if probability is not None:
        print(f"Model probability: {probability:.0%} (classifier estimate; calibration is not assessed)")
    print(
        "Note: This classifier detects patterns learned from its training data; "
        "it does not independently verify facts."
    )


def main(argv=None):
    model = load_model()
    args = sys.argv[1:] if argv is None else argv
    if args:
        show(model, " ".join(args))
    else:
        print("========================================")
        print("FAKE NEWS DETECTOR")
        print("Enter a headline or article (type 'q' to quit).")
        while True:
            t = input("\n> ").strip()
            if t.lower() in {"q", "quit", "exit"}:
                break
            show(model, t)


if __name__ == "__main__":
    main()
