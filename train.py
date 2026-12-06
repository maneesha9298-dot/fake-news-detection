"""Train, compare and save fake-news classifiers.

Usage (from project root):
    python -m src.train
    python -m src.train --data data/my_dataset.csv
"""
import argparse
import json
import joblib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, classification_report)
from sklearn.model_selection import StratifiedGroupKFold, cross_val_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from . import config
from .data_loader import load_dataset, near_duplicate_groups


def build_models():
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000, C=3.0),
        "Multinomial Naive Bayes": MultinomialNB(alpha=0.3),
        "Linear SVM": LinearSVC(C=1.0),
        "Passive Aggressive": SGDClassifier(loss="hinge", penalty=None, learning_rate="pa1", eta0=1.0,
                                            max_iter=1000, random_state=config.RANDOM_STATE),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=config.RANDOM_STATE, n_jobs=-1),
    }


def make_pipeline(clf):
    tfidf = TfidfVectorizer(max_features=config.MAX_FEATURES,
                            ngram_range=config.NGRAM_RANGE,
                            min_df=config.MIN_DF, sublinear_tf=True)
    return Pipeline([("tfidf", tfidf), ("clf", clf)])


def plot_confusion(cm, name, path):
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(["REAL", "FAKE"]); ax.set_yticklabels(["REAL", "FAKE"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    ax.set_title(f"Confusion Matrix - {name}", fontsize=10)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=14)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def plot_comparison(results, path):
    names = list(results)
    metrics = ["accuracy", "precision", "recall", "f1", "cv_f1_mean"]
    x = np.arange(len(names)); w = 0.16
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for k, m in enumerate(metrics):
        ax.bar(x + k * w, [results[n][m] for n in names], w, label=m.capitalize())
    ax.set_xticks(x + 2 * w); ax.set_xticklabels(names, rotation=15, ha="right")
    ax.set_ylim(0, 1.05); ax.set_title("Model Comparison (test and CV)")
    ax.legend(loc="lower right"); fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def top_features(pipe, n=15):
    """Most indicative words for FAKE / REAL (linear models only)."""
    clf = pipe.named_steps["clf"]
    if not hasattr(clf, "coef_"):
        return None
    names = np.array(pipe.named_steps["tfidf"].get_feature_names_out())
    coef = clf.coef_.ravel()
    order = np.argsort(coef)
    return {"REAL": names[order[:n]].tolist(), "FAKE": names[order[-n:][::-1]].tolist()}


def main(data_path):
    config.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = load_dataset(data_path)
    texts = df["clean"].to_numpy(dtype=str)
    groups, near_duplicate_pairs, near_duplicate_group_count = near_duplicate_groups(df["clean"])
    labels = df[config.LABEL_COLUMN].to_numpy()
    group_labels = {}
    for group, label in zip(groups, labels):
        group_labels.setdefault(int(group), set()).add(int(label))
    conflicting_groups = sum(len(group_values) > 1 for group_values in group_labels.values())
    if conflicting_groups:
        raise ValueError(
            f"Found {conflicting_groups} near-duplicate group(s) with conflicting labels. "
            "Resolve these rows before training."
        )

    print(
        f"Loaded {len(df)} unique articles | "
        f"FAKE={int((labels == 1).sum())} REAL={int((labels == 0).sum())}"
    )
    print(
        f"Removed exact duplicates: {df.attrs['exact_duplicates_removed']} | "
        f"Reuters-bearing rows cleaned: {df.attrs['reuters_articles_cleaned']} | "
        f"Near-duplicate groups: {near_duplicate_group_count} "
        f"(candidate pairs checked: {near_duplicate_pairs})"
    )

    holdout_folds = max(2, round(1 / config.TEST_SIZE))
    holdout = StratifiedGroupKFold(
        n_splits=holdout_folds, shuffle=True, random_state=config.RANDOM_STATE
    )
    train_idx, test_idx = next(holdout.split(texts, labels, groups))
    X_train, X_test = texts[train_idx], texts[test_idx]
    y_train, y_test = labels[train_idx], labels[test_idx]
    train_groups = groups[train_idx]

    results, fitted = {}, {}
    for name, clf in build_models().items():
        pipe = make_pipeline(clf).fit(X_train, y_train)
        pred = pipe.predict(X_test)
        cv_splitter = StratifiedGroupKFold(
            n_splits=5, shuffle=True, random_state=config.RANDOM_STATE
        )
        cv = cross_val_score(
            make_pipeline(clf), X_train, y_train, groups=train_groups,
            cv=cv_splitter, scoring="f1",
        )
        results[name] = {
            "accuracy": accuracy_score(y_test, pred),
            "precision": precision_score(y_test, pred),
            "recall": recall_score(y_test, pred),
            "f1": f1_score(y_test, pred),
            "cv_f1_mean": cv.mean(), "cv_f1_std": cv.std(),
        }
        fitted[name] = pipe
        r = results[name]
        print(f"{name:26s} acc={r['accuracy']:.4f} f1={r['f1']:.4f} "
              f"cv_f1={r['cv_f1_mean']:.4f}+/-{r['cv_f1_std']:.4f}")

    best = max(results, key=lambda n: results[n]["cv_f1_mean"])
    print(f"\nBest model: {best}")
    best_pipe = fitted[best]
    pred = best_pipe.predict(X_test)

    matrix = confusion_matrix(y_test, pred, labels=[0, 1])
    print("\nConfusion matrix (rows=actual [REAL, FAKE], columns=predicted [REAL, FAKE]):")
    print(matrix)
    print("\nClassification report:\n",
          classification_report(y_test, pred, labels=[0, 1], target_names=["REAL", "FAKE"],
                                zero_division=0))
    plot_confusion(matrix, best, config.OUTPUT_DIR / "confusion_matrix.png")
    plot_comparison(results, config.OUTPUT_DIR / "model_comparison.png")

    report = {"best_model": best, "results": results, "top_features": top_features(best_pipe),
              "n_train": len(X_train), "n_test": len(X_test),
              "selection_metric": "mean 5-fold grouped CV F1 (FAKE is positive class)",
              "confusion_matrix": {
                  "labels": ["REAL", "FAKE"],
                  "rows_actual_columns_predicted": matrix.tolist(),
              },
              "duplicate_checks": {
                  "exact_duplicates_removed": df.attrs["exact_duplicates_removed"],
                  "near_duplicate_threshold": "64-bit word-trigram SimHash Hamming distance <= 3",
                  "near_duplicate_groups": near_duplicate_group_count,
                  "candidate_pairs_checked": near_duplicate_pairs,
                  "reuters_articles_cleaned": df.attrs["reuters_articles_cleaned"],
              }}
    (config.OUTPUT_DIR / "metrics.json").write_text(json.dumps(report, indent=2))
    joblib.dump(best_pipe, config.MODEL_PATH)
    print(f"Saved model   -> {config.MODEL_PATH}")
    print(f"Saved outputs -> {config.OUTPUT_DIR}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(config.DATA_PATH), help="path to CSV dataset")
    main(ap.parse_args().data)
