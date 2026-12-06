# Fake News Detection using NLP

A command-line text classifier that uses shared text preprocessing, TF-IDF features, and classical scikit-learn machine learning models to classify news articles as **REAL** or **FAKE**.

The system identifies patterns learned from labeled training data. It **does not independently verify whether a news claim is factually true**.

## 1. Features

* NLP-based text preprocessing
* URL and HTML removal
* Stop-word removal with important negations preserved
* Duplicate article detection and removal
* Conservative near-duplicate detection
* TF-IDF word unigrams and bigrams
* Five classical machine learning classifiers
* Grouped train/test splitting
* 5-fold grouped cross-validation
* Model selection using cross-validation F1
* Confusion matrix and model comparison plots
* Saved TF-IDF + classifier pipeline
* Command-line prediction
* No automatic retraining during prediction

## 2. Project Structure

```text
fake_news_detection/
│
├── data/
│   ├── news.csv
│   ├── sample_news.csv
│   └── README.md
│
├── docs/
│   └── PROJECT_REPORT.md
│
├── models/
│   └── best_model.joblib
│
├── outputs/
│   ├── metrics.json
│   ├── confusion_matrix.png
│   └── model_comparison.png
│
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── data_loader.py
│   ├── preprocess.py
│   ├── train.py
│   └── predict.py
│
├── generate_sample_data.py
├── requirements.txt
└── README.md
```

## 3. Setup

Run these commands from the project root.

### Create a virtual environment

```powershell
python -m venv .venv
```

### Activate the environment

```powershell
.venv\Scripts\Activate.ps1
```

### Install dependencies

```powershell
pip install -r requirements.txt
```

## 4. Dataset

The default training dataset is:

```text
data/news.csv
```

It must contain:

* `label` — `0 = REAL`, `1 = FAKE`
* at least one of:

  * `title`
  * `text`

The current recorded experiment used an ISOT-style news dataset.

After preprocessing and duplicate removal, the training run used:

* **38,824 unique articles**
* **20,924 REAL**
* **17,900 FAKE**
* **6,065 duplicate cleaned articles removed**
* **5,253 Reuters-bearing rows identified**
* **23 near-duplicate groups detected**
* **47,469 candidate pairs checked**

Dataset provenance and preparation details are documented in:

```text
data/README.md
```

### Synthetic demonstration dataset

The project also contains:

```text
generate_sample_data.py
```

which can create:

```text
data/sample_news.csv
```

The synthetic dataset contains 800 demonstration articles.

It is intentionally patterned and easy to classify. **Its scores must not be presented as real-world fake-news detection performance.**

## 5. Training

Training only occurs when the training command is explicitly executed.

```powershell
python -m src.train --data data/news.csv
```

The training pipeline:

1. Loads and validates the dataset.
2. Combines available title/text fields.
3. Cleans the text.
4. Removes empty cleaned articles.
5. Checks for conflicting labels among identical cleaned articles.
6. Removes duplicate cleaned articles.
7. Detects conservative near-duplicate groups.
8. Creates a grouped and stratified holdout split.
9. Performs 5-fold grouped cross-validation on the training portion.
10. Trains five classical classifiers.
11. Compares their performance.
12. Selects the best model using mean cross-validation F1.
13. Evaluates the selected model
