"""Shared by training and inference: paths, model names, labels, threshold and text cleaning.

This file imports nothing heavy (no MLflow, no PyTorch), so the API can use it
without loading the training code.
"""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"

# Command-line key -> name in results, MLflow and the API
MODEL_NAMES = {
    "nb": "Naive Bayes (baseline)",
    "lr": "Logistic regression",
    "cnn": "CNN (word tokenizer)",
    "bert": "DistilBERT (fine-tuned)",
    "cascade": "Cascade (LR -> DistilBERT)",
}

LABEL_NAMES = {0: "legitimate", 1: "spam or phishing"}

# An email is spam or phishing when its spam probability is at least this value.
# The value is also saved in each model's manifest (models/<key>/model.json).
DECISION_THRESHOLD = 0.5

# Longest email text the API accepts
MAX_CHARACTERS = 200_000


def normalize_text(text: str) -> str:
    """The same cleaning for training data and for new emails: one space, lower case."""
    return re.sub(r"\s+", " ", text).strip().lower()