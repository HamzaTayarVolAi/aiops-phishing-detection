"""Inference side: load a saved model with its manifest and classify single emails.

This file does not import the training code (train.py) or MLflow. Everything it
needs comes from the model folder models/<key>/ and from common.py.
"""

import json
import time
from hashlib import file_digest
from pathlib import Path

import joblib

from common import DECISION_THRESHOLD, LABEL_NAMES, MODEL_NAMES, MODELS_DIR, normalize_text

MANIFEST_FILE = "model.json"


def model_folder(key: str, models_dir: Path = MODELS_DIR) -> Path:
    """The folder of a saved model; fails with a clear message if it is missing."""
    if key not in MODEL_NAMES:
        raise ValueError(f"Unknown model '{key}'. Choose one of: {', '.join(MODEL_NAMES)}")
    folder = Path(models_dir) / key
    if not (folder / MANIFEST_FILE).is_file():
        raise FileNotFoundError(
            f"No saved model in {folder}. Train it first: python src/train.py --models {key}"
        )
    return folder


def load_manifest(key: str, models_dir: Path = MODELS_DIR) -> dict:
    """Read models/<key>/model.json. Models saved before the manifest existed get defaults."""
    folder = model_folder(key, models_dir)
    manifest = json.loads((folder / MANIFEST_FILE).read_text("utf-8"))
    manifest.setdefault("model_version", "unversioned")
    manifest.setdefault("decision_threshold", DECISION_THRESHOLD)
    return manifest


def hash_files(folder: Path) -> dict:
    """SHA-256 fingerprint of every model file (the manifest itself is not included)."""
    folder = Path(folder)
    fingerprints = {}
    for path in sorted(folder.rglob("*")):
        if path.is_file() and path.name != MANIFEST_FILE:
            with path.open("rb") as source:
                fingerprints[path.relative_to(folder).as_posix()] = file_digest(
                    source, "sha256"
                ).hexdigest()
    return fingerprints


def check_artifact_files(key: str, models_dir: Path = MODELS_DIR) -> list:
    """Compare the model files with the fingerprints in the manifest.

    Returns a list of problems; an empty list means the files are exactly the packaged ones.
    """
    manifest = load_manifest(key, models_dir)
    expected = manifest.get("files")
    if not expected:
        return [f"no file fingerprints in the manifest; run: python src/package_model.py create {key}"]
    actual = hash_files(model_folder(key, models_dir))
    problems = [f"missing file: {name}" for name in expected if name not in actual]
    problems += [
        f"changed file: {name}"
        for name, digest in expected.items()
        if name in actual and actual[name] != digest
    ]
    return problems


def load_model(key: str, models_dir: Path = MODELS_DIR):
    """Return (display name, model) for a model saved in models/<key>/."""
    folder = model_folder(key, models_dir)
    name = load_manifest(key, models_dir).get("name", MODEL_NAMES[key])

    if key in ("nb", "lr"):
        # Only load model files from our own trusted models/ folder (joblib can run code).
        return name, joblib.load(folder / "model.joblib")
    if key == "cnn":
        from deep_models import TextCNNClassifier

        return name, TextCNNClassifier.load(folder)
    if key == "bert":
        from deep_models import DistilBertClassifier

        return name, DistilBertClassifier.load(folder)
    if key == "cascade":
        from deep_models import DistilBertClassifier
        from train import CascadeClassifier  # the cascade class lives with its training code

        fast = joblib.load(folder / "fast_model.joblib")
        slow = DistilBertClassifier.load(folder / "distilbert")
        return name, CascadeClassifier(fast, slow, verbose=False)
    raise ValueError(f"Loading '{key}' is not supported.")


def model_device(model) -> str:
    """Where the model runs: "cuda" for the NVIDIA GPU, otherwise "cpu"."""
    neural = getattr(model, "slow_model", model)  # the cascade's neural part
    device = getattr(neural, "device", None)
    return device.type if device is not None else "cpu"


def spam_probability(model, text: str) -> float:
    """Probability that one already normalized email is spam or phishing."""
    probabilities = model.predict_proba([text])
    # scikit-learn returns one column per class; our neural models return one value per email
    return float(probabilities[0][1] if getattr(probabilities, "ndim", 1) == 2 else probabilities[0])


def classify(model, raw_text: str, threshold: float = DECISION_THRESHOLD) -> dict:
    """Clean one email like the training data, classify it and time the prediction."""
    text = normalize_text(raw_text)
    if not text:
        raise ValueError("The email text is empty.")
    started = time.perf_counter()
    probability = spam_probability(model, text)
    milliseconds = (time.perf_counter() - started) * 1000
    label = int(probability >= threshold)
    return {
        "label": label,
        "label_name": LABEL_NAMES[label],
        "spam_probability": round(probability, 4),
        "milliseconds": round(milliseconds, 2),
    }


if __name__ == "__main__":
    # Quick check without the API: python src/serving.py lr "verify your account now"
    import sys

    if len(sys.argv) < 3:
        sys.exit('Usage: python src/serving.py <nb|lr|cnn|bert|cascade> "email text"')
    try:
        started = time.perf_counter()
        manifest = load_manifest(sys.argv[1])
        model_name, loaded = load_model(sys.argv[1])
        print(
            f"Loaded {model_name} (version {manifest['model_version']}) in "
            f"{time.perf_counter() - started:.1f} s on {model_device(loaded)}"
        )
        classify(loaded, "warm-up email")  # the first prediction on a GPU is slower
        print(classify(loaded, " ".join(sys.argv[2:]), manifest["decision_threshold"]))
    except (OSError, ValueError) as error:
        sys.exit(f"Error: {error}")