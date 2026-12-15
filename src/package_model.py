"""Package a saved model as a deployment candidate and check that it reloads correctly.

Every model folder models/<key>/ gets a manifest, model.json. It ties the model files to
one version and records everything the API needs: threshold, labels, input/output
contract, preprocessing, test results, package versions and reference predictions.

    python src/package_model.py verify          # check all saved models
    python src/package_model.py verify bert     # check one model
    python src/package_model.py create bert     # manifest for a model saved before this file existed

train.py writes the manifest automatically after training.
"""

import argparse
import json
import platform
import sys
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import pandas as pd

from common import (
    DECISION_THRESHOLD,
    LABEL_NAMES,
    MAX_CHARACTERS,
    MODEL_NAMES,
    MODELS_DIR,
    ROOT,
    normalize_text,
)
from serving import (
    MANIFEST_FILE,
    check_artifact_files,
    hash_files,
    load_manifest,
    load_model,
    spam_probability,
)

METRICS_PATH = ROOT / "results" / "metrics.csv"

# Fixed emails for the reload check: the model must give the same answer after loading.
REFERENCE_EMAILS = [
    "URGENT: Your account has been suspended. Verify your password within 24 hours here: "
    "http://secure-login.example.com",
    "Hi team, the project meeting is moved to Thursday at 2 pm. "
    "Please bring the updated report. Thanks, Anna",
]
# Allowed difference in spam probability (GPU and CPU round numbers slightly differently)
TOLERANCE = 0.01

PACKAGES = ["numpy", "pandas", "scikit-learn", "joblib", "torch", "transformers"]
METRIC_COLUMNS = [
    "precision", "recall", "f1",
    "true_negatives", "false_positives", "false_negatives", "true_positives",
]


def runtime_versions() -> dict:
    """Python and package versions used when the model was saved."""
    versions = {"python": platform.python_version()}
    for package in PACKAGES:
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            pass
    return versions


def input_output_contract() -> dict:
    """What a caller sends and what the API answers (see also app/main.py)."""
    return {
        "input": {
            "text": {
                "type": "string",
                "required": True,
                "meaning": "subject and body of one email as plain text",
                "valid": f"1 to {MAX_CHARACTERS:,} characters, not only spaces",
                "missing_or_invalid": "rejected with HTTP 422, no prediction",
            },
            "other_fields": "rejected with HTTP 422",
        },
        "output": {
            "label": "0 = legitimate, 1 = spam or phishing",
            "label_name": "legitimate | spam or phishing",
            "spam_probability": "model probability of spam or phishing, 0 to 1",
            "threshold": "label is 1 when spam_probability >= threshold",
            "model_version": "version of the model files that answered",
        },
    }


def preprocessing(key: str, model) -> dict:
    """The steps between the raw email and the model; they travel with the model."""
    steps = {"text_cleaning": "spaces and line breaks become one space, then lower case"}
    if key in ("nb", "lr"):
        steps["features"] = "TF-IDF vocabulary, saved inside model.joblib"
    elif key == "cnn":
        from deep_models import CNN_MAX_TOKENS

        steps["features"] = "own word tokenizer (vocabulary.json)"
        steps["max_tokens"] = CNN_MAX_TOKENS
    elif key == "bert":
        steps["features"] = "DistilBERT WordPiece tokenizer (tokenizer files)"
        steps["max_tokens"] = model.max_tokens
    elif key == "cascade":
        steps["features"] = "TF-IDF for logistic regression, WordPiece for DistilBERT"
        steps["max_tokens"] = model.slow_model.max_tokens
    return steps


def metrics_from_csv(name: str):
    """Test results of a model from results/metrics.csv, or None."""
    if not METRICS_PATH.is_file():
        return None
    table = pd.read_csv(METRICS_PATH).set_index("model")
    if name not in table.index:
        return None
    return table.loc[name].to_dict()


def write_manifest(key, model, folder, *, scores=None, training=None, source="") -> dict:
    """Write models/<key>/model.json for the model files that are already in the folder."""
    folder = Path(folder)
    files = hash_files(folder)
    fingerprint = sha256(json.dumps(files, sort_keys=True).encode("utf-8")).hexdigest()
    created = datetime.now(timezone.utc)

    test_metrics = None
    if scores:
        test_metrics = {
            column: round(float(scores[column]), 6) if column in ("precision", "recall", "f1")
            else int(scores[column])
            for column in METRIC_COLUMNS
            if column in scores and pd.notna(scores[column])
        }

    references = [
        {"text": text, "spam_probability": round(spam_probability(model, normalize_text(text)), 6)}
        for text in REFERENCE_EMAILS
    ]

    manifest = {
        "key": key,
        "name": MODEL_NAMES[key],
        # key + date + start of the file fingerprint: new files always mean a new version
        "model_version": f"{key}-{created:%Y%m%d}-{fingerprint[:8]}",
        "created_at": created.isoformat(timespec="seconds"),
        "decision_threshold": DECISION_THRESHOLD,
        "labels": {str(label): name for label, name in LABEL_NAMES.items()},
        **input_output_contract(),
        "preprocessing": preprocessing(key, model),
        "training_data": training,
        "test_metrics": test_metrics,
        "runtime": runtime_versions(),
        "files": files,
        "reference_check": {"source": source, "tolerance": TOLERANCE, "emails": references},
    }
    (folder / MANIFEST_FILE).write_text(json.dumps(manifest, indent=2), "utf-8")
    return manifest


def create(key: str, models_dir: Path = MODELS_DIR) -> dict:
    """Write the manifest for a model that was saved without one (no retraining needed)."""
    previous = load_manifest(key, models_dir)
    name, model = load_model(key, models_dir)
    return write_manifest(
        key,
        model,
        Path(models_dir) / key,
        scores=metrics_from_csv(name),
        training=previous.get("training_data"),
        source="model loaded from models/",
    )


def verify(key: str, models_dir: Path = MODELS_DIR) -> list:
    """Reload a saved model and compare it with its manifest. Returns a list of problems."""
    problems = check_artifact_files(key, models_dir)
    if problems:
        return problems
    manifest = load_manifest(key, models_dir)
    _, model = load_model(key, models_dir)
    threshold = manifest["decision_threshold"]
    check = manifest["reference_check"]
    for reference in check["emails"]:
        expected = reference["spam_probability"]
        actual = spam_probability(model, normalize_text(reference["text"]))
        if abs(actual - expected) > check["tolerance"]:
            problems.append(
                f"spam probability {actual:.4f} instead of {expected:.4f} "
                f"for '{reference['text'][:40]}...'"
            )
        elif (actual >= threshold) != (expected >= threshold):
            problems.append(f"different label for '{reference['text'][:40]}...'")
    return problems


def saved_keys(models_dir: Path = MODELS_DIR) -> list:
    return [key for key in MODEL_NAMES if (Path(models_dir) / key / MANIFEST_FILE).is_file()]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("action", choices=["create", "verify"])
    parser.add_argument("keys", nargs="*", metavar="KEY",
                        help="nb, lr, cnn, bert or cascade (default: all saved models)")
    args = parser.parse_args()
    unknown = [key for key in args.keys if key not in MODEL_NAMES]
    if unknown:
        parser.error(f"unknown model(s): {', '.join(unknown)}; choose from {', '.join(MODEL_NAMES)}")
    keys = args.keys or saved_keys()
    if not keys:
        parser.exit(2, "No saved models in models/. Train them first: python src/train.py\n")

    failed = False
    for key in keys:
        try:
            if args.action == "create":
                manifest = create(key)
                print(f"{key:5} manifest written: version {manifest['model_version']}")
                continue
            problems = verify(key)
            version_name = load_manifest(key)["model_version"]
        except (OSError, ValueError, KeyError) as error:
            problems, version_name = [str(error)], "?"
        if problems:
            failed = True
            print(f"{key:5} {version_name}: FAILED")
            for problem in problems:
                print(f"      - {problem}")
        else:
            print(f"{key:5} {version_name}: OK (files unchanged, same answers after reload)")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()