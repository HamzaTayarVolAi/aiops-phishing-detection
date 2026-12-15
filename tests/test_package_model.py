"""Tests for the model package: manifest, file fingerprints and the reload (round-trip) check.

A tiny model trained on six emails is enough here, so no dataset or GPU is needed.
The last test checks the real saved models in models/ and is skipped when there are none.

Run from the project folder:  python -m pytest tests
"""

import json
import sys
from pathlib import Path

import joblib
import pytest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from package_model import create, saved_keys, verify, write_manifest  # noqa: E402
from serving import classify, load_manifest, load_model  # noqa: E402

EMAILS = [
    "verify your password now", "your account is suspended, click here", "urgent: confirm your bank login",
    "meeting moved to thursday", "please bring the report", "lunch with the team tomorrow",
]
LABELS = [1, 1, 1, 0, 0, 0]


@pytest.fixture
def models_dir(tmp_path):
    """A models/ folder with one packaged logistic regression ("lr")."""
    model = make_pipeline(TfidfVectorizer(), LogisticRegression()).fit(EMAILS, LABELS)
    folder = tmp_path / "lr"
    folder.mkdir()
    joblib.dump(model, folder / "model.joblib")
    write_manifest("lr", model, folder, scores={"precision": 0.9, "recall": 0.8, "f1": 0.85},
                   source="test")
    return tmp_path


def test_manifest_has_version_threshold_and_contract(models_dir):
    manifest = load_manifest("lr", models_dir)
    assert manifest["model_version"].startswith("lr-")
    assert manifest["decision_threshold"] == 0.5
    assert manifest["labels"] == {"0": "legitimate", "1": "spam or phishing"}
    assert manifest["input"]["text"]["type"] == "string"
    assert "model_version" in manifest["output"]
    assert set(manifest["files"]) == {"model.joblib"}
    assert manifest["test_metrics"]["f1"] == 0.85


def test_reload_gives_the_same_answers(models_dir):
    assert verify("lr", models_dir) == []


def test_changed_model_file_is_detected(models_dir):
    other = make_pipeline(TfidfVectorizer(), LogisticRegression()).fit(EMAILS, LABELS[::-1])
    joblib.dump(other, models_dir / "lr" / "model.joblib")
    problems = verify("lr", models_dir)
    assert problems == ["changed file: model.joblib"]


def test_wrong_reference_answer_is_detected(models_dir):
    path = models_dir / "lr" / "model.json"
    manifest = json.loads(path.read_text("utf-8"))
    manifest["reference_check"]["emails"][0]["spam_probability"] = 0.0
    path.write_text(json.dumps(manifest), "utf-8")
    problems = verify("lr", models_dir)
    assert len(problems) == 1 and "spam probability" in problems[0]


def test_same_version_for_same_files(models_dir):
    first = load_manifest("lr", models_dir)["model_version"]
    second = create("lr", models_dir)["model_version"]
    assert first.split("-")[2] == second.split("-")[2]  # same fingerprint part


def test_threshold_from_manifest_is_used(models_dir):
    _, model = load_model("lr", models_dir)
    assert classify(model, "verify your password now", threshold=0.0)["label"] == 1
    assert classify(model, "verify your password now", threshold=1.01)["label"] == 0


def test_old_model_without_manifest_details_still_loads(models_dir):
    (models_dir / "lr" / "model.json").write_text(json.dumps({"key": "lr", "name": "LR"}), "utf-8")
    manifest = load_manifest("lr", models_dir)
    assert manifest["model_version"] == "unversioned"
    assert manifest["decision_threshold"] == 0.5
    assert "no file fingerprints" in verify("lr", models_dir)[0]


@pytest.mark.parametrize("key", saved_keys())
def test_saved_project_models_reload_correctly(key):
    """Round trip for the real models in models/ (skipped on a computer without them)."""
    assert verify(key) == []