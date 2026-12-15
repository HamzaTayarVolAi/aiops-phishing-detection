"""Tests for the FastAPI service with a small fake model, so no training is needed.

Run from the project folder:  python -m pytest tests
"""

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import main


class FakeModel:
    """Says spam when the email contains 'verify'."""

    def predict_proba(self, texts):
        spam = np.array([0.97 if "verify" in text else 0.02 for text in texts])
        return np.column_stack([1 - spam, spam])


class BrokenModel:
    def predict_proba(self, texts):
        raise RuntimeError("model crashed")


FAKE_MANIFEST = {
    "name": "Fake model",
    "model_version": "fake-20261214-abcd1234",
    "decision_threshold": 0.5,
    "files": {"model.joblib": "0" * 64},
}


def client_with(monkeypatch, model=None, error=None, file_problems=()):
    def fake_manifest(key):
        if error:
            raise FileNotFoundError(error)
        return dict(FAKE_MANIFEST)

    monkeypatch.setattr(main, "load_manifest", fake_manifest)
    monkeypatch.setattr(main, "check_artifact_files", lambda key: list(file_problems))
    monkeypatch.setattr(main, "load_model", lambda key: ("Fake model", model))
    return TestClient(main.app)


@pytest.fixture
def client(monkeypatch):
    with client_with(monkeypatch, FakeModel()) as test_client:
        yield test_client


def test_health_ok(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert response.json()["model_version"] == FAKE_MANIFEST["model_version"]


def test_predict_spam(client):
    response = client.post("/predict", json={"text": "Please VERIFY your account"})
    assert response.status_code == 200
    body = response.json()
    assert body["label"] == 1
    assert body["label_name"] == "spam or phishing"
    assert 0 <= body["spam_probability"] <= 1
    assert body["threshold"] == 0.5
    assert body["model_version"] == FAKE_MANIFEST["model_version"]


def test_output_contract_has_all_fields(client):
    body = client.post("/predict", json={"text": "hello"}).json()
    assert set(body) == {
        "label", "label_name", "spam_probability", "threshold",
        "model", "model_version", "device", "milliseconds",
    }


def test_predict_legitimate(client):
    response = client.post("/predict", json={"text": "Meeting moved to Thursday"})
    assert response.status_code == 200
    assert response.json()["label"] == 0


@pytest.mark.parametrize(
    "payload",
    [
        {"text": ""},                                   # empty text
        {"text": "   \n  "},                            # only whitespace
        {},                                             # text missing
        {"text": 123},                                  # not a string
        {"text": "hello", "sender": "a@b.com"},         # unknown field
        {"text": "x" * (main.MAX_CHARACTERS + 1)},      # too long
    ],
)
def test_invalid_input_returns_422(client, payload):
    assert client.post("/predict", json=payload).status_code == 422


def test_stats_count_requests(client):
    client.post("/predict", json={"text": "verify now"})
    client.post("/predict", json={"text": "lunch tomorrow"})
    stats = client.get("/stats").json()
    assert stats["requests"] == 2
    assert stats["spam_share"] == 0.5


def test_missing_model_gives_503(monkeypatch):
    with client_with(monkeypatch, error="No saved model") as test_client:
        assert test_client.get("/health").status_code == 503
        response = test_client.post("/predict", json={"text": "hello"})
        assert response.status_code == 503
        assert "not loaded" in response.json()["detail"]


def test_changed_model_files_give_503(monkeypatch):
    with client_with(monkeypatch, FakeModel(), file_problems=["changed file: model.joblib"]) as test_client:
        assert test_client.get("/health").status_code == 503
        response = test_client.post("/predict", json={"text": "hello"})
        assert response.status_code == 503
        assert "do not match the manifest" in response.json()["detail"]


def test_model_info_shows_version_and_threshold(client):
    info = client.get("/model").json()
    assert info["model_version"] == FAKE_MANIFEST["model_version"]
    assert info["decision_threshold"] == 0.5
    assert "files" not in info


def test_model_error_gives_500(monkeypatch):
    with client_with(monkeypatch, BrokenModel()) as test_client:
        response = test_client.post("/predict", json={"text": "hello"})
        assert response.status_code == 500
        assert test_client.get("/stats").json()["failures"] == 1