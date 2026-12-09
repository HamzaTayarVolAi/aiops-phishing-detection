"""Compare single-email inference latency of the four saved classifiers.

Run from the project root: python src/benchmark.py
Only trusted local model artifacts should be loaded.
"""
import argparse
import gc
import json
import platform
import time
from hashlib import file_digest, sha256
from importlib.metadata import version
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from serving import LABEL_NAMES, load_model, model_device, spam_probability
from train import DATA_PATH, MODELS_DIR, ROOT, SEED, TEST_SIZE, load_dataset, normalize_text, split_dataset

MODEL_KEYS = ("nb", "lr", "cnn", "bert")
OUTPUT_DIR = ROOT / "results"


def hash_file(path):
    with path.open("rb") as source:
        return file_digest(source, "sha256").hexdigest()


def hash_model(folder):
    """Fingerprint all files of a saved model, outside the timed section."""
    digest = sha256()
    for path in sorted(folder.rglob("*")):
        if path.is_file():
            digest.update(path.relative_to(folder).as_posix().encode("utf-8"))
            digest.update(b"\0")
            digest.update(bytes.fromhex(hash_file(path)))
    return digest.hexdigest()


def classify_once(model, email):
    """Measure preprocessing + one prediction + class decision (batch size 1)."""
    start = time.perf_counter_ns()
    text = normalize_text(email)
    probability = spam_probability(model, text)
    label = int(probability >= 0.5)
    elapsed_ms = (time.perf_counter_ns() - start) / 1_000_000
    return label, probability, elapsed_ms


def benchmark_model(key, email, true_label, warmups, repeats):
    # The neural models normally pick an accelerator automatically. Force CPU
    # during loading so all four candidates use the same hardware.
    with patch("deep_models.pick_device", return_value=torch.device("cpu")):
        name, model = load_model(key)
    if model_device(model) != "cpu":
        raise RuntimeError(f"{name} was not loaded on CPU.")

    fingerprint = hash_model(MODELS_DIR / key)
    for _ in range(warmups):
        classify_once(model, email)

    predictions, probabilities, times = [], [], []
    for _ in range(repeats):
        label, probability, elapsed_ms = classify_once(model, email)
        predictions.append(label)
        probabilities.append(probability)
        times.append(elapsed_ms)

    labels = set(predictions)
    correct_count = sum(label == true_label for label in predictions)
    result = {
        "model_key": key,
        "model": name,
        "device": "cpu",
        "true_label": true_label,
        "prediction": LABEL_NAMES[predictions[0]] if len(labels) == 1 else "unstable",
        "correct_count": correct_count,
        "correct_all": correct_count == repeats,
        "spam_probability_mean": float(np.mean(probabilities)),
        "mean_ms": float(np.mean(times)),
        "median_ms": float(np.median(times)),
        "p95_ms": float(np.percentile(times, 95)),
        "min_ms": float(np.min(times)),
        "max_ms": float(np.max(times)),
        "repeats": repeats,
        "model_sha256": fingerprint,
    }
    measurements = [
        {"model_key": key, "iteration": i, "prediction": label,
         "spam_probability": probability, "latency_ms": elapsed_ms}
        for i, (label, probability, elapsed_ms) in enumerate(
            zip(predictions, probabilities, times), start=1
        )
    ]
    del model
    gc.collect()
    return result, measurements


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_PATH)
    parser.add_argument("--label", type=int, choices=[0, 1], default=0,
                        help="Select a legitimate (0) or spam/phishing (1) test email.")
    parser.add_argument("--repeats", type=int, default=100)
    parser.add_argument("--warmups", type=int, default=10)
    args = parser.parse_args()
    if args.repeats < 1 or args.warmups < 0:
        parser.error("--repeats must be positive and --warmups nonnegative.")

    for key in MODEL_KEYS:
        if not (MODELS_DIR / key / "model.json").is_file():
            parser.exit(2, f"Missing saved model: {key}. Train it first with "
                        f"python src/train.py --models {key}\n")

    # Reconstruct the existing stratified 80/20 split using train.py.
    emails, _ = load_dataset(args.data)
    (_, text_test, _, label_test), _ = split_dataset(emails)
    candidates = label_test[label_test == args.label]
    if candidates.empty:
        parser.exit(2, "No matching email in the test split.\n")
    # Deterministic choice, independent of model predictions and latency.
    row_index = candidates.index[0]
    email = str(text_test.loc[row_index])
    true_label = int(label_test.loc[row_index])
    dataset_hash = hash_file(args.data)
    email_hash = sha256(email.encode("utf-8")).hexdigest()

    print(f"\nDataset row index (zero-based): {row_index}")
    print(f"True label: {true_label} ({LABEL_NAMES[true_label]})")
    print(f"Email text:\n{email}\n")
    print(f"CPU | 1 thread | batch size 1 | {args.warmups} warm-ups | "
          f"{args.repeats} measured predictions per model\n")

    rows, measurements = [], []
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        for key in MODEL_KEYS:
            print(f"Benchmarking {key} ...", flush=True)
            row, samples = benchmark_model(key, email, true_label, args.warmups, args.repeats)
            rows.append(row)
            measurements.extend(samples)

    results = pd.DataFrame(rows).sort_values("median_ms", kind="stable").reset_index(drop=True)
    results.insert(0, "speed_rank", range(1, len(results) + 1))
    columns = ["speed_rank", "model", "prediction", "correct_all", "mean_ms", "median_ms", "p95_ms"]
    print("\nSingle-email latency comparison (milliseconds; lower is better)")
    print(results[columns].to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    fastest = results.iloc[0]
    correct = results[results["correct_all"]]
    winner = None if correct.empty else correct.iloc[0]
    print(f"\nFastest overall: {fastest['model']} ({fastest['median_ms']:.4f} ms median)")
    if winner is None:
        print("No model correctly classified this email on every measured prediction.")
    else:
        print(f"Fastest correct model: {winner['model']} ({winner['median_ms']:.4f} ms median)")

    # Save the raw measurements and summary, not the email content itself.
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    prefix = OUTPUT_DIR / "single_email_benchmark"
    results.to_csv(prefix.with_suffix(".csv"), index=False, float_format="%.9f")
    pd.DataFrame(measurements).to_csv(OUTPUT_DIR / "single_email_measurements.csv", index=False)
    metadata = {
        "dataset": args.data.name,
        "dataset_sha256": dataset_hash,
        "split_seed": SEED,
        "test_size": TEST_SIZE,
        "row_index_zero_based": int(row_index),
        "normalized_email_sha256": email_hash,
        "email_characters": len(email),
        "true_label": true_label,
        "device": "cpu",
        "cpu_threads": 1,
        "platform": platform.platform(),
        "processor": platform.processor() or platform.machine(),
        "python": platform.python_version(),
        "packages": {name: version(name) for name in (
            "numpy", "pandas", "scikit-learn", "torch", "transformers", "mlflow", "joblib", "threadpoolctl"
        )},
        "batch_size": 1,
        "warmups": args.warmups,
        "repeats": args.repeats,
        "threshold": 0.5,
        "ranking_metric": "median_ms",
        "timing_scope": "normalization, feature/token encoding, predict_proba, class decision",
        "model_loading_included": False,
        "http_latency_included": False,
        "fastest_model": str(fastest["model_key"]),
        "fastest_correct_model": None if winner is None else str(winner["model_key"]),
    }
    prefix.with_suffix(".json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"\nResults saved in {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
