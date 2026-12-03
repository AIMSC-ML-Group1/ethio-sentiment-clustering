"""Check the headline numbers in the Streamlit app's data files against the final report.

Offline: reads only app/data/*.csv and app/artifacts/inference.json (no internet, no data/).
Expected values were checked against the final report text (abstract, Sections 3, 5 and 6).
"""

import csv
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
APP_DATA = ROOT / "app" / "data"
INFERENCE_JSON = ROOT / "app" / "artifacts" / "inference.json"


def _rows(name):
    """Rows of app/data/<name>.csv as a list of dicts (handles the UTF-8 BOM)."""
    with open(APP_DATA / f"{name}.csv", encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def _row(name, key, value):
    matches = [r for r in _rows(name) if r[key] == value]
    assert len(matches) == 1, f"{name}.csv: expected one row with {key}={value!r}, got {len(matches)}"
    return matches[0]


@pytest.fixture(scope="module")
def kmeans_metrics():
    return _row("metrics", "algorithm", "kmeans")


@pytest.fixture(scope="module")
def inference():
    with open(INFERENCE_JSON, encoding="utf-8") as fh:
        return json.load(fh)


# --- K-Means evaluation (report abstract, Tables 31-34) ---------------------------------

def test_kmeans_ari(kmeans_metrics):
    assert float(kmeans_metrics["ari"]) == pytest.approx(0.0702, abs=5e-5)


def test_kmeans_nmi(kmeans_metrics):
    assert float(kmeans_metrics["nmi"]) == pytest.approx(0.0940, abs=5e-5)


def test_kmeans_accuracy(kmeans_metrics):
    acc = float(kmeans_metrics["accuracy_indicator_mapping"])
    assert acc == pytest.approx(0.5171, abs=5e-5)
    assert round(acc, 3) == 0.517  # shown as 51.7%


def test_majority_baseline(kmeans_metrics):
    assert float(kmeans_metrics["majority_baseline_accuracy"]) == pytest.approx(0.476, abs=5e-4)


def test_kmeans_silhouette(kmeans_metrics):
    assert float(kmeans_metrics["silhouette"]) == pytest.approx(0.1858, abs=5e-5)


# --- Dataset size (report Sections 3 and 4) ---------------------------------------------

def test_clustered_comments():
    sizes = [int(r["comments"]) for r in _rows("cluster_sizes") if r["algorithm"] == "kmeans"]
    assert len(sizes) == 3
    assert sum(sizes) == 4290


def test_cleaning_raw_and_clean():
    rows = _rows("cleaning_report")
    assert int(rows[0]["remaining"]) == 33085
    assert "raw" in rows[0]["step"].lower()
    assert int(rows[-1]["remaining"]) == 5136


# --- Relevance filter check (report Table 8) --------------------------------------------

def test_relevance_precision_and_recall():
    rows = _rows("relevance_check")
    by_measure = {r["measure"].split(" (")[0].strip(): float(r["value"]) for r in rows}
    assert by_measure["precision"] == pytest.approx(0.8733, abs=5e-5)
    assert by_measure["estimated recall"] == pytest.approx(0.3861, abs=5e-5)


# --- Algorithm agreement (report Table 16) ----------------------------------------------

def test_kmeans_agglomerative_agreement():
    row = _row("algorithm_agreement", "algorithm", "agglomerative")
    assert float(row["kmeans"]) == pytest.approx(0.9907, abs=5e-5)


# --- Cluster names: data file vs app inference artifact (report Tables 15 and 17) ------

def test_cluster_mapping_matches_inference(inference):
    mapping = {
        r["cluster"]: r["sentiment"] for r in _rows("sentiment_mapping") if r["algorithm"] == "kmeans"
    }
    assert mapping == {"0": "positive", "1": "negative", "2": "neutral"}
    assert {str(k): v for k, v in inference["cluster_sentiment"].items()} == mapping


# --- App inference path reproduces the real K-Means clusters ----------------------------

def test_inference_consistency(inference):
    consistency = inference["consistency"]
    assert consistency["n_comments"] == 4290
    assert consistency["share_same_cluster"] >= 0.90
