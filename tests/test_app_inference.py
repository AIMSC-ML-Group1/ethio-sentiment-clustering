"""Offline tests of app/inference.py (the "Try a comment" page logic).

No internet and no embedding model: the sentence encoder is replaced by a
FAKE one that returns a deterministic random unit vector for each text.

All example sentences below are INVENTED for this test. They are not real
comments. The words they use come from resources/sentiment_lexicon.csv and
resources/emoji_polarity.csv.

The last test uses the real processed data only if it exists locally
(data/processed/); otherwise it is skipped. It prints no comment text.

Run from the project folder:
    python -m pytest tests/test_app_inference.py -q
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
APP_DIR = PROJECT_ROOT / "app"
for p in (str(PROJECT_ROOT), str(APP_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import inference  # noqa: E402
from src.preprocess import count_sentiment_words, normalize_for_matching  # noqa: E402

PROCESSED = PROJECT_ROOT / "data" / "processed"
EMB_DIM = 768


# --------------------------------------------------------------------------- #
# Fixtures and helpers
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def art() -> inference.Artifacts:
    return inference.load_artifacts()


@pytest.fixture(scope="module")
def res() -> dict:
    return inference.load_resources()


def fake_encoder(texts: list[str]) -> np.ndarray:
    """Deterministic random unit vector per text (seeded by a hash of the text)."""
    out = []
    for t in texts:
        seed = int.from_bytes(hashlib.sha256(t.encode("utf-8")).digest()[:8], "little")
        v = np.random.default_rng(seed).standard_normal(EMB_DIM)
        out.append(v / np.linalg.norm(v))
    return np.vstack(out)


# Invented sentences. Each covers one feature of the word-counting rule.
INVENTED_SENTENCES = [
    # English positive / negative words
    "The network is good and the staff are great.",
    "Very bad service, the worst internet and slow data.",
    "Excellent support, thank you, I love this app",
    "Terrible prices and poor coverage in our area",
    # English negation (window of two words before the listed word)
    "The connection is not good today",
    "It is never bad here",
    "The call center wasn't helpful but the data was good",
    "not, good",                      # a comma ends the clause: no negation
    "never mind. the speed is great",  # full stop ends the clause
    "nothing good",
    # Amharic words
    "ጥሩ ስራ ነው",
    "አሪፍ አገልግሎት ጎበዝ",
    "መጥፎ ኔትወርክ ደካማ",
    "ደስ ይላል በጣም",
    # Amharic negation after the word
    "ጥሩ አይደለም",
    "አገልግሎቱ ጥሩ አይደለም።",
    "መጥፎ አይደለም",
    "ጥሩ ነው። አይደለም ብሎ ማለት",    # negator within 3 words after (clause stops do not apply after)
    # Mixed with emojis (emojis are counted separately, not by the word rule)
    "good 😍👍",
    "bad 😡👎",
    "ጥሩ ❤ መጥፎ 😠",
    "",
    "12345",
]


# --------------------------------------------------------------------------- #
# (1) artifacts
# --------------------------------------------------------------------------- #
def test_load_artifacts_shapes(art):
    assert art.global_mean.shape == (EMB_DIM,)
    assert sorted(art.language_means) == ["am", "en"]
    for g in ("am", "en"):
        assert art.language_means[g].shape == (EMB_DIM,)
    assert art.pca_mean.shape == (EMB_DIM,)
    assert art.projection.shape == (EMB_DIM, 50)
    assert art.centers.shape == (3, 52)
    assert art.sent_mean.shape == (2,) and art.sent_std.shape == (2,)
    assert np.all(art.sent_std > 0)
    assert sorted(art.cluster_sentiment) == [0, 1, 2]
    assert sorted(art.cluster_sentiment.values()) == ["negative", "neutral", "positive"]


# --------------------------------------------------------------------------- #
# (2) indicator words == count_sentiment_words
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("sentence", INVENTED_SENTENCES)
def test_find_indicator_words_matches_pipeline_counts(sentence, res):
    norm = normalize_for_matching(sentence)
    matches = inference.find_indicator_words(norm, res)
    pos = sum(m.counted_as == "positive" for m in matches)
    neg = sum(m.counted_as == "negative" for m in matches)
    assert (pos, neg) == count_sentiment_words(norm, res)
    for m in matches:
        assert norm[m.start:m.end] == m.word
        assert m.negated == (m.counted_as != m.listed_as)
    assert [m.start for m in matches] == sorted(m.start for m in matches)


def test_invented_sentences_exercise_the_rules(res):
    """The sentence list really covers both polarities and both negation directions."""
    def counts(s):
        return count_sentiment_words(normalize_for_matching(s), res)

    assert counts("The network is good and the staff are great.") == (2, 0)
    assert counts("The connection is not good today") == (0, 1)
    assert counts("It is never bad here") == (1, 0)
    assert counts("not, good") == (1, 0)
    assert counts("ጥሩ ስራ ነው") == (1, 0)
    assert counts("ጥሩ አይደለም") == (0, 1)
    assert counts("መጥፎ አይደለም") == (1, 0)
    negated = [m for s in INVENTED_SENTENCES
               for m in inference.find_indicator_words(normalize_for_matching(s), res) if m.negated]
    assert any(m.listed_as == "positive" for m in negated)
    assert any(m.listed_as == "negative" for m in negated)


def test_emojis_counted(art, res):
    pred = inference.analyse_text("good service 😍👍 but 😡", res, art)
    assert pred.positive_words == 1
    assert pred.positive_emojis == ["😍", "👍"]
    assert pred.negative_emojis == ["😡"]
    assert pred.positive_total == 3 and pred.negative_total == 1


# --------------------------------------------------------------------------- #
# (3) unsupported texts
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "text",
    [
        "😍👍🙏",                                                    # emoji only
        "Tajaajilli kun baay'ee gaarii dha, galatoomaa. Nuti hin jirru",  # Afaan Oromo
        "the and is it of to",                                       # stop words only
    ],
    ids=["emoji_only", "afaan_oromo", "stop_words_only"],
)
def test_analyse_text_unsupported(text, art, res):
    pred = inference.analyse_text(text, res, art)
    assert pred.supported is False
    assert pred.reason
    out = inference.predict(text, fake_encoder, res, art)
    assert out.cluster is None and out.sentiment is None and out.distances == {}


def test_stop_words_only_reason(art, res):
    pred = inference.analyse_text("the and is it of to", res, art)
    assert pred.language == "en"
    assert pred.n_tokens == 0
    assert "stop words" in pred.reason


def test_afaan_oromo_reason(art, res):
    pred = inference.analyse_text("Tajaajilli kun baay'ee gaarii dha, galatoomaa. Nuti hin jirru", res, art)
    assert pred.language == "om"


# --------------------------------------------------------------------------- #
# (4) predict with a fake encoder
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "text",
    ["The network was fine this morning", "ኔትወርኩ ዛሬ ጠዋት ይሰራ ነበር", "good service 😍", "ጥሩ አይደለም"],
)
def test_predict_with_fake_encoder(text, art, res):
    pred = inference.predict(text, fake_encoder, res, art)
    assert pred.supported, pred.reason
    assert pred.language in ("am", "en")
    assert pred.cluster in {0, 1, 2}
    assert pred.sentiment == art.cluster_sentiment[pred.cluster]
    assert sorted(pred.distances) == [0, 1, 2]
    assert all(np.isfinite(v) and v >= 0 for v in pred.distances.values())
    assert pred.distances[pred.cluster] == min(pred.distances.values())
    assert pred.features is not None and pred.features.shape == (52,)


def test_featurize_shape_and_assign(art):
    emb = fake_encoder(["query: any invented text"])[0]
    f = inference.featurize(emb, "en", 2, 0, art)
    assert f.shape == (52,)
    assert np.all(np.isfinite(f))
    c, d = inference.assign(f, art)
    assert c == min(d, key=d.get)


# --------------------------------------------------------------------------- #
# (5) strong indicators land in the matching cluster
# --------------------------------------------------------------------------- #
STRONG_POSITIVE = [
    "Excellent service, great network, thank you, I love it 😍👍❤🙏💯",
    "ጥሩ አገልግሎት፣ አሪፍ ኔትወርክ፣ ጎበዝ ሰራተኞች ደስ ይላል 😍👍❤🙏",
]
STRONG_NEGATIVE = [
    "Terrible service, worst network, bad and slow, poor coverage 😡👎🤬😞💔",
    "መጥፎ አገልግሎት፣ ደካማ ኔትወርክ፣ አስቀያሚ ሌባ 😡👎🤬😠",
]


@pytest.mark.parametrize("text", STRONG_POSITIVE)
def test_strong_positive_lands_in_positive_cluster(text, art, res):
    pred = inference.predict(text, fake_encoder, res, art)
    assert pred.supported, pred.reason
    assert pred.positive_total >= 6 and pred.negative_total == 0
    assert pred.sentiment == "positive"


@pytest.mark.parametrize("text", STRONG_NEGATIVE)
def test_strong_negative_lands_in_negative_cluster(text, art, res):
    pred = inference.predict(text, fake_encoder, res, art)
    assert pred.supported, pred.reason
    assert pred.negative_total >= 6 and pred.positive_total == 0
    assert pred.sentiment == "negative"


# --------------------------------------------------------------------------- #
# (6) consistency on the real training comments (only if they exist locally)
# --------------------------------------------------------------------------- #
def test_training_consistency_matches_inference_json(art, res):
    emb_path = PROCESSED / "embeddings.npy"
    data_path = PROCESSED / "analysis_dataset.csv"
    labels_path = PROCESSED / "cluster_labels.csv"
    if not (emb_path.exists() and data_path.exists() and labels_path.exists()):
        pytest.skip("data/processed embeddings / analysis_dataset / cluster_labels not available")

    import pandas as pd
    from src.utils import load_csv

    df = load_csv(data_path)
    emb = np.load(emb_path)
    labels = pd.read_csv(labels_path, encoding="utf-8-sig", dtype={"comment_id": str})
    assert len(df) == len(emb) == len(labels)
    assert labels["comment_id"].tolist() == df["comment_id"].astype(str).tolist()

    km = labels["kmeans"].to_numpy()
    stored_lang = df["language"].astype(str).to_numpy()
    app_labels = np.empty(len(df), dtype=int)
    lang_differs = 0
    for i, text in enumerate(df["text"].astype(str)):
        pred = inference.analyse_text(text, res, art)
        language = pred.language
        if language not in art.language_means:
            # The pipeline's stored language is used only if the detector disagrees.
            language = stored_lang[i]
        lang_differs += int(language != stored_lang[i])
        f = inference.featurize(emb[i], language, pred.positive_total, pred.negative_total, art)
        app_labels[i], _ = inference.assign(f, art)

    share = float((app_labels == km).mean())
    expected = float(art.info["consistency"]["share_same_cluster"])
    assert lang_differs == 0, f"{lang_differs} comments: detected language differs from the stored one"
    assert abs(share - expected) <= 0.0005, f"share {share:.5f} vs inference.json {expected:.4f}"


def test_inference_json_consistency_fields():
    info = json.loads((APP_DIR / "artifacts" / "inference.json").read_text(encoding="utf-8"))
    c = info["consistency"]
    assert 0.0 <= c["share_same_cluster"] <= 1.0
    assert c["n_comments"] == info["n_training_comments"]


def test_word_lists_unchanged_since_export():
    """If resources/ changed after the export, re-run the pipeline and scripts/export_app_artifacts.py."""
    import hashlib
    info = json.loads((PROJECT_ROOT / "app" / "artifacts" / "inference.json").read_text(encoding="utf-8"))
    for name, digest in info["resources_sha256"].items():
        assert hashlib.sha256((PROJECT_ROOT / "resources" / name).read_bytes()).hexdigest() == digest, (
            f"resources/{name} changed after the app artifacts were exported")
