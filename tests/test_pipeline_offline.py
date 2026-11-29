"""End-to-end test of the whole pipeline - no API key, no internet, no model.

IMPORTANT: this test uses INVENTED comments, created only to check that the
code runs. They are written to a temporary folder that is deleted at the
end. They are never mixed with your real data and must never be submitted.

The embedding model is replaced by a small fake function, so the test also
runs on a laptop without a GPU.

Run from the project folder:
    python tests/test_pipeline_offline.py
"""
from __future__ import annotations

import copy
import hashlib
import os
import random
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import pipeline  # noqa: E402
from src.config import load_config  # noqa: E402
from src.collect import RAW_COLUMNS  # noqa: E402
from src.utils import load_csv, save_csv, setup_logging  # noqa: E402

POS_AM = ["በጣም ጥሩ ዜና ነው", "ጎበዝ በርቱ", "እናመሰግናለን ተባረኩ", "ደስ ይላል ምርጥ ስራ", "ጀግኖች ናችሁ እንወዳችኋለን", "ድንቅ ፕሮግራም ነው"]
NEG_AM = ["ውሸት ነው አታላዮች", "አሳፋሪ ስራ ነው", "ሌቦች ናቸው ያሳዝናል", "መጥፎ ፕሮፓጋንዳ ነው", "ይህ ግፍ ነው ያሳፍራል", "ጥሩ አይደለም ውድቀት ነው"]
NEU_AM = ["ፕሮግራሙ መቼ ነው የሚጀምረው?", "ዜናው ስለ ምንድን ነው", "ይህ የት ነው የተቀረጸው?", "ቀጣዩ ክፍል ነገ ይቀርባል", "ስብሰባው በአዲስ አበባ ተካሄደ"]
POS_EN = ["This is a great video, thank you", "I love this channel, well done", "Amazing work, god bless you", "Very nice news, proud of you"]
NEG_EN = ["This is a lie, shame on you", "Terrible propaganda, fake news", "The worst report, they are liars", "This is not good, very bad work"]
NEU_EN = ["When is the next episode?", "Where was this video recorded?", "The meeting was in Addis Ababa", "What is the name of the reporter?"]
FILLER_AM = ["የዛሬው", "በአዲስ አበባ", "ስለ ኢኮኖሚው", "የስፖርት", "የመንግስት", "ስለ ትምህርት", "በክልሉ", "የሙዚቃ"]
FILLER_EN = ["today", "in the city", "about the economy", "about football", "from the government", "about schools"]
EXTRA = [
    ("Galatoomaa baay'ee gaarii dha", "om"), ("Oromiyaa keessa nagaa jira", "om"), ("betam konjo new gobez", "am_latn"),
    ("👏👏👏❤️", "emoji_only"), ("😡😡", "emoji_only"), ("مرحبا بكم جميعا", "other"), ("12345 !!!", "junk"),
    ("Subscribe to my channel https://t.me/spam", "spam"), ("call me +251 911 234 567", "spam"), ("", "empty"),
]


def make_fake_raw(n: int, seed: int) -> tuple[pd.DataFrame, dict[str, str]]:
    """Invent a raw dataset. Returns (table, true sentiment per comment ID)."""
    rng = random.Random(seed)
    sources = ["Channel A", "Channel B", "Channel C", "Channel D"]
    titles = ["የስፖርት ዜና", "ኢኮኖሚ እና ዋጋ", "የመንግስት መግለጫ", "አዲስ ሙዚቃ", "Evening news"]
    rows, truth = [], {}
    for i in range(n):
        source = rng.choice(sources)
        v = rng.randrange(5)
        video_id = f"{source[-1]}_v{v}"
        roll = rng.random()
        sentiment = None
        if roll < 0.08:
            text, _ = rng.choice(EXTRA)
        else:
            sentiment = rng.choices(["positive", "negative", "neutral"], weights=[0.4, 0.35, 0.25])[0]
            # Channel A is made more positive, channel D more negative.
            if source == "Channel A" and rng.random() < 0.4:
                sentiment = "positive"
            if source == "Channel D" and rng.random() < 0.4:
                sentiment = "negative"
            amharic = rng.random() < 0.75
            pool = {"positive": POS_AM if amharic else POS_EN, "negative": NEG_AM if amharic else NEG_EN,
                    "neutral": NEU_AM if amharic else NEU_EN}[sentiment]
            filler = rng.choice(FILLER_AM if amharic else FILLER_EN)
            text = f"{rng.choice(pool)} {filler} {rng.choice(pool) if rng.random() < 0.5 else ''}".strip()
            if sentiment == "positive" and rng.random() < 0.3:
                text += " 👏❤️"
            if sentiment == "negative" and rng.random() < 0.3:
                text += " 😡"
            if rng.random() < 0.05:
                text += f" {i}"  # make some texts unique
        cid = f"c{i:05d}"
        if sentiment:
            truth[cid] = sentiment
        rows.append({
            "comment_id": cid, "text": text, "published_at": f"2026-{rng.choice(['09', '10', '11'])}-{rng.randrange(1, 28):02d}T10:00:00Z",
            "platform": "YouTube", "source": source, "channel_id": f"UC_{source[-1]}", "video_id": video_id,
            "video_title": titles[v], "video_published_at": "2026-09-01T08:00:00Z", "video_category_id": "25",
            "like_count": rng.randrange(20), "reply_count": 0, "is_reply": False, "parent_id": None,
            "collected_at": "2026-11-28T12:00:00Z",
        })
    return pd.DataFrame(rows, columns=RAW_COLUMNS), truth


def fake_encoder(texts: list[str]) -> np.ndarray:
    """Stand-in for the embedding model: hashed character 3-grams (64 numbers)."""
    out = np.zeros((len(texts), 64), dtype=np.float32)
    for i, text in enumerate(texts):
        for j in range(max(len(text) - 2, 1)):
            h = int(hashlib.md5(text[j: j + 3].encode("utf-8")).hexdigest(), 16)
            out[i, h % 64] += 1.0
        out[i, 0] += 1e-3
    return out


def run_tests() -> None:
    setup_logging(None)
    base = load_config()
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        cfg = copy.deepcopy(base)
        cfg["paths"] = {k: tmp / Path(v).relative_to(base["project_root"]) for k, v in base["paths"].items()}
        for key, p in cfg["paths"].items():
            (p.parent if p.suffix else p).mkdir(parents=True, exist_ok=True)
        cfg["evaluation"]["annotation_sample_size"] = 150
        cfg["evaluation"]["scalability_sizes"] = [300, 600]
        cfg["visualize"]["tsne_sample"] = 500
        cfg["vectorize"]["pca_components"] = 20

        raw, truth = make_fake_raw(4000, seed=1)
        save_csv(raw, cfg["paths"]["raw_dir"] / "comments_raw.csv")

        # ---- stages up to clustering ------------------------------------- #
        cleaned, report = pipeline.stage_clean(cfg)
        assert report["remaining"].iloc[-1] == len(cleaned) < len(raw)
        assert not cleaned["text"].str.contains("t.me").any(), "spam must be removed"
        assert cleaned["text"].map(lambda t: t.strip() != "").all()
        # The invented raw rows have no video_url: cleaning must fill it in.
        assert cleaned["video_url"].str.startswith("https://www.youtube.com/watch?v=").all()

        with_lang, lang_table = pipeline.stage_langid(cfg)
        assert {"am", "en"} <= set(with_lang["language"])
        assert (with_lang.loc[with_lang["text"].str.contains("Galatoomaa"), "language"] == "om").all()

        pre = pipeline.stage_preprocess(cfg)
        assert {"text_embed", "text_tokens", "text_stem", "text_tfidf", "lex_pos", "lex_neg", "emoji_pos",
                "is_question"} <= set(pre.columns)
        # One stem per token, and stemming must actually join some forms.
        assert (pre["text_tokens"].str.split().str.len() == pre["text_stem"].str.split().str.len()).all()
        groups = load_csv(cfg["paths"]["tables_dir"] / "stemming_groups.csv")
        assert len(groups) > 0 and (groups["n_forms"] >= 2).all()

        analysis, X = pipeline.stage_vectorize(cfg, encoder=fake_encoder)
        assert len(analysis) == len(X) and set(analysis["language"]) <= {"am", "en"}
        assert np.isfinite(X).all()
        # 20 PCA components + the two default indicators (positive, negative).
        assert X.shape[1] == 22, X.shape

        sample =pipeline.stage_annotation_sample(cfg)
        assert sample["label"].fillna("").eq("").all() and "cluster" not in " ".join(sample.columns)

        results = pipeline.stage_cluster(cfg)
        for res in results.values():
            assert len(res.labels) == len(X) and set(np.unique(res.labels)) == {0, 1, 2}

        # ---- evaluation works BEFORE labels exist ------------------------- #
        tables = pipeline.stage_interpret(cfg)
        assert set(tables["sentiment_mapping"]["sentiment"]) == {"positive", "negative", "neutral"}
        ev = pipeline.stage_evaluate(cfg, run_scalability=False, run_ablation=False)
        assert "ari" not in ev["metrics"].columns

        # ---- fill in the labels (the test knows the invented truth) ------- #
        ann_path = cfg["paths"]["annotation_dir"] / "annotation_sample.csv"
        ann = load_csv(ann_path)
        short = {"positive": "pos", "negative": "N", "neutral": "neutral"}
        ann["label"] = [short[truth[c]] if i % 15 else "skip" for i, c in enumerate(ann["comment_id"].astype(str))]
        save_csv(ann, ann_path)
        again = pipeline.stage_annotation_sample(cfg)  # must NOT overwrite the labels
        assert again["label"].fillna("").ne("").all()

        ev = pipeline.stage_evaluate(cfg)
        m = ev["metrics"].set_index("algorithm")
        assert {"silhouette", "davies_bouldin", "calinski_harabasz", "ari", "nmi", "seconds"} <= set(m.columns)
        assert len(ev["ablation"]) == 5 and len(ev["scalability"]) == 9
        print("\n", ev["metrics"].to_string(index=False))
        print("\n", ev["ablation"].to_string(index=False))

        figures = pipeline.stage_visualize(cfg)
        assert len(figures) >= 12 and all(p.exists() and p.stat().st_size > 5000 for p in figures)

        final = load_csv(cfg["paths"]["processed_dir"] / "final_dataset.csv")
        assert {"cluster_kmeans", "sentiment_kmedoids", "sentiment", "topic", "month"} <= set(final.columns)
        assert final["topic"].nunique() >= 3

        # ---- submission package ------------------------------------------ #
        from src.document import write_data_collection_doc
        from src.export import export_submission

        write_data_collection_doc(cfg)
        zip_path = export_submission(cfg, out_dir=tmp / "submission")
        assert zip_path.exists()
        exported = load_csv(tmp / "submission" / "dataset" / "comments_dataset.csv")
        assert len(exported) == len(cleaned) and exported["analysed"].sum() == len(final)
        assert {"video_url", "language", "sentiment_kmeans"} <= set(exported.columns)
        readiness = (tmp / "submission" / "READINESS.md").read_text(encoding="utf-8")
        assert "| TODO | At least 5,000 comments collected" in readiness  # 4,000 invented rows
        assert "| OK | At least 3 sources / channels" in readiness
        assert "| OK | Data collection documentation" in readiness
        assert (tmp / "submission" / "data_collection.md").exists()

        # ---- the TF-IDF-only route (no embedding model at all) ------------ #
        cfg2 = copy.deepcopy(cfg)
        cfg2["vectorize"]["main_variant"] = "tfidf"
        _, X2 = pipeline.stage_vectorize(cfg2)
        assert np.isfinite(X2).all()

        if os.environ.get("KEEP_TEST_OUTPUT"):
            import shutil

            shutil.copytree(tmp, os.environ["KEEP_TEST_OUTPUT"], dirs_exist_ok=True)
    print("\nALL PIPELINE TESTS PASSED")


def test_pipeline_offline() -> None:
    run_tests()


if __name__ == "__main__":
    run_tests()
