"""End-to-end test of the whole pipeline - no API key, no internet, no model.

IMPORTANT: this test uses INVENTED comments, created only to check that the
code runs. They are written to a temporary folder that is deleted at the
end. They are never mixed with your real data and must never be submitted.

Like the real data, most invented comments are about ONE institute (Ethio
Telecom: its network, prices, telebirr, staff). Some are NOT about it (a
comment on a singer, a prayer); cleaning rule 6 must remove exactly those.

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

from src import clean, evaluate, pipeline  # noqa: E402
from src.config import load_config  # noqa: E402
from src.collect import RAW_COLUMNS  # noqa: E402
from src.utils import load_csv, save_csv, setup_logging  # noqa: E402

# The institute of the test. Written here, so the test does not depend on
# the patterns in config.yaml (tests/test_relevance.py checks those).
TEST_INSTITUTE = {
    "name": "Ethio Telecom",
    "name_terms": [r"ኢ[ትቲ]ዮ\s*-?\s*ቴ[ሌሊ]", r"ቴ[ሌሊ]ኮ[ምሙ]", r"ቴሌ\s?ብር",
                   r"\b(የ|በ|ለ|ከ)?ቴሌ(ው|ን|ም)?\b", r"ethio\s*-?\s*tel", r"tele\s?birr"],
    "service_terms": [r"ኔት\s?[ወዎ]ር[ክኩ]", r"\bnetwork", r"ኢን[ተቴ]ር\s?ኔ[ትቱ]", r"\binternet", r"ዳታ",
                      r"ፓ[ኬከ]ጅ|\bpackage", r"\b(የ|በ|ለ|ከ)?ሲም(\s?ካር|\b)", r"\bbalance\b"],
}

# Invented comments about the institute (name or a service).
POS_AM = ["ኢትዮ ቴሌኮም በጣም ጥሩ ስራ ነው", "ቴሌብር ጎበዝ በርቱ", "ቴሌ እናመሰግናለን ተባረኩ", "ኔትወርኩ ደስ ይላል ምርጥ ነው",
          "የቴሌ ሰራተኞች ጀግኖች ናችሁ እንወዳችኋለን", "ድንቅ ፓኬጅ ነው"]
NEG_AM = ["ኢትዮ ቴሌኮም ሌቦች ናቸው ያሳዝናል", "ኔትወርክ የለም አሳፋሪ ስራ ነው", "ቴሌ ውሸት ነው አታላዮች", "ዳታ በጣም ውድ ነው መጥፎ",
          "የቴሌ ዋጋ ጭማሪ ግፍ ነው ያሳፍራል", "ኢንተርኔት ጥሩ አይደለም ውድቀት ነው"]
NEU_AM = ["ቴሌብር እንዴት ነው የሚሰራው?", "ኢትዮ ቴሌኮም ቢሮ የት ነው?", "አዲሱ ፓኬጅ መቼ ይጀምራል?", "የሲም ካርድ ምዝገባ ነገ ይቀጥላል",
          "የቴሌ ስብሰባው በአዲስ አበባ ተካሄደ"]
POS_EN = ["telebirr works well, thank you", "I love ethio telecom service, well done", "Amazing network, god bless you",
          "Very nice package, proud of ethio telecom"]
NEG_EN = ["Ethio telecom is a lie, shame on you", "Terrible network, fake promises", "The worst internet, they are liars",
          "telebirr is not good, very bad service"]
NEU_EN = ["When will ethio telecom start the new service?", "Where is the telebirr office?",
          "What is the price of the new package?", "How do I check my balance on telebirr?"]
FILLER_AM = ["የዛሬው", "በአዲስ አበባ", "ስለ ኢኮኖሚው", "በክልሉ", "የከተማው", "ስለ ዋጋው"]
FILLER_EN = ["today", "in the city", "in my area", "this month", "again", "in Adama"]
# Invented comments that are NOT about the institute (rule 6 must remove them).
NOT_ABOUT = ["ዘፋኙ በጣም ጎበዝ ነው", "እግዚአብሔር ይመስገን አሜን", "I love this song", "ይህ ዘፈን ደስ ይላል",
             "Who is the singer of this song?", "ተዋናይቷ ቆንጆ ናት"]
# Special cases: (text, kind). The first three are about the institute.
EXTRA = [
    ("Galatoomaa telebirr baay'ee gaarii dha", "om"), ("Oromiyaa keessa network hin jiru", "om"),
    ("betam konjo new telebirr gobez", "am_latn"),
    ("👏👏👏❤️", "emoji_only"), ("😡😡", "emoji_only"), ("مرحبا بكم جميعا", "other"), ("12345 !!!", "junk"),
    ("Subscribe to my channel https://t.me/spam", "spam"), ("call me +251 911 234 567", "spam"), ("", "empty"),
]
EXTRA_ABOUT = {text for text, _ in EXTRA[:3]}


def make_fake_raw(n: int, seed: int) -> tuple[pd.DataFrame, dict[str, str], set[str]]:
    """Invent a raw dataset.

    Returns:
        (table, true sentiment per comment ID, IDs of comments NOT about the institute).
    """
    rng = random.Random(seed)
    sources = {"Channel A": "official", "Channel B": "media", "Channel C": "media", "Channel D": "other"}
    titles = ["ኢትዮ ቴሌኮም አዲስ ጥቅል", "የቴሌ ዋጋ ጭማሪ", "telebirr SuperApp", "ኢትዮ ቴሌኮም ማስታወቂያ", "Ethio telecom news"]
    rows, truth, not_about = [], {}, set()
    for i in range(n):
        source = rng.choice(list(sources))
        v = rng.randrange(5)
        video_id = f"{source[-1]}_v{v}"
        roll = rng.random()
        sentiment = None
        cid = f"c{i:05d}"
        if roll < 0.08:
            text, _ = rng.choice(EXTRA)
            if text not in EXTRA_ABOUT:
                not_about.add(cid)
        elif roll < 0.16:
            # A number at the end makes each one unique, so rule 5 (duplicates) keeps them.
            text = f"{rng.choice(NOT_ABOUT)} {i}"
            not_about.add(cid)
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
        if sentiment:
            truth[cid] = sentiment
        rows.append({
            "comment_id": cid, "text": text, "published_at": f"2026-{rng.choice(['09', '10', '11'])}-{rng.randrange(1, 28):02d}T10:00:00Z",
            "platform": "YouTube", "source": source, "source_type": sources[source], "channel_id": f"UC_{source[-1]}",
            "video_id": video_id, "video_title": titles[v], "video_published_at": "2026-09-01T08:00:00Z",
            "video_category_id": "25", "like_count": rng.randrange(20), "reply_count": 0, "is_reply": False,
            "parent_id": None, "collected_at": "2026-11-28T12:00:00Z",
        })
    return pd.DataFrame(rows, columns=RAW_COLUMNS), truth, not_about


def fake_encoder(texts: list[str]) -> np.ndarray:
    """Stand-in for the embedding model: hashed character 3-grams (64 numbers)."""
    out = np.zeros((len(texts), 64), dtype=np.float32)
    for i, text in enumerate(texts):
        for j in range(max(len(text) - 2, 1)):
            h = int(hashlib.md5(text[j: j + 3].encode("utf-8")).hexdigest(), 16)
            out[i, h % 64] += 1.0
        out[i, 0] += 1e-3
    return out


def check_rule_6(cfg: dict, raw: pd.DataFrame, cleaned: pd.DataFrame, report: pd.DataFrame, not_about: set[str]) -> None:
    """Rule 6 removes exactly the invented comments that are not about the institute."""
    # Rows left after rules 1-5 (same config, rule 6 switched off).
    cfg_off = copy.deepcopy(cfg)
    cfg_off["cleaning"]["about_institute"] = False
    before_6, _ = clean.clean_comments(raw, cfg_off)
    before_ids = set(before_6["comment_id"].astype(str))
    expected_removed = before_ids & not_about
    assert expected_removed, "the test data must have comments that are not about the institute"

    interim, tables = Path(cfg["paths"]["interim_dir"]), Path(cfg["paths"]["tables_dir"])
    removed = load_csv(interim / "comments_not_about_institute.csv")
    assert set(removed["comment_id"].astype(str)) == expected_removed
    assert set(cleaned["comment_id"].astype(str)) == before_ids - not_about
    assert not set(cleaned["comment_id"].astype(str)) & not_about

    step6 = report[report["step"].str.startswith("6. not about")]
    assert len(step6) == 1 and int(step6["removed"].iloc[0]) == len(expected_removed)
    assert step6["step"].iloc[0] == "6. not about Ethio Telecom"

    # Kept rows say why they were kept.
    assert {"about_match", "about_terms", "source_type"} <= set(cleaned.columns)
    assert set(cleaned["about_match"]) <= {"name", "service"} and (cleaned["about_terms"] != "").all()
    assert set(cleaned["about_match"]) == {"name", "service"}
    sample_row = cleaned[cleaned["text"].str.startswith("ኔትወርክ የለም")].iloc[0]
    assert sample_row["about_match"] == "service" and sample_row["about_terms"] == "ኔትወርክ"

    summary = load_csv(tables / "relevance_summary.csv")
    total = summary[summary["source"] == "all sources"].iloc[0]
    assert int(total["not about the institute (removed)"]) == len(expected_removed)
    assert int(total["all sources"]) == len(before_ids)


def run_tests() -> None:
    setup_logging(None)
    base = load_config()
    notes: list[str] = []
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        cfg = copy.deepcopy(base)
        cfg["paths"] = {k: tmp / Path(v).relative_to(base["project_root"]) for k, v in base["paths"].items()}
        for key, p in cfg["paths"].items():
            (p.parent if p.suffix else p).mkdir(parents=True, exist_ok=True)
        cfg["institute"] = copy.deepcopy(TEST_INSTITUTE)
        cfg["cleaning"]["about_institute"] = True
        cfg["evaluation"]["annotation_sample_size"] = 150
        cfg["evaluation"]["relevance_check_size"] = 40
        cfg["evaluation"]["scalability_sizes"] = [300, 600]
        cfg["visualize"]["tsne_sample"] = 500
        cfg["vectorize"]["pca_components"] = 20
        cfg["interpret"]["min_comments_per_source"] = 100

        raw, truth, not_about = make_fake_raw(4000, seed=1)
        # Two tiny extra sources (fewer than min_comments_per_source comments
        # each): copies of 30 comments with a unique ending, so they are not
        # duplicates. They must be pooled into "Other channels" (one small
        # source alone is not pooled).
        old_ids = list(truth)[:30]
        tiny = raw.set_index("comment_id").loc[old_ids].reset_index()
        tiny["comment_id"] = [f"t{i:03d}" for i in range(len(tiny))]
        tiny["source"] = [f"Tiny channel {i % 2 + 1}" for i in range(len(tiny))]
        tiny["source_type"], tiny["channel_id"] = "other", "UC_tiny"
        tiny["text"] = [f"{t} {i + 1}" for i, t in enumerate(tiny["text"])]
        truth.update({new: truth[old] for new, old in zip(tiny["comment_id"], old_ids)})
        raw = pd.concat([raw, tiny], ignore_index=True)[RAW_COLUMNS]
        save_csv(raw, cfg["paths"]["raw_dir"] / "comments_raw.csv")

        # ---- stages up to clustering ------------------------------------- #
        cleaned, report = pipeline.stage_clean(cfg)
        assert report["remaining"].iloc[-1] == len(cleaned) < len(raw)
        assert not cleaned["text"].str.contains("t.me").any(), "spam must be removed"
        assert cleaned["text"].map(lambda t: t.strip() != "").all()
        # The invented raw rows have no video_url: cleaning must fill it in.
        assert cleaned["video_url"].str.startswith("https://www.youtube.com/watch?v=").all()
        check_rule_6(cfg, raw, cleaned, report, not_about)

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
        # The relevance columns travel with the comments.
        assert {"source_type", "about_match", "about_terms"} <= set(analysis.columns)

        sample = pipeline.stage_annotation_sample(cfg)
        assert sample["label"].fillna("").eq("").all() and "cluster" not in " ".join(sample.columns)
        assert {"comment_id", "source", "source_type", "language", "text", "label", "about_institute",
                "true_language", "notes"} <= set(sample.columns)

        # Recall check file: a random sample of the comments removed by rule 6.
        ann_dir = Path(cfg["paths"]["annotation_dir"])
        check_path = ann_dir / "relevance_check.csv"
        has_check_file = check_path.exists()
        if has_check_file:
            check = load_csv(check_path)
            assert list(check.columns) == ["comment_id", "source", "video_title", "text", "about_institute", "notes"]
            n_removed = len(load_csv(Path(cfg["paths"]["interim_dir"]) / "comments_not_about_institute.csv"))
            assert n_removed > 40 and len(check) == 40 and check["comment_id"].is_unique
            assert set(check["comment_id"].astype(str)) <= not_about
            assert check["about_institute"].fillna("").eq("").all()
        else:
            notes.append("relevance_check.csv is not created by stage_annotation_sample (not tested)")

        results = pipeline.stage_cluster(cfg)
        for res in results.values():
            assert len(res.labels) == len(X) and set(np.unique(res.labels)) == {0, 1, 2}

        # ---- evaluation works BEFORE labels exist ------------------------- #
        tables = pipeline.stage_interpret(cfg)
        assert set(tables["sentiment_mapping"]["sentiment"]) == {"positive", "negative", "neutral"}
        by_source = tables["sentiment_by_source"]
        src_col = by_source.columns[0]
        assert not by_source[src_col].astype(str).str.startswith("Tiny").any(), "small sources must be pooled"
        assert any(str(s).startswith("Other channels") for s in by_source[src_col])
        assert "sentiment_by_source_type" in tables
        assert set(tables["sentiment_by_source_type"].iloc[:, 0].astype(str)) >= {"official", "media", "other"}
        assert "source_type" in set(tables["association_tests"].iloc[:, 0].astype(str))
        ev = pipeline.stage_evaluate(cfg, run_scalability=False, run_ablation=False)
        assert "ari" not in ev["metrics"].columns
        rel_path = Path(cfg["paths"]["tables_dir"]) / "relevance_check.csv"
        if rel_path.exists():
            rel = load_csv(rel_path)  # nothing checked yet: values are empty, no crash
            assert (rel["checked"] == 0).all() and rel["value"].isna().all()

        # Unit check: an empty relevance check does not crash.
        empty = evaluate.relevance_check(None, None, 10, 5)
        assert list(empty.columns) == ["measure", "checked", "yes", "no", "value", "meaning"]
        assert len(empty) == 2 and empty["value"].isna().all()

        # ---- fill in the labels (the test knows the invented truth) ------- #
        ann_path = ann_dir / "annotation_sample.csv"
        ann = load_csv(ann_path)
        short = {"positive": "pos", "negative": "N", "neutral": "neutral"}
        ann["label"] = [short[truth[c]] if i % 15 else "skip" for i, c in enumerate(ann["comment_id"].astype(str))]
        # Precision sample: 2 of the first 20 marked as "not about the institute".
        ann["about_institute"] = ""
        ann.loc[:19, "about_institute"] = ["no" if i < 2 else "yes" for i in range(20)]
        save_csv(ann, ann_path)
        again = pipeline.stage_annotation_sample(cfg)  # must NOT overwrite the labels
        assert again["label"].fillna("").ne("").all()
        assert (again["about_institute"].fillna("") != "").sum() == 20
        if has_check_file:
            check = load_csv(check_path)
            check["about_institute"] = ["yes" if i < 4 else "n" for i in range(len(check))]  # 4 of 40 missed
            save_csv(check, check_path)
            pipeline.stage_annotation_sample(cfg)  # must NOT overwrite the check either
            assert (load_csv(check_path)["about_institute"] == "yes").sum() == 4

        ev = pipeline.stage_evaluate(cfg)
        m = ev["metrics"].set_index("algorithm")
        assert {"silhouette", "davies_bouldin", "calinski_harabasz", "ari", "nmi", "seconds"} <= set(m.columns)
        assert len(ev["ablation"]) == 5 and len(ev["scalability"]) == 9
        print("\n", ev["metrics"].to_string(index=False))
        print("\n", ev["ablation"].to_string(index=False))
        relevance_done = False
        if rel_path.exists():
            rel = load_csv(rel_path).set_index("measure")
            p = rel.loc[evaluate.PRECISION_MEASURE]
            assert (p["checked"], p["yes"], p["no"]) == (20, 18, 2) and abs(p["value"] - 0.9) < 1e-9
            if has_check_file:
                ms = rel.loc[evaluate.MISSED_MEASURE]
                assert (ms["checked"], ms["yes"], ms["no"]) == (40, 4, 36) and abs(ms["value"] - 0.1) < 1e-9
                n_kept = len(cleaned)
                n_removed = len(load_csv(Path(cfg["paths"]["interim_dir"]) / "comments_not_about_institute.csv"))
                expected = n_kept * 0.9 / (n_kept * 0.9 + n_removed * 0.1)
                assert abs(rel.loc[evaluate.RECALL_MEASURE, "value"] - round(expected, 4)) < 1e-9
                relevance_done = True
            print("\n", rel.reset_index()[["measure", "checked", "yes", "no", "value"]].to_string(index=False))
        else:
            notes.append("stage_evaluate does not write tables/relevance_check.csv (not tested)")

        figures = pipeline.stage_visualize(cfg)
        assert len(figures) >= 12 and all(p.exists() and p.stat().st_size > 5000 for p in figures)
        assert any(p.name == "14_sentiment_by_source_type.png" for p in figures)

        final = load_csv(cfg["paths"]["processed_dir"] / "final_dataset.csv")
        assert {"cluster_kmeans", "sentiment_kmedoids", "sentiment", "topic", "month"} <= set(final.columns)
        assert {"source_type", "about_match", "about_terms"} <= set(final.columns)
        assert final["topic"].nunique() >= 3

        # ---- submission package ------------------------------------------ #
        from src.document import write_data_collection_doc
        from src.export import DATASET_COLUMNS, export_submission

        write_data_collection_doc(cfg)
        zip_path = export_submission(cfg, out_dir=tmp / "submission")
        assert zip_path.exists()
        exported = load_csv(tmp / "submission" / "dataset" / "comments_dataset.csv")
        assert len(exported) == len(cleaned) and exported["analysed"].sum() == len(final)
        assert {"video_url", "language", "sentiment_kmeans"} <= set(exported.columns)
        assert {"source_type", "about_match", "about_terms"} <= set(DATASET_COLUMNS)
        assert {"source_type", "about_match", "about_terms"} <= set(exported.columns)
        assert DATASET_COLUMNS.index("source_type") == DATASET_COLUMNS.index("source") + 1
        readiness = (tmp / "submission" / "READINESS.md").read_text(encoding="utf-8")
        lines = readiness.splitlines()
        # Fewer than 5,000 invented comments: this check must say TODO.
        assert any(l.startswith("| TODO |") and "5,000" in l for l in lines), readiness
        assert "| OK | At least 3 sources / channels" in readiness
        assert "| OK | Data collection documentation" in readiness
        assert "| OK | All comments are about one institute" in readiness
        if relevance_done:
            assert "| OK | Relevance filter checked by hand" in readiness
        assert (tmp / "submission" / "data_collection.md").exists()
        doc = (tmp / "submission" / "data_collection.md").read_text(encoding="utf-8")
        assert "Ethio Telecom" in doc

        # ---- the TF-IDF-only route (no embedding model at all) ------------ #
        cfg2 = copy.deepcopy(cfg)
        cfg2["vectorize"]["main_variant"] = "tfidf"
        _, X2 = pipeline.stage_vectorize(cfg2)
        assert np.isfinite(X2).all()

        if os.environ.get("KEEP_TEST_OUTPUT"):
            import shutil

            shutil.copytree(tmp, os.environ["KEEP_TEST_OUTPUT"], dirs_exist_ok=True)
    for note in notes:
        print("NOTE:", note)
    print("\nALL PIPELINE TESTS PASSED")


def test_pipeline_offline() -> None:
    run_tests()


if __name__ == "__main__":
    run_tests()
