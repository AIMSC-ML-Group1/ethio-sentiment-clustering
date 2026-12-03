"""Export the numbers the Streamlit app needs to place a NEW comment in a cluster.

Run from the project folder, after the pipeline has finished:

    python scripts/export_app_artifacts.py

The pipeline does not save its fitted PCA (``vectorize._pca_block`` calls
``fit_transform`` and keeps only the result). This script rebuilds every
step of the main feature variant (``emb_centered_sent``) from the saved
pipeline files and ``config.yaml``:

    raw embedding  -> minus the overall mean
                   -> minus the mean of its language        (groups of 20+)
                   -> [minus the mean of its video]         (NOT possible for a new comment)
                   -> unit length -> PCA -> divide by the block scale
    word / emoji counts -> log(1 + count) -> standardise -> times sqrt(weight / 2)

It then VERIFIES that these parameters reproduce ``data/processed/features.npy``
exactly (``np.allclose``) and stops with an error if they do not.

Finally it measures what the missing video step costs: all training
comments are sent through the app's path (language centring only) and
their nearest K-Means centre is compared with their real cluster.

Output (numbers only - no comment text, no IDs):
    app/artifacts/inference.npz    mean vectors, PCA, scales, K-Means centres
    app/artifacts/inference.json   settings, cluster -> sentiment mapping, check results
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import normalize

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config  # noqa: E402
from src.preprocess import count_sentiment_words, load_resources, normalize_for_matching  # noqa: E402
from src.textutils import find_emojis  # noqa: E402
from src.utils import load_csv  # noqa: E402
from src.vectorize import _pca_block, center_embeddings, sentiment_block  # noqa: E402

ATOL = 1e-5  # features.npy is float32
# Word lists the app reads at run time. Their hashes are saved so a test can
# notice when they change after the export (the saved scaling would then be stale).
RESOURCE_FILES = ("sentiment_lexicon.csv", "emoji_polarity.csv", "stopwords_am.txt", "stopwords_en.txt",
                  "stopwords_om.txt", "stem_exceptions.txt")


class VerificationError(RuntimeError):
    """The exported parameters do not reproduce the pipeline's features."""


def fail(message: str) -> None:
    raise VerificationError(message)


def main(out_dir: Path) -> dict:
    cfg = load_config()
    v = cfg["vectorize"]
    if v["main_variant"] != "emb_centered_sent":
        fail(f"This script supports only the variant 'emb_centered_sent', config has '{v['main_variant']}'.")
    if not (v.get("center_by_language", True) and v.get("center_by_video", True)):
        fail("This script assumes centring by language AND by video (as in the final run).")
    seed = int(cfg["project"]["seed"])
    n_comp = int(v.get("pca_components", 50))
    min_group = int(v.get("min_group_size", 20))
    weight = float(v.get("sentiment_weight", 0.5))
    sent_feats = list(v.get("sentiment_features", ["positive", "negative"]))
    if sent_feats != ["positive", "negative"]:
        fail(f"Expected sentiment_features [positive, negative], got {sent_feats}.")

    processed = cfg["paths"]["processed_dir"]
    tables = cfg["paths"]["tables_dir"]
    df = load_csv(processed / "analysis_dataset.csv")
    for col in ("text", "text_embed"):
        df[col] = df[col].fillna("").astype(str)
    emb = np.load(processed / "embeddings.npy")
    feats = np.load(processed / "features.npy")
    centers = np.load(processed / "kmeans_centers.npy")
    labels = pd.read_csv(processed / "cluster_labels.csv", dtype={"comment_id": str})
    meta = json.loads((processed / "embeddings_meta.json").read_text(encoding="utf-8"))

    # ---- 0. the saved files belong together ---------------------------------
    ids = df["comment_id"].astype(str).tolist()
    if meta.get("comment_ids") != ids:
        fail("embeddings_meta.json comment IDs do not match analysis_dataset.csv (row order differs).")
    if labels["comment_id"].tolist() != ids:
        fail("cluster_labels.csv rows do not match analysis_dataset.csv.")
    if meta.get("model") != v["embedding_model"]:
        fail(f"Embeddings were made with {meta.get('model')}, config says {v['embedding_model']}.")
    if not (len(df) == len(emb) == len(feats)):
        fail(f"Row counts differ: table {len(df)}, embeddings {len(emb)}, features {len(feats)}.")
    print(f"[0] {len(df)} comments, embeddings {emb.shape}, features {feats.shape}: files match.")

    # ---- 1. centring, rebuilt step by step ----------------------------------
    E = emb.astype(np.float64)
    global_mean = E.mean(axis=0)
    E = E - global_mean
    lang = df["language"].astype(str).to_numpy()
    lang_means: dict[str, np.ndarray] = {}
    for g in np.unique(lang):
        idx = np.flatnonzero(lang == g)
        if len(idx) >= min_group:
            lang_means[g] = E[idx].mean(axis=0)
            E[idx] -= lang_means[g]
    E_lang = E.copy()  # what the app can do for a new comment
    vid = df["video_id"].astype(str).to_numpy()
    n_video_groups = 0
    for g in np.unique(vid):
        idx = np.flatnonzero(vid == g)
        if len(idx) >= min_group:
            E[idx] -= E[idx].mean(axis=0)
            n_video_groups += 1
    centred = normalize(E).astype(np.float32)
    project_centred = center_embeddings(emb, df, True, True, min_group)
    if not np.allclose(centred, project_centred, atol=ATOL):
        fail("Step-by-step centring differs from src.vectorize.center_embeddings.")
    analysed = sorted(str(x) for x in cfg["analysis"]["languages"])
    if sorted(lang_means) != analysed:
        fail(f"Languages with a language mean {sorted(lang_means)} differ from analysis.languages {analysed}; "
             "the app assumes every analysed language was centred.")
    print(f"[1] centring rebuilt: languages {sorted(lang_means)}, {n_video_groups} video groups of {min_group}+.")

    # ---- 2. PCA, refit exactly as _pca_block does ---------------------------
    k = int(min(n_comp, centred.shape[1], max(centred.shape[0] - 1, 1)))
    pca = PCA(n_components=k, random_state=seed)
    Z = pca.fit_transform(centred)  # exactly what _pca_block does
    pca_scale = float(np.sqrt(Z.var(axis=0).sum()))
    if not np.allclose(Z / pca_scale, _pca_block(centred, n_comp, seed), atol=ATOL):
        fail("Refitted PCA differs from src.vectorize._pca_block (PCA is not reproducible here).")
    if not np.allclose(Z / pca_scale, feats[:, :k], atol=ATOL):
        fail(f"Refitted PCA does not reproduce features.npy[:, :{k}].")
    # With the 'randomized' solver (chosen automatically for this data size),
    # fit_transform returns U*S of an APPROXIMATE SVD, which is not exactly
    # (X - mean) @ components.T. pca.transform() would therefore NOT give the
    # training features back. U*S lies in the column space of (X - mean), so
    # an exact linear map W exists: solve (X - mean) @ W = Z by least squares.
    Xc = centred.astype(np.float64) - pca.mean_
    W, *_ = np.linalg.lstsq(Xc, Z.astype(np.float64), rcond=None)
    manual = (Xc @ W) / pca_scale
    if not np.allclose(manual, feats[:, :k], atol=ATOL):
        diff = float(np.abs(manual - feats[:, :k]).max())
        fail(f"Linear projection W does not reproduce features.npy[:, :{k}] (max difference {diff:.2e}).")
    standard = (Xc @ pca.components_.T) / pca_scale
    std_diff = float(np.abs(standard - feats[:, :k]).max())
    print(f"[2] PCA({k}, random_state={seed}, solver '{pca._fit_svd_solver}') refitted; projection W reproduces "
          f"features.npy columns 0-{k - 1}. (Standard pca.transform would differ by up to {std_diff:.4f}.)")

    # ---- 3. sentiment indicator block ---------------------------------------
    raw_pos = df["lex_pos"].to_numpy(float) + df["emoji_pos"].to_numpy(float)
    raw_neg = df["lex_neg"].to_numpy(float) + df["emoji_neg"].to_numpy(float)
    F = np.log1p(np.column_stack([raw_pos, raw_neg]))
    sent_mean, sent_std = F.mean(axis=0), F.std(axis=0)
    sent_std[sent_std == 0] = 1.0
    sent_factor = float(np.sqrt(weight / F.shape[1]))
    S = (F - sent_mean) / sent_std * sent_factor
    if not np.allclose(S, sentiment_block(df, weight, sent_feats), atol=ATOL):
        fail("Rebuilt sentiment block differs from src.vectorize.sentiment_block.")
    if not np.allclose(S, feats[:, k:], atol=ATOL):
        fail("Sentiment block does not reproduce the last columns of features.npy.")
    full = np.hstack([manual, S])
    if not np.allclose(full, feats, atol=ATOL):
        fail("Full rebuilt matrix differs from features.npy.")
    print(f"[3] sentiment block (weight {weight}) reproduces features.npy columns {k}-{k + 1}. "
          f"Max |difference| over the whole matrix: {float(np.abs(full - feats).max()):.2e}.")

    # ---- 4. K-Means centres and mapping -------------------------------------
    def nearest(X: np.ndarray) -> np.ndarray:
        d = ((X[:, None, :] - centers[None, :, :].astype(np.float64)) ** 2).sum(axis=2)
        return d.argmin(axis=1)

    km = labels["kmeans"].to_numpy(int)
    own = nearest(feats.astype(np.float64))
    if not np.array_equal(own, km):
        fail(f"Nearest K-Means centre disagrees with the saved labels for {int((own != km).sum())} comments.")
    mapping = pd.read_csv(tables / "sentiment_mapping.csv", encoding="utf-8-sig")
    mapping = mapping[mapping["algorithm"] == "kmeans"]
    cluster_sentiment = {str(int(c)): str(s) for c, s in zip(mapping["cluster"], mapping["sentiment"])}
    if sorted(cluster_sentiment) != [str(i) for i in range(len(centers))]:
        fail(f"sentiment_mapping.csv does not cover clusters 0..{len(centers) - 1}: {cluster_sentiment}.")
    std_labels = nearest(np.hstack([standard, S]))
    std_changed = int((std_labels != km).sum())
    print(f"[4] nearest saved centre = saved K-Means label for all comments. Mapping: {cluster_sentiment}. "
          f"(With the standard pca.transform, {std_changed} comments would change cluster.)")

    # ---- 5. the app's word counting matches the pipeline's -------------------
    res = load_resources()
    app_pos, app_neg = np.zeros(len(df)), np.zeros(len(df))
    for i, text in enumerate(df["text"]):
        lp, ln = count_sentiment_words(normalize_for_matching(text), res)
        emojis = find_emojis(text)
        app_pos[i] = lp + sum(e in res["emoji_pos"] for e in emojis)
        app_neg[i] = ln + sum(e in res["emoji_neg"] for e in emojis)
    count_mismatch = int(((app_pos != raw_pos) | (app_neg != raw_neg)).sum())
    if count_mismatch:
        fail(f"{count_mismatch} comments get different indicator counts with the current word lists than in "
             "the pipeline run. Re-run the pipeline (or restore resources/) before exporting.")
    print(f"[5] indicator counts recomputed from text with the current word lists: "
          f"{count_mismatch} of {len(df)} comments differ from the saved counts.")

    # ---- 6. consistency of the app path (no video centring) -----------------
    Ea = normalize(E_lang)
    app_block = ((Ea - pca.mean_) @ W) / pca_scale
    F_app = np.log1p(np.column_stack([app_pos, app_neg]))
    app_X = np.hstack([app_block, (F_app - sent_mean) / sent_std * sent_factor])
    app_labels = nearest(app_X)
    same = float((app_labels == km).mean())
    ari = float(adjusted_rand_score(km, app_labels))
    per_cluster = {
        cluster_sentiment[str(c)]: round(float((app_labels[km == c] == c).mean()), 4) for c in range(len(centers))
    }
    lang_same = {g: round(float((app_labels[lang == g] == km[lang == g]).mean()), 4) for g in sorted(lang_means)}
    in_video_group = np.isin(vid, [g for g in np.unique(vid) if (vid == g).sum() >= min_group])
    print(f"[6] app path (language centring only): {same:.2%} same cluster, ARI {ari:.4f}. "
          f"Per cluster {per_cluster}; per language {lang_same}.")

    # ---- 7. save -------------------------------------------------------------
    out_dir.mkdir(parents=True, exist_ok=True)
    lang_order = sorted(lang_means)
    np.savez_compressed(
        out_dir / "inference.npz",
        global_mean=global_mean.astype(np.float64),
        language_means=np.stack([lang_means[g] for g in lang_order]).astype(np.float64),
        pca_mean=pca.mean_.astype(np.float64),
        projection=W.astype(np.float64),  # (768, k): (x - pca_mean) @ projection = PCA scores

        pca_scale=np.array(pca_scale),
        sent_mean=sent_mean.astype(np.float64),
        sent_std=sent_std.astype(np.float64),
        sent_factor=np.array(sent_factor),
        centers=centers.astype(np.float64),
    )
    info = {
        "description": "Parameters to place a new comment in the final K-Means clusters. Numbers only.",
        "embedding_model": v["embedding_model"],
        "text_prefix": v.get("text_prefix", ""),
        "max_seq_length": int(v.get("max_seq_length", 128)),
        "languages": lang_order,
        "min_group_size": min_group,
        "min_tokens": int(cfg["analysis"].get("min_tokens", 1)),
        "resources_sha256": {
            name: hashlib.sha256((PROJECT_ROOT / "resources" / name).read_bytes()).hexdigest()
            for name in RESOURCE_FILES
        },
        "pca_components": k,
        "seed": seed,
        "sentiment_weight": weight,
        "sentiment_features": sent_feats,
        "n_features": int(feats.shape[1]),
        "n_training_comments": int(len(df)),
        "cluster_sentiment": cluster_sentiment,
        "verification": {
            "reproduces_features_npy": True,
            "atol": ATOL,
            "max_abs_difference": float(np.abs(full - feats).max()),
            "indicator_count_mismatches": count_mismatch,
            "pca_solver": str(pca._fit_svd_solver),
            "projection_note": "PCA scores are (x - pca_mean) @ projection, solved by least squares so that the "
                               "training rows give exactly the randomized-SVD scores the pipeline used. The "
                               "standard pca.transform differs by up to standard_transform_max_difference.",
            "standard_transform_max_difference": round(std_diff, 6),
            "standard_transform_changed_clusters": std_changed,
        },
        "consistency": {
            "method": "Training comments through the app path (language centring only, no video centring), "
                      "nearest saved K-Means centre, compared with their real K-Means cluster.",
            "n_comments": int(len(df)),
            "share_same_cluster": round(same, 4),
            "ari": round(ari, 4),
            "share_same_by_cluster": per_cluster,
            "share_same_by_language": lang_same,
            "share_same_in_video_groups": round(float((app_labels[in_video_group] == km[in_video_group]).mean()), 4),
            "share_same_outside_video_groups": round(float((app_labels[~in_video_group] == km[~in_video_group]).mean()), 4),
            "n_in_video_groups": int(in_video_group.sum()),
        },
    }
    (out_dir / "inference.json").write_text(json.dumps(info, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[7] saved {out_dir / 'inference.npz'} and {out_dir / 'inference.json'}.")
    return info


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "app" / "artifacts")
    args = parser.parse_args()
    try:
        main(args.out)
    except VerificationError as err:
        print(f"\nVERIFICATION FAILED: {err}\nNothing was saved.", file=sys.stderr)
        sys.exit(1)
