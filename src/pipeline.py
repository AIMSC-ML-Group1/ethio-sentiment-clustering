"""The pipeline: one function per stage. Each stage reads the files of the
stage before it, does its work, saves its results, and returns them.

Because every stage starts from saved files, you can re-run any single stage
(for example only the figures) without repeating the slow ones. The notebook
and ``run_pipeline.py`` both call these same functions.

Files written
    data/interim/    comments_clean.csv -> comments_lang.csv -> comments_preprocessed.csv,
                     comments_not_about_institute.csv (removed by rule 6)
    data/processed/  analysis_dataset.csv, embeddings.npy, embeddings_meta.json,
                     features.npy, cluster_labels.csv, linkage.npy,
                     kmeans_centers.npy, cluster_info.json, final_dataset.csv
    data/annotation/ annotation_sample.csv, relevance_check.csv
    reports/tables/  all result tables      reports/figures/  all figures
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from . import clean, cluster, evaluate, interpret, langid, preprocess, relevance, vectorize
from .stem import stemming_table
from .utils import get_logger, load_csv, save_csv, save_json, set_seed

logger = get_logger("pipeline")

TEXT_COLUMNS = ("text", "text_embed", "text_tokens", "text_stem", "text_tfidf")
STAGES = ["clean", "langid", "preprocess", "vectorize", "annotation", "cluster", "interpret", "evaluate", "visualize"]


def _p(cfg: dict[str, Any], key: str) -> Path:
    return Path(cfg["paths"][key])


def _k(cfg: dict[str, Any]) -> int:
    return int(cfg["clustering"].get("n_clusters", 3))


def _require(path: Path, stage: str) -> Path:
    if not path.exists():
        raise FileNotFoundError(f"Missing file {path}. Run the '{stage}' stage first.")
    return path


# --------------------------------------------------------------------------- #
def stage_collect(cfg: dict[str, Any]) -> pd.DataFrame:
    """Stage 1: download comments (needs the API key)."""
    from .collect import collect_comments

    return collect_comments(cfg)


def stage_clean(cfg: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stage 2: raw -> clean. Returns (clean table, cleaning report).

    Also saves the comments removed by rule 6 ("not about the institute") in
    ``data/interim/comments_not_about_institute.csv`` (for the recall check)
    and ``tables/relevance_summary.csv`` (kept / removed per source).
    """
    raw = load_csv(_require(_p(cfg, "raw_dir") / "comments_raw.csv", "collect"))
    cleaned, report, removed = clean.clean_comments(raw, cfg, return_removed=True)
    save_csv(cleaned, _p(cfg, "interim_dir") / "comments_clean.csv")
    save_csv(removed, _p(cfg, "interim_dir") / "comments_not_about_institute.csv")
    save_csv(report, _p(cfg, "tables_dir") / "cleaning_report.csv")
    if "about_match" in cleaned.columns:
        save_csv(relevance.relevance_summary(pd.concat([cleaned, removed], ignore_index=True)),
                 _p(cfg, "tables_dir") / "relevance_summary.csv")
    return cleaned, report


def stage_langid(cfg: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stage 3: add language columns. Returns (table, language distribution)."""
    df = load_csv(_require(_p(cfg, "interim_dir") / "comments_clean.csv", "clean"))
    df = langid.add_language_columns(df, cfg)
    table = langid.language_distribution(df)
    save_csv(df, _p(cfg, "interim_dir") / "comments_lang.csv")
    save_csv(table, _p(cfg, "tables_dir") / "language_distribution.csv")
    return df, table


def stage_preprocess(cfg: dict[str, Any]) -> pd.DataFrame:
    """Stage 4: add the text versions, the stems and the sentiment indicator columns.

    Also saves ``stemming_groups.csv``: which word forms were joined into one
    stem. Read it to check the stemmer (and to quote examples in the report).
    """
    df = load_csv(_require(_p(cfg, "interim_dir") / "comments_lang.csv", "langid"))
    df = preprocess.preprocess_comments(df, cfg)
    save_csv(df, _p(cfg, "interim_dir") / "comments_preprocessed.csv")
    save_csv(stemming_table(df), _p(cfg, "tables_dir") / "stemming_groups.csv")
    return df


def _text_as_str(df: pd.DataFrame) -> pd.DataFrame:
    for col in TEXT_COLUMNS:
        if col in df.columns:  # older files have no text_tokens / text_stem
            df[col] = df[col].fillna("").astype(str)
    return df


def _load_analysis(cfg: dict[str, Any]) -> pd.DataFrame:
    return _text_as_str(load_csv(_require(_p(cfg, "processed_dir") / "analysis_dataset.csv", "vectorize")))


def stage_vectorize(cfg: dict[str, Any], encoder: vectorize.Encoder | None = None) -> tuple[pd.DataFrame, np.ndarray]:
    """Stage 5: select the comments to analyse and build the feature matrix.

    Returns:
        (analysis table, feature matrix). Row i of the matrix belongs to row
        i of the table.
    """
    set_seed(int(cfg["project"]["seed"]))
    df = load_csv(_require(_p(cfg, "interim_dir") / "comments_preprocessed.csv", "preprocess"))
    a = cfg["analysis"]
    keep = df["language"].isin(list(a["languages"])) & (df["n_tokens"] >= int(a.get("min_tokens", 1)))
    analysis = df[keep].reset_index(drop=True)
    logger.info("Analysis set: %d of %d clean comments (languages %s).", len(analysis), len(df), list(a["languages"]))
    if len(analysis) < 5000:
        logger.warning("Fewer than 5,000 comments are analysed. Collect more to be safe.")
    analysis = _text_as_str(analysis)

    processed = _p(cfg, "processed_dir")
    save_csv(analysis, processed / "analysis_dataset.csv")
    variant = cfg["vectorize"]["main_variant"]
    embeddings = None
    if vectorize.needs_embeddings([variant]):
        embeddings = vectorize.load_or_compute_embeddings(analysis, cfg, processed, encoder)
    X = vectorize.build_features(analysis, cfg, variant, embeddings)
    np.save(processed / "features.npy", X)
    logger.info("Feature matrix '%s': %d comments x %d features.", variant, *X.shape)
    return analysis, X


def stage_annotation_sample(cfg: dict[str, Any], force: bool = False) -> pd.DataFrame:
    """Stage 6a: create the files you label by hand (never overwritten).

    1. ``annotation_sample.csv``: kept comments; you label the sentiment
       and whether each comment is about the institute (precision).
    2. ``relevance_check.csv``: a random sample of the comments REMOVED by
       rule 6 ("not about the institute"); you mark which ones were about
       the institute after all (recall). Skipped if nothing was removed.

    Returns the annotation sample.
    """
    analysis = _load_analysis(cfg)
    seed = int(cfg["project"]["seed"])
    sample = evaluate.create_annotation_file(
        analysis,
        _p(cfg, "annotation_dir") / "annotation_sample.csv",
        int(cfg["evaluation"].get("annotation_sample_size", 300)),
        seed,
        force=force,
    )
    check_path = _p(cfg, "annotation_dir") / "relevance_check.csv"
    removed_path = _p(cfg, "interim_dir") / "comments_not_about_institute.csv"
    if check_path.exists() and not force:
        logger.info("Relevance check file already exists and is kept: %s", check_path)
    elif not removed_path.exists():
        logger.info("No %s (run the 'clean' stage with rule 6): relevance check skipped.", removed_path.name)
    else:
        removed = load_csv(removed_path)
        if removed.empty:
            logger.info("Rule 6 removed no comments: relevance check skipped.")
        else:
            evaluate.create_relevance_check_file(
                removed, check_path, int(cfg["evaluation"].get("relevance_check_size", 100)), seed, force=force
            )
    return sample


def stage_cluster(cfg: dict[str, Any]) -> dict[str, cluster.ClusterResult]:
    """Stage 6: run the three algorithms on the same matrix and save the labels."""
    set_seed(int(cfg["project"]["seed"]))
    processed, tables = _p(cfg, "processed_dir"), _p(cfg, "tables_dir")
    analysis = _load_analysis(cfg)
    X = np.load(_require(processed / "features.npy", "vectorize"))
    results = cluster.run_all(X, cfg)

    labels = pd.DataFrame({"comment_id": analysis["comment_id"].astype(str)})
    for name, res in results.items():
        labels[name] = res.labels
    save_csv(labels, processed / "cluster_labels.csv")
    np.save(processed / "linkage.npy", results["agglomerative"].extra["linkage"])
    np.save(processed / "kmeans_centers.npy", results["kmeans"].extra["centers"])
    km = results["kmedoids"].extra
    save_json(
        {
            "kmedoids_medoid_rows": [int(i) for i in km["medoid_rows"]],
            "kmedoids_method": km["method"],
            "kmedoids_distance_seconds": km["distance_seconds"],
            "fitted_on": {n: int(r.extra.get("fitted_on", len(X))) for n, r in results.items()},
        },
        processed / "cluster_info.json",
    )
    save_csv(pd.DataFrame([{"algorithm": n, "seconds": round(r.seconds, 4)} for n, r in results.items()]), tables / "timing.csv")
    return results


def _load_labels(cfg: dict[str, Any]) -> dict[str, np.ndarray]:
    labels = load_csv(_require(_p(cfg, "processed_dir") / "cluster_labels.csv", "cluster"))
    return {name: labels[name].to_numpy(int) for name in cluster.ALGORITHMS}


def _mapping_for(cfg: dict[str, Any], profile: pd.DataFrame) -> tuple[dict[int, str], str, str]:
    """Return (mapping, method, note). A manual mapping in the config wins."""
    manual = cfg.get("interpret", {}).get("manual_mapping")
    if manual:
        return {int(c): str(s) for c, s in manual.items()}, "manual (config)", ""
    mapping, note = interpret.map_clusters_to_sentiment(profile)
    return mapping, "sentiment indicators", note


def stage_interpret(cfg: dict[str, Any]) -> dict[str, pd.DataFrame]:
    """Stage 7: cluster analysis and sentiment mapping. Returns a dict of tables.

    The columns ``source_type``, ``about_match`` and ``about_terms`` (from
    the cleaning stage) are carried into ``final_dataset.csv``; older files
    without them get empty columns.
    """
    processed, tables = _p(cfg, "processed_dir"), _p(cfg, "tables_dir")
    k, seed = _k(cfg), int(cfg["project"]["seed"])
    icfg = cfg["interpret"]
    analysis = interpret.ensure_institute_columns(_load_analysis(cfg))
    X = np.load(_require(processed / "features.npy", "vectorize"))
    labels = _load_labels(cfg)
    info = json.loads((processed / "cluster_info.json").read_text(encoding="utf-8"))
    main = str(icfg.get("main_algorithm", "kmeans"))
    out: dict[str, pd.DataFrame] = {}

    # Sizes, indicator profile and sentiment mapping for all three algorithms.
    sizes, profiles, mappings = [], [], {}
    for name, lab in labels.items():
        s = interpret.cluster_sizes(lab, k)
        s.insert(0, "algorithm", name)
        sizes.append(s)
        profile = interpret.indicator_profile(analysis, lab, k)
        mapping, method, note = _mapping_for(cfg, profile)
        mappings[name] = mapping
        profile.insert(0, "algorithm", name)
        profile["sentiment"] = profile["cluster"].map(mapping)
        profile["mapping_method"] = method
        profile["note"] = note
        profiles.append(profile)
        analysis[f"cluster_{name}"] = lab
        analysis[f"sentiment_{name}"] = pd.Series(lab).map(mapping).to_numpy()
    out["cluster_sizes"] = pd.concat(sizes, ignore_index=True)
    out["sentiment_mapping"] = pd.concat(profiles, ignore_index=True)

    # Detailed analysis of the main algorithm.
    lab = labels[main]
    medoids = np.array(info["kmedoids_medoid_rows"]) if main == "kmedoids" else None
    out["top_terms"] = interpret.top_terms(analysis, lab, k, int(icfg.get("top_terms", 15)))
    out["top_terms_amharic"] = interpret.top_terms(analysis, lab, k, int(icfg.get("top_terms", 15)), script="ethiopic")
    out["top_terms_english"] = interpret.top_terms(analysis, lab, k, int(icfg.get("top_terms", 15)), script="latin")
    out["representative_comments"] = interpret.representative_comments(
        analysis, X, lab, k, int(icfg.get("n_representative", 10)), medoids
    )
    for table in ("top_terms", "top_terms_amharic", "top_terms_english", "representative_comments"):
        out[table].insert(1, "sentiment", out[table]["cluster"].map(mappings[main]))
    out["centre_distances"], out["cluster_cohesion"] = interpret.separation_tables(X, lab, k, seed)

    # Which aspects of the institute each cluster's comments mention (comment text).
    out["aspects_by_cluster"] = interpret.aspect_table(analysis, cfg, f"cluster_{main}", mappings[main])

    # Sentiment by source, source type, topic, month and language (main algorithm).
    analysis["sentiment"] = analysis[f"sentiment_{main}"]
    analysis["topic"] = interpret.assign_topics(analysis, cfg)
    analysis["month"] = pd.to_datetime(analysis["published_at"], errors="coerce", utc=True).dt.strftime("%Y-%m").fillna("unknown")
    # Small sources (often found by search) are pooled into one group.
    min_source = int(icfg.get("min_comments_per_source", 100))
    out["sentiment_by_source"], pooled = interpret.sentiment_by_source(analysis, min_source)
    tests = [interpret.association_test(analysis.assign(source=pooled), "source")]
    # Older data has no source type: show it as "unknown" (the dataset keeps "").
    grouped = analysis.assign(source_type=analysis["source_type"].replace("", "unknown"))
    for by in ("source_type", "topic", "month", "language"):
        out[f"sentiment_by_{by}"] = interpret.sentiment_distribution(grouped, by)
        tests.append(interpret.association_test(grouped, by))
    out["association_tests"] = pd.DataFrame(tests)

    for name, table in out.items():
        save_csv(table.reset_index() if name == "centre_distances" else table, tables / f"{name}.csv")
    save_csv(analysis, processed / "final_dataset.csv")
    logger.info("Sentiment mapping (%s): %s", main, mappings[main])
    return out


def _read_mapping(cfg: dict[str, Any]) -> dict[str, dict[int, str]]:
    table = load_csv(_require(_p(cfg, "tables_dir") / "sentiment_mapping.csv", "interpret"))
    return {name: dict(zip(g["cluster"].astype(int), g["sentiment"])) for name, g in table.groupby("algorithm")}


def stage_evaluate(cfg: dict[str, Any], run_scalability: bool = True, run_ablation: bool = True) -> dict[str, pd.DataFrame]:
    """Stage 8: all metrics. Works without manual labels (then ARI/NMI are empty).

    Also saves ``relevance_check.csv`` (how good the "about the institute"
    filter is: precision, missed share, estimated recall) and adds
    ``ari_about`` / ``nmi_about`` to ``metrics.csv`` (ARI / NMI on the
    labelled comments marked as about the institute, if at least 10).
    """
    processed, tables = _p(cfg, "processed_dir"), _p(cfg, "tables_dir")
    k, seed = _k(cfg), int(cfg["project"]["seed"])
    analysis = _load_analysis(cfg)
    X = np.load(_require(processed / "features.npy", "vectorize"))
    labels = _load_labels(cfg)
    mappings = _read_mapping(cfg)
    timing = load_csv(tables / "timing.csv").set_index("algorithm")["seconds"].to_dict()
    out: dict[str, pd.DataFrame] = {}

    # Manual labels.
    ann = evaluate.load_annotations(_p(cfg, "annotation_dir") / "annotation_sample.csv")
    out["annotation_summary"] = evaluate.annotation_summary(ann)
    valid = ann[ann["label"].isin(evaluate.SENTIMENTS)] if len(ann) else ann
    row_of = {cid: i for i, cid in enumerate(analysis["comment_id"].astype(str))}
    valid = valid[valid["comment_id"].isin(row_of)] if len(valid) else valid
    rows_idx = np.array([row_of[c] for c in valid["comment_id"]], dtype=int) if len(valid) else np.array([], dtype=int)
    truth = valid["label"].to_numpy() if len(valid) else np.array([])
    has_truth = len(truth) >= 10
    if not has_truth:
        logger.warning("Fewer than 10 usable manual labels: ARI / NMI are not computed yet.")
    lid = evaluate.language_id_accuracy(ann) if len(ann) else {"checked": 0, "accuracy": None}
    out["language_id_accuracy"] = pd.DataFrame([lid])
    about = valid["about_institute"].to_numpy() if len(valid) else np.array([])

    # Hand check of the relevance filter (rule 6): precision and recall.
    # The kept / removed counts come from the cleaning report (row "6. not about ...");
    # if it has no such row, the lengths of the two interim files are used.
    n_kept = n_removed = None
    report_path = tables / "cleaning_report.csv"
    if report_path.exists():
        report = load_csv(report_path)
        rule6 = report[report["step"].astype(str).str.startswith("6. not about")]
        if len(rule6):
            n_kept, n_removed = int(rule6["remaining"].iloc[-1]), int(rule6["removed"].iloc[-1])
    if n_kept is None:
        clean_path = _p(cfg, "interim_dir") / "comments_clean.csv"
        removed_path = _p(cfg, "interim_dir") / "comments_not_about_institute.csv"
        if clean_path.exists() and removed_path.exists():
            n_kept, n_removed = len(load_csv(clean_path)), len(load_csv(removed_path))
    check = evaluate.load_relevance_check(_p(cfg, "annotation_dir") / "relevance_check.csv")
    out["relevance_check"] = evaluate.relevance_check(ann, check, n_kept, n_removed)

    # Metrics per algorithm. ARI / NMI on all labelled rows, and again on the
    # rows marked "about the institute" only (ari_about / nmi_about).
    metric_rows = []
    for name, lab in labels.items():
        row: dict[str, Any] = {"algorithm": name}
        row.update(evaluate.internal_metrics(X, lab, seed, int(cfg["evaluation"].get("silhouette_sample", 10000))))
        row["seconds"] = timing.get(name)
        if has_truth:
            row.update(evaluate.external_metrics(lab[rows_idx], truth, k, mappings.get(name)))
            row.update(evaluate.about_only_metrics(lab[rows_idx], truth, about))
            conf = evaluate.confusion_table(lab[rows_idx], truth, k)
            out[f"confusion_{name}"] = conf.reset_index()
        metric_rows.append(row)
    out["metrics"] = pd.DataFrame(metric_rows).round(4)
    out["algorithm_agreement"] = evaluate.algorithm_agreement(labels).reset_index().rename(columns={"index": "algorithm"})

    if run_scalability:
        out["scalability"] = evaluate.scalability_experiment(X, cfg)
    if run_ablation:
        variants = list(cfg["vectorize"].get("ablation_variants", []))
        emb_path = processed / "embeddings.npy"
        embeddings = np.load(emb_path) if (vectorize.needs_embeddings(variants) and emb_path.exists()) else None
        if embeddings is not None and len(embeddings) != len(analysis):
            logger.warning("Saved embeddings do not match the analysis set; embedding variants are skipped.")
            embeddings = None
        out["ablation"] = evaluate.compare_representations(analysis, cfg, embeddings, ann if len(ann) else None)

    for name, table in out.items():
        save_csv(table, tables / f"{name}.csv")
    return out


def stage_visualize(cfg: dict[str, Any]) -> list[Path]:
    """Stage 9: draw and save all figures. Returns the list of files."""
    from . import visualize as viz

    processed, tables, figs = _p(cfg, "processed_dir"), _p(cfg, "tables_dir"), _p(cfg, "figures_dir")
    k, seed = _k(cfg), int(cfg["project"]["seed"])
    vcfg = cfg.get("visualize", {})
    dpi = int(vcfg.get("dpi", 150))
    main = str(cfg["interpret"].get("main_algorithm", "kmeans"))
    X = np.load(_require(processed / "features.npy", "vectorize"))
    labels = _load_labels(cfg)
    final = load_csv(_require(processed / "final_dataset.csv", "interpret"))
    final["text_tfidf"] = final["text_tfidf"].fillna("").astype(str)
    mapping = _read_mapping(cfg).get(main)
    paths: list[Path] = []

    def table(name: str) -> pd.DataFrame | None:
        path = tables / f"{name}.csv"
        return load_csv(path) if path.exists() else None

    lang = table("language_distribution")
    if lang is not None:
        paths.append(viz.plot_language_distribution(lang, figs / "01_language_distribution.png", dpi))
    paths.append(viz.plot_cluster_sizes(labels, k, figs / "02_cluster_sizes.png", dpi))
    freqs = {(c, s): interpret.term_frequencies(final, labels[main], c, s) for c in range(k) for s in ("ethiopic", "latin")}
    paths.append(viz.plot_wordclouds(freqs, k, figs / "03_wordclouds.png", mapping, dpi))
    paths.append(viz.plot_pca(X, labels, k, figs / "04_pca.png", seed, dpi))
    paths.append(viz.plot_tsne(X, labels, k, figs / "05_tsne.png", seed, int(vcfg.get("tsne_sample", 4000)),
                               float(vcfg.get("tsne_perplexity", 30)), dpi))
    paths.append(viz.plot_dendrogram(np.load(processed / "linkage.npy"), k, figs / "06_dendrogram.png", dpi=dpi))

    metrics = table("metrics")
    if metrics is not None:
        paths.append(viz.plot_metrics(metrics, figs / "07_metrics.png", dpi))
    scal = table("scalability")
    if scal is not None:
        paths.append(viz.plot_scalability(scal, figs / "08_scalability.png", dpi))
    for i, by in enumerate(("source", "topic", "language"), start=9):
        t = table(f"sentiment_by_{by}")
        if t is not None and len(t):
            paths.append(viz.plot_sentiment_distribution(t, by, figs / f"{i:02d}_sentiment_by_{by}.png",
                                                         f"Sentiment by {by} ({main})", dpi))
    months = table("sentiment_by_month")
    if months is not None:
        months = months[(months["comments"] >= int(vcfg.get("min_comments_per_month", 30))) & (months["month"] != "unknown")]
        if len(months) >= 2:
            paths.append(viz.plot_sentiment_over_time(months.sort_values("month"), figs / "12_sentiment_by_month.png", dpi))
    for name in cluster.ALGORITHMS:
        conf = table(f"confusion_{name}")
        if conf is not None:
            paths.append(viz.plot_confusion(conf.set_index("cluster"), figs / f"13_confusion_{name}.png",
                                            f"Clusters vs manual labels ({name})", _read_mapping(cfg).get(name), dpi))
    # 14: official channels of the institute vs media vs other channels.
    by_type = table("sentiment_by_source_type")
    if by_type is not None and len(by_type):
        paths.append(viz.plot_sentiment_distribution(by_type, "source_type", figs / "14_sentiment_by_source_type.png",
                                                     f"Sentiment by source type ({main})", dpi))
    logger.info("Saved %d figures in %s", len(paths), figs)
    return paths


def run_stages(cfg: dict[str, Any], start: str = "clean", stop: str = "visualize",
               encoder: vectorize.Encoder | None = None) -> None:
    """Run several stages in order (used by ``run_pipeline.py``)."""
    if start not in STAGES or stop not in STAGES:
        raise ValueError(f"Stages are: {STAGES}")
    for stage in STAGES[STAGES.index(start): STAGES.index(stop) + 1]:
        logger.info("=" * 20 + f" stage: {stage} " + "=" * 20)
        if stage == "clean":
            stage_clean(cfg)
        elif stage == "langid":
            stage_langid(cfg)
        elif stage == "preprocess":
            stage_preprocess(cfg)
        elif stage == "vectorize":
            stage_vectorize(cfg, encoder)
        elif stage == "annotation":
            stage_annotation_sample(cfg)
        elif stage == "cluster":
            stage_cluster(cfg)
        elif stage == "interpret":
            stage_interpret(cfg)
        elif stage == "evaluate":
            stage_evaluate(cfg)
        elif stage == "visualize":
            stage_visualize(cfg)
