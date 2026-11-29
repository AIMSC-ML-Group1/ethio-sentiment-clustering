# Technical Report - Outline

Target length: 12-18 pages. Every table and figure named below is created by
the notebook (`reports/tables/*.csv`, `reports/figures/*.png`).
Write in your own words. Explain WHY for every choice; README section 5
lists the reasons and the rejected alternatives.

## 1. Introduction (0.5 page)
- The task: group Ethiopian social media comments into Positive / Negative /
  Neutral without labelled training data.
- Why it is hard: short noisy text, several languages, little Amharic tooling.
- One paragraph with the main result (fill in last).

## 2. Data collection (1.5 pages)
- Platform and method: YouTube Data API v3; why not Facebook / Telegram.
- Sources and selection rule. **Table:** sources (from `data_collection.md` §3).
- Collection period, number of raw comments, videos, sources.
- Ethics: public comments only, no author data, no private messages.
- Limitation: most-commented videos → selection bias.

## 3. Cleaning and language identification (1.5 pages)
- Cleaning rules in order. **Table:** `cleaning_report.csv`.
- Language identification: script rule + function-word rule (+ accuracy on
  your sample: `language_id_accuracy.csv`).
- **Table / Figure:** `language_distribution.csv`, `01_language_distribution.png`.
- Why only Amharic and English are clustered.

## 4. Preprocessing and text representation (2 pages)
- Amharic normalization of same-sound letters (give 2-3 examples).
- Tokenization, stop words (negations kept).
- Stemming: corpus-checked affix removal and why the corpus check is needed.
  **Table:** 5-10 rows of `stemming_groups.csv`; compare `tfidf` with
  `tfidf_nostem` in `ablation.csv`.
- Two text versions and why.
- Sentiment indicators: your word list and the emoji list (put the full
  lists in an appendix).
- Representation: multilingual sentence embeddings → centering by language
  and video → PCA → sentiment features. Explain each step in one paragraph.
- The topic-versus-sentiment problem. **Table:** `ablation.csv`
  (columns `nmi_with_language`, `nmi_with_video`, `ari_manual`).

## 5. Clustering algorithms (1.5 pages)
- K-Means, K-Medoids (FasterPAM), Agglomerative (Ward): one paragraph each,
  how it works and its objective.
- Fair comparison: same matrix, Euclidean distance, k = 3, fixed seed.
- **Table / Figure:** `cluster_sizes.csv`, `02_cluster_sizes.png`.
- **Table:** `algorithm_agreement.csv` (do the algorithms find the same groups?).

## 6. Sentiment identification (1.5 pages)
- How clusters are mapped to sentiments. **Table:** `sentiment_mapping.csv`.
- Your own reading of the representative comments: do you agree with the
  automatic mapping? **Table:** 3-5 comments per cluster from
  `representative_comments.csv` (with English translation).
- Manual annotation: rules, sample size, blind procedure.
  **Table:** `annotation_summary.csv`.

## 7. Cluster analysis (3 pages)
- Dominant words and phrases. **Tables:** `top_terms_amharic.csv`,
  `top_terms_english.csv`. **Figure:** `03_wordclouds.png`.
- Similarity and separation. **Tables:** `centre_distances.csv`,
  `cluster_cohesion.csv`. **Figures:** `04_pca.png`, `05_tsne.png`.
- Hierarchical structure. **Figure:** `06_dendrogram.png` (which two
  clusters merge first? what does that mean?).
- Sentiment by media source. **Figure:** `09_sentiment_by_source.png`,
  test result from `association_tests.csv` (report Cramer's V).
- Sentiment by topic and by month. **Figures:** `10_sentiment_by_topic.png`,
  `12_sentiment_by_month.png`.

## 8. Evaluation and comparison (2.5 pages)
- **Main table:** `metrics.csv` (silhouette, Davies-Bouldin,
  Calinski-Harabasz, ARI, NMI, accuracy, seconds). **Figure:** `07_metrics.png`.
- External validation. **Figures:** `13_confusion_*.png`. Compare accuracy
  with the majority baseline.
- Time and scalability. **Figure:** `08_scalability.png`. Theory: K-Means
  grows linearly with n; K-Medoids and hierarchical need all n × n distances
  (memory and time grow with n squared or more).
- Which algorithm gives better-separated clusters (internal metrics)? Which
  gives more meaningful clusters (ARI / NMI, your reading)? These can be
  different algorithms; say so if they are.
- **Table:** strengths, weaknesses and limitations of each algorithm:

| | K-Means | K-Medoids | Agglomerative (Ward) |
|---|---|---|---|
| Strengths | fast, scales to large data | centre is a real comment (easy to interpret), less sensitive to outliers | shows the hierarchy (dendrogram), no random start |
| Weaknesses | depends on the random start, assumes round clusters | needs all pairwise distances, slower | needs all pairwise distances, early merges cannot be undone |
| In this project | (fill in with your numbers) | (fill in) | (fill in) |

## 9. Limitations of unsupervised sentiment analysis (1.5 pages)
Use real examples from your annotation notes for each point.
- Sarcasm and irony.
- Mixed sentiment in one comment.
- Multilingual and code-mixed comments; Amharic written in Latin letters.
- Context-dependent expressions (meaning depends on the video or the reply).
- Clusters follow the largest differences in the data, which are not always
  sentiment.
- Short word list, weak negation handling, selection bias, duplicates removed.

## 10. Conclusion (0.5 page)
- What worked, what did not, what you would do with more time (larger word
  list, morphological analysis, a few labelled examples for semi-supervised
  learning).

## Appendices
- A. Full sentiment word list and emoji list.
- B. `config.yaml`.
- C. Data collection documentation (`data_collection.md`).
- D. How to run the code (from the README).
