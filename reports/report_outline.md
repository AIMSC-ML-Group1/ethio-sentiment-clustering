# Technical Report - Outline

Target length: 12-18 pages. Every table and figure named below is created by
the notebook (`reports/tables/*.csv`, `reports/figures/*.png`).
Write in your own words. Explain WHY for every choice; README section 5
lists the reasons and the rejected alternatives.

## 1. Introduction (0.5 page)
- The task: group Ethiopian social media comments about ONE institute,
  Ethio Telecom, into Positive / Negative / Neutral without labelled
  training data.
- The one-institute rule (quote it): all comments must come from one
  institute and be about the institute itself, not about the content of
  the videos. Why Ethio Telecom: one national operator that almost every
  Ethiopian uses (network, prices, telebirr), many public comments in
  Amharic and English.
- Why it is hard: short noisy text, several languages, little Amharic tooling.
- One paragraph with the main result (fill in last).

## 2. Data collection (2 pages)
- Platform and method: YouTube Data API v3; why not Facebook / Telegram.
- The institute and the one-institute rule; the earlier news-channel data
  was dropped because its comments were about news stories.
- How videos were found (README section 5, decision 1): official channels
  (every upload with at least one comment), media channels (only titles that name the institute),
  YouTube search (list the queries; only titles that name the institute).
  Why people's names are not used to choose videos (the CEO's first name
  found singers and actresses).
- **Table:** sources grouped by source type (official / media / other) with
  comment and video counts (from `data_collection.md`).
- Collection period, number of raw comments, videos, sources, quota used.
- Ethics: public comments only, no author data, no private messages.
- Limitations: official-channel comments under promotions, search ranking,
  most-commented videos first → selection bias.

## 2b. Is the comment about the institute? (1.5 pages)
- The keyword rule (cleaning rule 6) in plain words: name terms, service
  terms (only valid because every video is about the institute), address
  terms (only on official channels). Give 2-3 examples of each kind and of
  removed comments.
- Why a keyword rule and not a model (transparent, checkable, no labels
  needed, so the project stays unsupervised).
- **Table:** `relevance_summary.csv` (kept by name / service / address
  terms and removed, per source).
- Manual check: precision from the `about_institute` column of the
  annotation sample, missed share from `relevance_check.csv` (100 removed
  comments), estimated recall. **Table:** `tables/relevance_check.csv`
  (give the sample sizes; 100 comments give a rough estimate only).
- Typical errors of the rule, with real examples from your notes.

## 3. Cleaning and language identification (1.5 pages)
- Cleaning rules in order: 1 empty text, 2 repeated comment ID, 3 no real
  content, 4 spam (links, phone numbers, transaction codes, promotion,
  flooding), 4b written by the channel owner, 5 duplicate text, 6 not about
  the institute (section 2b).
- Rule 4b in plain words: the column `by_channel_owner` says the author is
  the channel that posted the video. On the official channels this is Ethio
  Telecom's customer service; on other channels it is the video's maker.
  These are not public opinions. For rows collected before this column
  existed, only replies on the official channels are checked with a list of
  customer-service phrases (`cleaning.institute_reply_patterns`).
  **Table:** `cleaning_report.csv`.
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
- Manual annotation: rules (sentiment TOWARDS THE INSTITUTE, not towards
  other things in the video; `about_institute` = no when the comment is not
  about it), sample size, blind procedure.
  **Table:** `annotation_summary.csv`.

## 7. Cluster analysis (3 pages)
- Dominant words and phrases. **Tables:** `top_terms_amharic.csv`,
  `top_terms_english.csv`. **Figure:** `03_wordclouds.png`.
- Similarity and separation. **Tables:** `centre_distances.csv`,
  `cluster_cohesion.csv`. **Figures:** `04_pca.png`, `05_tsne.png`.
- Hierarchical structure. **Figure:** `06_dendrogram.png` (which two
  clusters merge first? what does that mean?).
- Which aspects of Ethio Telecom does each cluster talk about (network,
  prices and packages, telebirr, customer service ...)? **Table:**
  `aspects_by_cluster.csv` (keyword counts in the comment text; a rough
  description, not a classifier).
- Sentiment by source (small channels pooled into "Other channels") and by
  source type (official / media / other). **Figures:**
  `09_sentiment_by_source.png`, `14_sentiment_by_source_type.png`; test
  results from `association_tests.csv` (report Cramer's V). Is the
  institute's own channel more positive than media and other channels?
- Sentiment by topic (from the video title) and by month. **Figures:**
  `10_sentiment_by_topic.png`, `12_sentiment_by_month.png`.

## 8. Evaluation and comparison (2.5 pages)
- **Main table:** `metrics.csv` (silhouette, Davies-Bouldin,
  Calinski-Harabasz, ARI, NMI, accuracy, seconds; `ari_about` /
  `nmi_about` = the same on the labelled comments that are about the
  institute). **Figure:** `07_metrics.png`.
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

### Limitations of a single-institute dataset
- The relevance filter: a keyword rule misses comments that talk about the
  institute without naming it or a service, and keeps some that only
  mention a word. Use the measured precision and recall.
- Comments on the institute's own channels (promotions, prize draws) may be
  more positive or off-topic; the official channel may dominate the data
  (give the share per source type).
- Search ranking and "most commented first" decide which videos are seen.
- One institute: the results say nothing about other companies, and the
  comments are not a random sample of Ethio Telecom's customers.
- The sentiment word list was first built on news comments; telecom
  complaints use other words.

## 10. Conclusion (0.5 page)
- What worked, what did not, what you would do with more time (larger word
  list, morphological analysis, a few labelled examples for semi-supervised
  learning).

## Appendices
- A. Full sentiment word list and emoji list.
- B. `config.yaml` (including the institute keyword patterns and the search queries).
- C. Data collection documentation (`data_collection.md`).
- D. How to run the code (from the README).
