# Presentation and Demonstration - Outline

About 10-12 minutes of slides plus a 3-5 minute live demo.

| # | Slide | Content | Visual |
|---|---|---|---|
| 1 | Title | Project title, your name, course | - |
| 2 | Problem | Find Positive / Negative / Neutral groups in comments about Ethio Telecom without labels. The one-institute rule: one institute, comments about the institute itself. Why it is hard | 3 example comments (one per sentiment) |
| 3 | Data | Why Ethio Telecom. Official channels (every upload with at least one comment) + media channels and YouTube search (only titles that name the institute). Number of comments, period, API method, no personal data | Source table grouped by source type (official / media / other) |
| 4 | About the institute? | Keyword rule (name / service / address terms), why not a model, hand check: precision, missed share, estimated recall | `relevance_summary.csv`, `relevance_check.csv` |
| 5 | Pipeline | The nine stages in one line each | Simple flow diagram |
| 6 | Cleaning and languages | What was removed (incl. rule 6), which languages were found | `cleaning_report` numbers, `01_language_distribution.png` |
| 7 | Representation | Embeddings, centering, sentiment features. The topic-versus-sentiment problem | `ablation.csv` as a small table |
| 8 | Three algorithms | One sentence each, same matrix, k = 3 | `02_cluster_sizes.png` |
| 9 | What the clusters contain | Dominant words, example comments, which aspects of Ethio Telecom each cluster mentions | `03_wordclouds.png`, `aspects_by_cluster.csv` |
| 10 | Cluster structure | Separation and hierarchy | `04_pca.png` or `05_tsne.png`, `06_dendrogram.png` |
| 11 | Evaluation | Internal metrics, ARI / NMI, time | `07_metrics.png`, `08_scalability.png` |
| 12 | Sentiment patterns | By source type (official vs media vs other), source, topic, month | `14_sentiment_by_source_type.png`, `09_sentiment_by_source.png`, `12_sentiment_by_month.png` |
| 13 | Limitations | Sarcasm, mixed sentiment, code-mixing, context. One real example each. Single institute: filter errors, official channel bias, search ranking | Example comments, relevance check numbers |
| 14 | Conclusion | Best algorithm for separation, best for meaning, what to improve | - |

## Live demo plan (safe version)

1. Before the presentation, run the notebook from top to bottom, so all outputs
   are present (the saved notebook has no outputs). Or show it from Colab after
   a full run.
2. Show `config.yaml`: one place for all parameters (the `institute`
   keyword patterns, channels and search queries).
3. Re-run step 6 (clustering) live: it takes seconds because the embeddings are saved.
4. Re-run step 7 and read two representative comments per cluster aloud.
5. Show the metrics table and one figure.

Do not run the collection or the embedding step live: they depend on the
network. Keep a PDF export of the finished notebook as a backup.

## Questions you should be ready to answer

- How do you know the comments are about Ethio Telecom and not about the
  video? (Keyword rule, checked by hand: precision and estimated recall.)
- Why not use a model to decide relevance? Why are service words like
  "network" enough? (Every collected video is about the institute.)
- Is the official channel not biased towards positive comments? (Compare
  by source type; figure 14.)
- Why is this unsupervised if you use a sentiment word list? (Indicators are
  features, not labels; no comment has a known sentiment during clustering.)
- Why did you subtract video averages? What do you lose?
- Why Ward linkage? Why Euclidean distance for all three?
- Why is the silhouette score low? Is that a failure?
- How did you make sure your manual labels were not influenced by the clusters?
- What is the difference between ARI and accuracy here?
