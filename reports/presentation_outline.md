# Presentation and Demonstration - Outline

About 10-12 minutes of slides plus a 3-5 minute live demo.

| # | Slide | Content | Visual |
|---|---|---|---|
| 1 | Title | Project title, your name, course | - |
| 2 | Problem | Find Positive / Negative / Neutral groups without labels. Why it is hard for Ethiopian comments | 3 example comments (one per sentiment) |
| 3 | Data | Sources, number of comments, period, API method, no personal data | Source table |
| 4 | Pipeline | The nine stages in one line each | Simple flow diagram |
| 5 | Cleaning and languages | What was removed, which languages were found | `cleaning_report` numbers, `01_language_distribution.png` |
| 6 | Representation | Embeddings, centering, sentiment features. The topic-versus-sentiment problem | `ablation.csv` as a small table |
| 7 | Three algorithms | One sentence each, same matrix, k = 3 | `02_cluster_sizes.png` |
| 8 | What the clusters contain | Dominant words and example comments | `03_wordclouds.png` |
| 9 | Cluster structure | Separation and hierarchy | `04_pca.png` or `05_tsne.png`, `06_dendrogram.png` |
| 10 | Evaluation | Internal metrics, ARI / NMI, time | `07_metrics.png`, `08_scalability.png` |
| 11 | Sentiment patterns | By media source, topic, month | `09_sentiment_by_source.png`, `12_sentiment_by_month.png` |
| 12 | Limitations | Sarcasm, mixed sentiment, code-mixing, context. One real example each | Example comments |
| 13 | Conclusion | Best algorithm for separation, best for meaning, what to improve | - |

## Live demo plan (safe version)

1. Open the notebook with all outputs already present (run it fully the day before).
2. Show `config.yaml`: one place for all parameters.
3. Re-run step 6 (clustering) live: it takes seconds because the embeddings are saved.
4. Re-run step 7 and read two representative comments per cluster aloud.
5. Show the metrics table and one figure.

Do not run the collection or the embedding step live: they depend on the
network. Keep a PDF export of the finished notebook as a backup.

## Questions you should be ready to answer

- Why is this unsupervised if you use a sentiment word list? (Indicators are
  features, not labels; no comment has a known sentiment during clustering.)
- Why did you subtract video averages? What do you lose?
- Why Ward linkage? Why Euclidean distance for all three?
- Why is the silhouette score low? Is that a failure?
- How did you make sure your manual labels were not influenced by the clusters?
- What is the difference between ARI and accuracy here?
