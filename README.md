# Unsupervised Sentiment Analysis of Ethiopian Social Media Comments

K-Means, K-Medoids and Agglomerative Hierarchical Clustering on YouTube
comments from Ethiopian media channels (Machine Learning Assignment 2).

The system collects public comments with the official YouTube API, cleans
them, detects their language, turns them into numbers, groups them into
three clusters with three algorithms, names the clusters Positive / Negative
/ Neutral, and evaluates everything against a manually labelled sample.

## Team (AIMSC ML Group 1)

| Name | ID | Main contribution |
|---|---|---|
| _fill in_ | | |
| _fill in_ | | |
| _fill in_ | | |

## Deliverables

| # | Assignment deliverable | Where it comes from |
|---|---|---|
| 1 | Dataset (CSV with source information) | `submission/dataset/comments_dataset.csv` (+ `comments_raw.csv`, `annotation_sample.csv`) |
| 2 | Data collection documentation | `reports/data_collection.md`, written by notebook step 10 |
| 3 | Source code | this repository (`src/`, `notebooks/main_pipeline.ipynb`, `run_pipeline.py`) |
| 4 | Analysis report | `reports/report_outline.md` → save the final report in `reports/` |
| 5 | Presentation and demo | `reports/presentation_outline.md` → save the slides in `reports/`; demo = the notebook |

The last notebook cell (or `python run_pipeline.py --export-only`) collects
all of this into `submission.zip` and writes `submission/READINESS.md`, a
checklist of the assignment's requirements marked OK or TODO. The
collected data is **not** in this repository (see section 6).

---

## 1. Quick start (Google Colab)

1. Unzip this folder into your Google Drive: `MyDrive/ethio-sentiment-clustering`.
2. Create a YouTube API key (Google Cloud Console → new project → enable
   "YouTube Data API v3" → Credentials → API key). In Colab, open **Secrets**
   (key icon), add `YOUTUBE_API_KEY`, and turn on "Notebook access".
3. `config.yaml` already lists six verified channels (EBC, EBS TV, Fana,
   Addis Media Network, Ethio Forum, Abbay News). Change them only if you want to.
4. Open `notebooks/main_pipeline.ipynb` in Colab. Choose **Runtime → Change
   runtime type → T4 GPU** (makes the embedding step fast).
5. Set `RUN_COLLECTION = True` in step 1 and run the cells from top to bottom.
6. At step 6a, label the annotation sample (set `START_LABELLING = True`).
7. Re-run steps 7 to 10 after labelling.
8. Save the report and slides in `reports/` (PDF, DOCX or PPTX) and run the
   last notebook cell. It builds `submission/` and `submission.zip`, and
   `submission/READINESS.md` lists any requirement that is still TODO.

On a laptop: `pip install -r requirements.txt`, copy `.env.example` to `.env`
and put the key there, then use the notebook or `python run_pipeline.py --collect`
(`--export` builds the submission package at the end; `--export-only` does only that).

### Check the code without a key or internet

```
python tests/test_collect_offline.py     # collection logic with a fake API
python tests/test_pipeline_offline.py    # the whole pipeline with invented comments
python tests/test_stem.py                # stemming rules on hand-made examples
python tests/test_lexicon.py             # sentiment word matching (false hits found in real data)
```

Both must print `... TESTS PASSED`. The invented comments exist only inside a
temporary folder that is deleted afterwards. **Never submit them as data.**

---

## 2. What YOU must still do (the code cannot do this for you)

| Task | Where | Time |
|---|---|---|
| Check the six channels still fit your topic (optional) | `config.yaml` → `collection.channels` | 5 min |
| Review the stop words | `resources/stopwords_am.txt`, `stopwords_en.txt` | 15 min |
| Check the joined word forms; add wrong ones to the never-stem list | `reports/tables/stemming_groups.csv` → `resources/stem_exceptions.txt` | 15 min |
| Review and extend the sentiment word list | `resources/sentiment_lexicon.csv` | 30 min |
| Label 300 comments (minimum 200) | notebook step 6a | 2.5 h |
| Read the representative comments and confirm the cluster → sentiment mapping | notebook step 7 | 30 min |
| Adjust topic keywords to your videos | `config.yaml` → `interpret.topics` | 15 min |
| Write the report and slides | `reports/report_outline.md`, `reports/presentation_outline.md` | 1 day |

The word lists were drafted for you as a starting point. You read Amharic;
check every word, because you must be able to defend the list.

How Amharic words match: an entry also matches inside longer words, and
for entries of 3+ letters the last letter may take any vowel, so ውሸት also
finds የውሸት and ውሸታም. When that creates false hits, put `exact` in the
`match` column, as was done for ባንዳ "traitor" (it matched ባንዲራ "flag"),
መጥፎ "bad" (it matched መጥፋት "to disappear") and ከንቱ "vain" (it would
match ከንቲባ "mayor"). Words that were tested and left out because they
cause false hits: ጥፋት (matches ማጥፋት "to eliminate"), ወይኔ (matches
ወይንም "or"), ፈሪ (matches ፈሪሀ "fear of God"), ድል (matches እድል
"chance"), ብርቱ (matches ክብርት), ደግ (matches ደግሞ "also"), ውድ (matches
ውድነት "high cost"), ብርሀን (mostly the name Birhanu), and English "kind",
"better", "true" (mostly "kind of", "should be better", "is it true?").
Left out as topic words rather than sentiment: ሰላም, ልማት, እድገት, አሜን.
The words added after the first real run (negative and positive) were
taken from frequent words in comments that no entry matched, and each was
checked against the real comments.
`tests/test_lexicon.py` checks these cases.

---

## 3. Folder layout

```
ethio-sentiment-clustering/
├── README.md                 this file
├── requirements.txt          packages to install
├── config.yaml               every parameter of the project
├── .env.example              template for the API key (laptop use)
├── run_pipeline.py           run the stages from the command line
├── notebooks/
│   └── main_pipeline.ipynb   the full workflow with tables and figures
├── src/
│   ├── config.py             loads config.yaml and the API key
│   ├── utils.py              logging, seeds, CSV / JSON helpers
│   ├── textutils.py          shared patterns: links, emojis, scripts
│   ├── collect.py            stage 1  YouTube Data API collection
│   ├── clean.py              stage 2  empty rows, spam, duplicates
│   ├── langid.py             stage 3  script and language detection
│   ├── preprocess.py         stage 4  normalization, tokens, stop words, indicators
│   ├── stem.py               stage 4  light Amharic / English stemming (corpus-checked)
│   ├── vectorize.py          stage 5  embeddings, centering, PCA, TF-IDF
│   ├── cluster.py            stage 6  the three clustering algorithms
│   ├── interpret.py          stage 7  cluster analysis and sentiment mapping
│   ├── evaluate.py           stage 8  annotation sample, metrics, timing, ablation
│   ├── visualize.py          stage 9  all figures
│   ├── annotate.py           labelling buttons for the notebook
│   ├── document.py           writes reports/data_collection.md
│   ├── pipeline.py           connects the stages through saved files
│   └── export.py             builds the submission package and readiness checks
├── resources/
│   ├── stopwords_am.txt, stopwords_en.txt, stopwords_om.txt, stem_exceptions.txt
│   ├── sentiment_lexicon.csv, emoji_polarity.csv
│   └── fonts/                Ethiopic font for figures (open licence)
├── tests/                    offline tests (fake API, invented comments)
├── reports/
│   ├── report_outline.md, presentation_outline.md
│   ├── data_collection.md    created by the notebook (deliverable 2)
│   ├── figures/              created: PNG figures
│   └── tables/               created: CSV result tables
├── data/                     created when you run the project
│   ├── raw/                  comments_raw.csv (never edited), collection_log.json
│   ├── interim/              comments_clean.csv, comments_lang.csv, comments_preprocessed.csv
│   ├── processed/            analysis_dataset.csv, embeddings.npy, features.npy,
│   │                         cluster_labels.csv, linkage.npy, final_dataset.csv
│   └── annotation/           annotation_sample.csv (your manual labels)
└── logs/pipeline.log         created: record of every run
```

## 4. Data flow

| Stage | Reads | Writes |
|---|---|---|
| collect | config, API key | `raw/comments_raw.csv`, `raw/collection_log.json` |
| clean | raw CSV | `interim/comments_clean.csv`, `tables/cleaning_report.csv` |
| langid | clean CSV | `interim/comments_lang.csv`, `tables/language_distribution.csv` |
| preprocess | lang CSV, resources | `interim/comments_preprocessed.csv` |
| vectorize | preprocessed CSV | `processed/analysis_dataset.csv`, `embeddings.npy`, `features.npy` |
| annotation | analysis dataset | `annotation/annotation_sample.csv` (never overwritten) |
| cluster | features | `processed/cluster_labels.csv`, `linkage.npy`, `tables/timing.csv` |
| interpret | features, labels | cluster tables, `tables/sentiment_mapping.csv`, `processed/final_dataset.csv` |
| evaluate | features, labels, your labels | `tables/metrics.csv`, `scalability.csv`, `ablation.csv`, confusion tables |
| visualize | all of the above | `reports/figures/*.png` |

Every stage starts from saved files, so any stage can be re-run alone.

---

## 5. Main design decisions (and what was rejected)

1. **YouTube only, several channels.** Facebook needs business verification
   and app review to read public Page comments. Telegram's terms forbid
   harvesting platform data to build machine-learning models. The assignment
   allows "three different sources or channels".
2. **No author data.** Not needed for clustering, and YouTube's developer
   policies forbid storing data that identifies users without consent.
3. **Only Amharic and English are clustered** (`analysis.languages`). You
   must be able to read a language to interpret and validate its clusters.
   Other languages stay in the dataset with their label.
4. **Emojis are kept as sentiment indicators**, not deleted as noise. The
   assignment asks to remove *irrelevant* symbols; ❤️ and 😡 are relevant.
5. **Multilingual sentence embeddings** (`intfloat/multilingual-e5-base`)
   instead of TF-IDF alone. Rejected: AfroXLMR / AfriBERTa / AmRoBERTa, which
   are language models that need supervised fine-tuning to give good sentence
   vectors, and that would break the unsupervised rule. TF-IDF is kept as a
   baseline in the ablation table.
6. **Centering by language and by video.** Raw embeddings cluster by language
   and topic. Subtracting the group averages removes these. Cost: sentiment
   differences *between* videos are reduced in the embedding part; the
   sentiment features keep them. The ablation table shows the effect
   (`nmi_with_language`, `nmi_with_video`).
7. **Sentiment indicator features** (positive and negative word + emoji
   counts). These are indicators, not labels, so the method stays unsupervised.
   Their weight (`sentiment_weight: 0.5`) was fixed in advance. If you change
   it after seeing ARI, say so in the report. A question flag was also used
   at first, but on the real data it made every algorithm split off "comments
   with a question mark" as one cluster; it was removed before any labels
   existed (evidence in `config.yaml`, `sentiment_features`) and is now used
   only to describe clusters. **Report this change and the evidence.**
   Note also that the embeddings alone do not separate sentiment (the
   `emb_centered` row of the ablation table): the indicators drive the
   sentiment structure, which is a finding to discuss.
8. **Light, corpus-checked stemming** (`src/stem.py`) for TF-IDF, top terms
   and word clouds. Amharic prefixes (የ, ለ, በ, ከ, ስለ, እንደ …) and suffixes
   (-ን, -ው, -ዎች, -ችን …) are removed only if the remaining stem is itself a
   word in the collected comments, so root words like ሰላም and ከተማ are not
   cut. English gets plural / -ed / -ing handling the same way. The embedding
   model gets full words (it splits them into sub-word pieces itself). The
   ablation compares `tfidf` with `tfidf_nostem`. Rejected: HornMorpho (heavy
   to install, slow) and fixed-rule light stemmers without a corpus check.
9. **Same matrix, same distance, k = 3 for all algorithms.** Ward linkage for
   hierarchical clustering because it minimizes the same kind of objective as
   K-Means. Rejected: average / complete linkage (one giant cluster on text).
10. **Blind annotation.** The sample is drawn before clustering and shows no
    cluster numbers. ARI and NMI need no cluster → sentiment mapping.
11. **Duplicates are removed across the whole dataset** (`duplicate_scope:
    global`). This also removes repeated short praise like "ጎበዝ", which makes
    the positive share a little smaller. Set `video` to keep them.

## 6. Things to be honest about in the report

- **Expected quality is modest.** Low silhouette values and low ARI are
  normal for this task. The grade depends on the analysis.
- **Selection bias.** The most-commented videos are often the most
  controversial ones.
- **If you compare variants, report all of them** (the ablation table does).
- **YouTube's 30-day rule.** YouTube's policy says stored API data such as
  comment text must be refreshed or deleted after 30 days. Collect close to
  the deadline, state the collection date, do not publish the dataset
  publicly, and ask your instructor how the submitted CSV should be handled.

## 7. What was tested, and what was not

Tested offline: collection logic (paging, retries, disabled comments, quota
stop, resume) with a fake API; every stage from cleaning to figures with
invented comments; the notebook from top to bottom with the TF-IDF variant;
running time and memory with 9,000 rows.

**Tested live on 2026-11-29:**
- **YouTube Data API:** all six channels resolved, videos listed, comments
  downloaded with every column filled (trial: 1 video per channel, 50
  comments, 20 quota units). The real Amharic comments were also used to
  check the stemmer; two wrong merges found there were fixed.
- **Comment counts:** a survey of 500 recent uploads per channel showed the
  first settings would give only ~3,600 comments. `config.yaml` was changed
  (see the comment there); the new estimate is ~10,100 raw comments.
- **Embedding model:** `intfloat/multilingual-e5-base` downloaded (~1.1 GB)
  and ran on CPU, then the whole pipeline ran to the figures. The scores in
  that run are meaningless: it used invented, template-based comments.
  Expect the encoding step to take several minutes on a CPU; use a T4 GPU
  in Colab.

**Not tested:** the optional GlotLID language model, and a full-size
collection. If you run a trial, set `max_comments_per_video` to its real
value: finished videos are never downloaded again, so a trial with a lower
limit would leave those videos short in the real run. Deleting
`data/raw/by_video/` starts the collection from scratch.
