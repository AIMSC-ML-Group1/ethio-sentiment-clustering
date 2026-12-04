# Unsupervised Sentiment Analysis of Comments about Ethio Telecom

We collected public YouTube comments about one Ethiopian institute,
**Ethio Telecom** (the national telecom operator and provider of the
telebirr mobile money service), and grouped them into positive, negative and
neutral clusters **without labelled training data**. We compared three
clustering algorithms, K-Means, K-Medoids and Agglomerative (Ward), on the
same feature matrix, and checked the clusters against 300 comments that we
labelled by hand. The comments are mostly in Amharic and English. This
repository holds the full, reproducible pipeline, the notebooks and a small
presentation app.

## Key results

| | Value |
|---|---|
| Raw comments collected (YouTube Data API v3, 2026-12-02) | 33,085 from 1,585 videos on 339 channels |
| Clean comments about Ethio Telecom | **5,136** from 180 channels and 912 videos |
| ... by source type | official 2,733 / media 239 / other 2,164 |
| Comments clustered (Amharic + English) | 4,290 |
| K-Means silhouette | 0.186 (weakly separated clusters) |
| ARI / NMI with our 292 usable hand labels (K-Means) | 0.070 / 0.094 |
| Accuracy vs. majority baseline | 51.7 % vs. 47.6 % |
| Agreement between the algorithms (ARI) | 0.92 to 0.99 |
| Relevance filter: precision / estimated recall | 87.3 % / 38.6 % |
| Presentation app vs. pipeline (same cluster) | 99.98 % of 4,290 comments, ARI 0.9996 |

In one sentence: **the three algorithms find almost the same three groups,
but those groups agree only weakly with human sentiment labels**, mainly
because telecom complaints often use words our sentiment word list does not
contain.

## Team and course

**AIMSC ML Group 1** - Machine Learning, Assignment 2, Addis Ababa
University, College of Technology and Built Environment.

| Name | ID |
|---|---|
| Abel Marie | GSR/1670/19 |
| Ahmed Hibet | GSR/2227/19 |
| Amanuel Fentahun | GSR/6337/19 |

---

## 1. The problem and scope

The assignment asks for unsupervised sentiment analysis of social-media
comments with three clustering algorithms (k = 3). The dataset rules are:

- all comments come from **one institute** and are **about the institute
  itself**, not about the content shown in the videos;
- at least **5,000 comments** from at least **3 sources**.

We chose **Ethio Telecom**: it is discussed a lot, in Amharic and English,
and people have clear opinions about its network, prices, telebirr and
customer service. Our questions were:

1. Which algorithm gives the best-separated clusters?
2. Which algorithm gives clusters that agree best with human sentiment labels?
3. What does each cluster actually talk about?

## 2. Data

### 2.1 Collection

We used only the official **YouTube Data API v3**. All comments were
collected on **2026-12-02** (they were posted between 2017-09-23 and
2026-12-02). Videos came from three kinds of source:

| Source type | How videos were chosen | Clean comments |
|---|---|---|
| **official** | every upload with a comment on the institute's own channels (Ethio telecom, telebirr) | 2,733 |
| **media** | four Ethiopian media channels (EBC, EBS TV, Fana Television, Ethio Forum); only videos whose **title names** Ethio Telecom | 239 |
| **other** | 44 YouTube search queries in Amharic and English (e.g. "ኢትዮ ቴሌኮም ኔትወርክ", "ethio telecom package price"); only videos whose title names the institute | 2,164 |

A video found twice is downloaded once. Replies are included, because under
complaint videos they also discuss the institute. Per channel (except the
official ones) we took at most 400 videos and about 3,000 comments, and at
most 2,000 comments per video. All limits are in `config.yaml`.

We used YouTube only: Facebook needs business verification and app review to
read public Page comments, and Telegram's terms forbid harvesting its data
for machine-learning models.

### 2.2 Cleaning

Seven rules (1-6 and 4b), applied in this order (`reports/tables/cleaning_report.csv`):

| Rule | Removed | Remaining |
|---|---:|---:|
| Raw dataset | - | 33,085 |
| 1. Empty text | 8 | 33,077 |
| 2. Repeated comment ID | 0 | 33,077 |
| 3. No real content (only digits / punctuation) | 334 | 32,743 |
| 4. Spam: links, phone numbers, prize-draw codes, promotion, flooding | 3,153 | 29,590 |
| 4b. Written by the channel owner (e.g. the institute's customer service replying) | 2,052 | 27,538 |
| 5. Duplicate text (whole dataset) | 4,576 | 22,962 |
| 6. Not about Ethio Telecom | 17,826 | **5,136** |

Most comments were removed on purpose: prize-draw entries (people post a
telebirr transaction code to take part), the institute's own replies, copies
of the same text, and comments about something else (greetings, prayers, the
singer in an advert).

### 2.3 Relevance filter ("about the institute")

Rule 6 is a transparent keyword rule (`config.yaml` → `institute`,
`src/relevance.py`). A comment is kept if it contains:

- a **name term** - the institute or its own products (ኢትዮ ቴሌኮም, ቴሌ,
  ቴሌብር, telebirr, Zemen Gebeya ...); or
- a **service term** - something the institute sells (ኔትወርክ "network",
  internet, package, SIM card, data, Wi-Fi, ደንበኛ "customer" ...). This is
  safe only because every collected video is itself about the institute; or
- words that **speak to the institute** ("your staff", Amharic -ችሁ), but
  only on its official channels, where "you" can only mean the institute.

Every kept comment records the matched words (`about_terms`), so anyone can
check why it was kept. We measured the filter by hand:

| Measure | Checked | Result |
|---|---:|---:|
| Precision (kept comments really about Ethio Telecom) | 300 | **87.3 %** |
| Missed share (removed comments that were about it after all) | 100 | 40 % |
| Estimated recall | - | **38.6 %** |

The filter is precise but strict: it misses short comments that talk about
the institute without naming it or a service.

### 2.4 Languages

| Language | Comments | % | Code-mixed |
|---|---:|---:|---:|
| Amharic | 2,904 | 56.5 | 438 |
| English | 1,393 | 27.1 | 43 |
| Unidentified | 471 | 9.2 | 65 |
| Amharic in Latin letters | 286 | 5.6 | 4 |
| Afaan Oromoo | 82 | 1.6 | 2 |

The language detector was correct on 93.3 % of 300 checked comments. We
cluster only **Amharic and English** (4,290 comments), because we must be
able to read a language to interpret and check its clusters. The other
comments stay in the dataset with their language label.

## 3. Method

```
YouTube API ──> collect ──> clean (rules 1-6) ──> language ID ──> preprocess
                                                                    │
     report <── visualize <── evaluate <── interpret <── cluster <── vectorize
```

Each stage reads and writes saved files, so any stage can be re-run alone.

### 3.1 Preprocessing

- Ethiopic normalisation (ሐ/ኀ → ሀ, ሠ → ሰ, ዐ → አ, ፀ → ጸ), lower-casing, tokens.
- Stop words for Amharic and English (`resources/`).
- **Emojis are kept** as sentiment signals (❤️ and 😡 are relevant, not noise).
- Light, corpus-checked stemming for TF-IDF, top words and word clouds: a
  prefix or suffix is cut only if the rest is itself a word in our comments,
  so roots like ሰላም are not damaged.
- **Sentiment indicators**: counts of positive and negative words (a list of
  360 Amharic and English entries) and 70 emojis.

### 3.2 Representation (52 features)

1. **Sentence embeddings** from `intfloat/multilingual-e5-base` (works for
   Amharic and English without any training on our data).
2. **Centring by language and by video**: we subtract the mean of each
   language group and each video with 20+ comments. Without this the
   clusters follow language and topic instead of opinion.
3. **PCA to 50 dimensions.**
4. **Two indicator features** (positive count, negative count),
   standardised and given weight 0.5. The weight was fixed before we looked
   at any result.

The indicators are counts, not labels, so the method stays unsupervised.

### 3.3 The three algorithms

All three use the same matrix, Euclidean distance and k = 3 (seed 42).

| Algorithm | Setting | Why |
|---|---|---|
| K-Means | 10 random starts | fast, scales almost linearly |
| K-Medoids | FasterPAM | each centre is a real comment, easy to explain |
| Agglomerative | Ward linkage | gives a dendrogram; same kind of objective as K-Means |

### 3.4 Naming the clusters

We name a cluster from its indicator profile: the cluster where almost every
comment has a positive indicator is **positive**, the one dominated by
negative indicators is **negative**, and the one with almost no indicators is
**neutral**. We then read representative comments of each cluster to
confirm the names.

### 3.5 Evaluation design

- **Internal**: silhouette, Davies-Bouldin, Calinski-Harabasz.
- **External**: before clustering we drew a random sample of **300
  comments**, and the three of us labelled them (100 each) as positive,
  negative, neutral or skip, without seeing any cluster number. 292 were
  usable (8 skipped). We also checked **100 randomly chosen removed
  comments** for the relevance filter. Labelled sentiment: neutral 46.3 %,
  negative 39.3 %, positive 11.7 %, skip 2.7 %.
- Measures: ARI and NMI (no cluster-to-label mapping needed), accuracy and
  macro-F1 against a majority-class baseline, confusion tables.
- **Ablation** of five representations, **running time** and **scalability**
  (500 to 4,290 comments).

## 4. Results

### 4.1 The three algorithms

| Algorithm | Silhouette | Davies-Bouldin | Calinski-Harabasz | ARI | NMI | Accuracy | Macro-F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| K-Means | **0.186** | **1.822** | **798.6** | **0.070** | **0.094** | **51.7 %** | **0.468** |
| K-Medoids | 0.185 | 1.823 | 775.4 | 0.056 | 0.082 | 51.4 % | 0.453 |
| Agglomerative | 0.183 | 1.832 | 792.5 | **0.070** | **0.094** | **51.7 %** | **0.468** |

Majority baseline accuracy: 47.6 %. On the 257 labelled comments that are
really about the institute, K-Means reaches ARI 0.073 and NMI 0.125.

Agreement between the algorithms (ARI): K-Means / Agglomerative **0.991**,
K-Means / K-Medoids 0.924, K-Medoids / Agglomerative 0.919.

### 4.2 Ablation: which representation works?

| Variant | Silhouette | NMI with language | ARI (labels) | NMI (labels) |
|---|---:|---:|---:|---:|
| TF-IDF, no stemming | 0.063 | 0.634 | 0.039 | 0.046 |
| TF-IDF, stemmed | 0.064 | 0.623 | 0.045 | 0.051 |
| Raw embeddings | 0.133 | 0.625 | 0.039 | 0.036 |
| Centred embeddings | 0.061 | 0.060 | 0.077 | 0.065 |
| **Centred embeddings + indicators (final)** | **0.186** | **0.021** | 0.070 | **0.094** |

Without centring, the clusters mostly split by language (NMI with language
about 0.62). Centring removes this (0.02). The indicators give the clusters
their sentiment structure.

### 4.3 Running time and scalability (seconds)

| Comments | K-Means | K-Medoids | Agglomerative |
|---:|---:|---:|---:|
| 500 | 0.058 | 0.012 | 0.006 |
| 1,000 | 0.076 | 0.057 | 0.024 |
| 2,000 | 0.128 | 0.133 | 0.121 |
| 4,290 | 0.083 | 0.672 | 0.599 |

K-Means grows almost linearly; K-Medoids and Agglomerative need all pairwise
distances and grow about n².

### 4.4 What the clusters contain (K-Means)

| Cluster | Comments | Profile | What it talks about |
|---|---:|---|---|
| 0 Positive | 1,089 (25.4 %) | 100 % positive indicators | thanks and praise ("thank", "good", "great"), telebirr, service, digital products |
| 1 Negative | 544 (12.7 %) | 88 % negative indicators | complaints ("worst", Wi-Fi), management and politics (13 % vs. 4.7 % overall), and some religious or political arguments between commenters |
| 2 Neutral | 2,657 (61.9 %) | almost no indicators | practical questions and statements: Wi-Fi, telebirr account, packages, internet, data, shares, prices in birr / GB |

By source type, official channels are the most positive (33.1 % positive,
8.6 % negative); media channels are the most negative (24.3 % / 24.3 %);
other channels 15.3 % / 16.6 %. The association is clear but weak
(chi-square p < 0.001, Cramér's V 0.16).

### 4.5 What we found

1. **The algorithms agree; the representation decides.** All three find
   nearly the same partition with almost equal internal quality. K-Means is
   our main algorithm: equal or best on almost every measure and the most
   scalable.
2. **Centring was necessary.** Without it the clusters follow language.
3. **The sentiment structure comes from the indicator features.** The
   clusters are essentially "positive word", "negative word" and "no
   indicator".
4. **Agreement with human sentiment is weak.** The negative cluster is
   precise (29 of its 37 labelled comments are negative), but most negative
   comments (73 of 118) land in the neutral cluster: complaints like
   "ኔትወርክ የለም" ("there is no network") contain no list word.
5. **The relevance filter is precise but misses much** (recall about 39 %).

## 5. Design decisions

| Decision | Reason | Rejected alternative |
|---|---|---|
| One institute; official, media and search sources | assignment rule; at least 3 sources; the official channels alone would be one-sided | news channels only (too few titles name the institute) |
| Keyword rule for relevance, measured by hand | transparent, checkable, keeps the method unsupervised | a trained classifier (needs labels); a zero-shot model (hard to check for Amharic) |
| People's names not used to pick videos | a search for the CEO's first name found singers and actresses | name-based search |
| Remove channel-owner comments | the institute's replies are not public opinion | keeping all replies |
| Cluster only Amharic and English | we must be able to read the clusters | clustering every language blindly |
| Multilingual sentence embeddings | handle Amharic and English in one space without training | AfroXLMR / AmRoBERTa (need supervised fine-tuning); TF-IDF alone (kept as baseline) |
| Centring by language and video | removes language and topic effects | raw embeddings (cluster by language) |
| Two indicator features, weight 0.5 fixed in advance | adds sentiment signal without labels | a "question" flag: it split off all comments with a question mark, so we removed it before any labels existed |
| Ward linkage | same kind of objective as K-Means | average / complete linkage (one giant cluster on text) |
| Blind labelling, sample drawn before clustering | avoids bias towards the clusters | labelling after seeing clusters |
| Global duplicate removal | copies of the same text would weigh twice | per-video duplicates only |
| No author data | not needed; YouTube policy | storing user names or IDs |

## 6. Limitations

- **Sarcasm**: "great network, as always" counts as positive. 8 of 300
  labelled comments were skipped as unclear.
- **Mixed sentiment**: praise followed by a complaint can only go to one
  cluster.
- **Multilingual and code-mixed text**: Amharic in Latin letters is not
  matched by the Amharic word list and can be detected as English; Afaan
  Oromoo is not clustered.
- **Context**: each comment is seen alone, without its video or the comment
  it replies to. ውድ means both "dear" and "expensive", so it is not in the list.
- **Word-list coverage**: the list was first built for general comments;
  telecom complaints often use other words. Five complaint words were added
  after the first results (K-Means ARI 0.064 → 0.070), and we report this.
- **Relevance recall** of about 39 %: the kept data favour comments that name
  the institute or a service. The estimate from 100 comments has a margin of
  about ±10 points.
- **One labeller per comment** and a small sample: only 35 positive labels;
  one or two labels can move ARI or accuracy.
- **Selection bias**: 54 % of the clustered comments come from the official
  channels (no comment cap there), where promotions and prize draws attract
  positive comments and complaints may be hidden. Search returns what
  YouTube ranks high. The percentages describe this sample, **not** what
  Ethiopians think of Ethio Telecom.

## 7. Repository layout

```
ethio-sentiment-clustering/
├── README.md
├── config.yaml               every parameter: institute keywords, channels, queries, models
├── requirements.txt
├── .env.example              template for the YouTube API key (laptop use)
├── run_pipeline.py           runs the stages from the command line
├── notebooks/
│   ├── main_pipeline.ipynb   runs the whole pipeline with tables and figures
│   └── walkthrough.ipynb     end-to-end walkthrough with notes; recomputes and checks results, writes no files
├── src/
│   ├── collect.py            YouTube Data API collection (channels + search)
│   ├── clean.py              cleaning rules 1-6
│   ├── relevance.py          "about the institute" keyword rule
│   ├── langid.py             script and language detection
│   ├── preprocess.py, stem.py  normalisation, tokens, stop words, stemming, indicators
│   ├── vectorize.py          embeddings, centring, PCA, TF-IDF
│   ├── cluster.py            K-Means, K-Medoids, Agglomerative
│   ├── interpret.py          cluster profiles, sentiment names, aspects, sources
│   ├── evaluate.py           metrics, relevance check, timing, ablation
│   ├── visualize.py          figures
│   ├── annotate.py           labelling widgets for the notebook
│   ├── document.py           writes the data collection documentation
│   ├── export.py             builds submission.zip
│   └── config.py, utils.py, textutils.py, pipeline.py
├── resources/                stop words, sentiment word list, emoji polarity, never-stem list, Ethiopic font
├── tests/                    offline tests
├── app/                      presentation app (section 9)
├── scripts/                  prepare the app's data and model numbers
├── .streamlit/config.toml    app theme
└── reports/                  report and presentation outlines; figures/ and tables/ are created by a run
```

Created by a run (not in git): `data/raw`, `data/interim`, `data/processed`,
`data/annotation`, `reports/figures`, `reports/tables`, `logs/`.

| Stage | Main outputs |
|---|---|
| collect | `raw/comments_raw.csv`, `raw/collection_log.json`, `raw/search_results.json` |
| clean | `interim/comments_clean.csv`, `interim/comments_not_about_institute.csv`, `tables/cleaning_report.csv` |
| langid / preprocess | `interim/comments_lang.csv`, `interim/comments_preprocessed.csv` |
| vectorize | `processed/embeddings.npy`, `processed/features.npy` |
| annotation | `annotation/annotation_sample.csv`, `annotation/relevance_check.csv` (never overwritten) |
| cluster | `processed/cluster_labels.csv`, `tables/timing.csv` |
| interpret | `tables/sentiment_mapping.csv`, `tables/aspects_by_cluster.csv`, `processed/final_dataset.csv` |
| evaluate | `tables/metrics.csv`, `ablation.csv`, `scalability.csv`, confusion tables |
| visualize | `reports/figures/*.png` |

## 8. How to run

### Google Colab

1. Put the project folder in Google Drive (`MyDrive/ethio-sentiment-clustering`).
2. Create a YouTube Data API v3 key (Google Cloud Console → enable "YouTube
   Data API v3" → Credentials → API key) and add it in Colab **Secrets** as
   `YOUTUBE_API_KEY`.
3. Open `notebooks/main_pipeline.ipynb`, choose a **T4 GPU** runtime, set
   `RUN_COLLECTION = True` and run all cells.

The daily API quota is 10,000 units and the run stops at 9,000. One search
call costs 100 units and all queries need about 9,600, so a collection from
scratch takes **two days**: run again the next day. Finished videos and saved
search results are reused, so nothing is paid twice.

### Laptop

```
pip install -r requirements.txt
cp .env.example .env              # then put the API key in .env
python run_pipeline.py --collect  # collect and run every stage
python run_pipeline.py --from clean --to visualize   # re-run from saved raw data
python run_pipeline.py --export-only                 # only build submission.zip
```

### Offline, from submission.zip

`submission.zip` contains the collected data, so every table and figure can
be recomputed without an API key. From the unzipped `submission/code/`:

```
pip install -r requirements-frozen.txt
mkdir -p data/raw data/annotation
cp ../dataset/comments_raw.csv data/raw/
cp ../dataset/annotation_sample.csv ../dataset/relevance_check.csv data/annotation/
python run_pipeline.py --from clean --to visualize
```

(On Windows use `mkdir data\raw data\annotation` and `copy`.) The embedding
model (about 1.1 GB) is downloaded on the first run; on a laptop CPU the run
takes about 8 minutes. Or open `notebooks/main_pipeline.ipynb` with
`RUN_COLLECTION = False`.

### Notebooks

- `notebooks/main_pipeline.ipynb` runs the pipeline and shows every table
  and figure.
- `notebooks/walkthrough.ipynb` walks through the project end to end with
  notes, recomputing and checking the results without writing any file.

### Tests (offline, no key, no internet)

```
python tests/test_collect_offline.py     # collection logic with a fake API
python tests/test_pipeline_offline.py    # whole pipeline on invented comments
python tests/test_relevance.py           # the institute keyword rules of config.yaml
python tests/test_stem.py                # stemming rules
python tests/test_lexicon.py             # sentiment word matching
```

Or all at once: `python -m pytest tests`. The invented test comments exist
only in a temporary folder.

## 9. Presentation app

A small Streamlit app presents the project to examiners and classmates,
including people who have not studied machine learning.

Live app: <https://ethio-sentiment-clustering-5k5s6vklcnatvvsr6js35t.streamlit.app/>

| Page | Content |
|---|---|
| Overview | the question, the institute, the data in numbers, the pipeline |
| Results | agreement with the hand labels, ablation, running time, scalability |
| Clusters | sizes, indicators, top words (Amharic with English gloss), aspects, sources, languages, months |
| Try a comment | type an Amharic or English comment; see the indicator words found and the nearest cluster |
| Method & limitations | each step in plain words, the design decisions and the limitations |
| About | the course, the team and where the code and data come from |

Run it locally:

```
pip install -r app/requirements.txt
streamlit run app/streamlit_app.py
```

The app is in this repository only; it is **not** part of `submission.zip`.
It reads only aggregate tables (`app/data`) and numbers (`app/artifacts`),
never a real comment; every number is read from these files at run time.
`scripts/build_app_data.py` copies the allowed aggregate tables and refuses
any table with text or ID columns. `scripts/export_app_artifacts.py`
exports the numbers needed to place a new comment in the final K-Means
clusters and verifies that they reproduce the pipeline's features.

A typed comment has no video, so the app centres by language only. Sending
all 4,290 training comments through the app's path puts **99.98 %** in the
same cluster as the pipeline (ARI **0.9996**). App tests:

```
python -m pytest tests/test_app_privacy.py tests/test_app_numbers.py tests/test_app_inference.py
```

## 10. Data availability and privacy

- The collected comments are **not published** in this repository
  (`data/`, result tables with comment text, the report and the slides are
  excluded by `.gitignore`). They are submitted only in `submission.zip`.
- YouTube's developer policies require stored API data to be refreshed or
  deleted after 30 days, so the dataset cannot be shared publicly.
- **No author names or author IDs are stored.** Only whether a comment was
  written by the channel owner is kept, to apply cleaning rule 4b.
- Example comments in the app and the tests are invented; an automatic test
  checks that no real comment or ID appears there.

## 11. Reproducibility

- One random seed (**42**) for every random step; every parameter is in
  `config.yaml`.
- `requirements-frozen.txt` (in `submission.zip`) lists the exact package
  versions of the final run (Python 3.14).
- Re-running from the submitted raw data gives identical result tables,
  except the running times (`timing.csv`, `scalability.csv` and the
  `seconds` column of `metrics.csv`).
