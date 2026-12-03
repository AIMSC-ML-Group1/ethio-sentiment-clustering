# Unsupervised Sentiment Analysis of Comments about Ethio Telecom

K-Means, K-Medoids and Agglomerative Hierarchical Clustering on YouTube
comments about one Ethiopian institute, **Ethio Telecom** (Machine
Learning Assignment 2). The comments are in Amharic and English.

The instructor (Dr Fantahun) added this rule to the assignment:

> All comments must come from **one institute** and must be **about the
> institute itself**, not about the content presented in the videos.

The other dataset rules still apply: at least 5,000 comments from at least
3 different sources or channels. The group chose Ethio Telecom (the
national telecom operator, with its mobile money service telebirr).

The system collects public comments with the official YouTube API, cleans
them, keeps only the comments that are about Ethio Telecom (a transparent
keyword rule, checked by hand), detects their language, turns them into
numbers, groups them into three clusters with three algorithms, names the
clusters Positive / Negative / Neutral, and evaluates everything against a
manually labelled sample.

An earlier version of this project used comments about news stories from
six media channels. That data does not follow the new rule; it was moved
out of the project folder (`../archive/2026-11-30_media-channels_run/`)
and is not used.

## Team (AIMSC ML Group 1)

| Name | ID | Main contribution |
|---|---|---|
| Amanuel Fentahun | GSR/6337/19 | _fill in_ |
| Ahmed Hibet | GSR/2227/19 | _fill in_ |
| Abel Marie | GSR/1670/29 | _fill in_ |

## Deliverables

| # | Assignment deliverable | Where it comes from |
|---|---|---|
| 1 | Dataset (CSV with source information) | `submission/dataset/comments_dataset.csv` (+ `comments_raw.csv`, `annotation_sample.csv`, `relevance_check.csv`) |
| 2 | Data collection documentation | `reports/data_collection.md`, written by notebook step 10 (institute, channels, search queries, relevance rule) |
| 3 | Source code | this repository (`src/`, `notebooks/main_pipeline.ipynb`, `run_pipeline.py`) |
| 4 | Analysis report | `reports/report_outline.md` → save the final report in `reports/` |
| 5 | Presentation and demo | `reports/presentation_outline.md` → save the slides in `reports/`; demo = the notebook |

The last notebook cell (or `python run_pipeline.py --export-only`) collects
all of this into `submission.zip` and writes `submission/READINESS.md`, a
checklist of the assignment's requirements marked OK or TODO (including
"All comments are about one institute", "At least 5,000 clean comments
about the institute" and "Relevance filter checked by hand"). The
collected data is **not** in this repository (see section 6).

**Final numbers** (collection of 2026-12-02; from `submission/READINESS.md`,
`reports/tables/cleaning_report.csv` and `reports/data_collection.md`):

| | Count |
|---|---|
| Raw comments collected | 33,085 (1,585 videos, 339 channels) |
| Clean comments about Ethio Telecom (after rules 1-6) | **5,136** (official 2,733 / media 239 / other 2,164) |
| Comments clustered (Amharic + English) | 4,290 |
| Sources (channels) in the clean data | 180 |
| Videos in the clean data | 912 |
| Collection date | 2026-12-02 (comments posted 2017-09-23 to 2026-12-02) |

Both dataset rules are met: at least 5,000 comments (33,085 collected,
5,136 after cleaning, all about Ethio Telecom) from at least 3 sources
(180 channels). Most collected comments were removed on purpose: spam and
prize-draw entries, comments written by the channel owner, duplicates, and
comments not about the institute (see `reports/tables/cleaning_report.csv`).
Only 4,290 of the 5,136 are clustered, because only Amharic and English
comments are analysed (section 5, decision 4); the others stay in the
dataset with their language label.

---

## 1. Quick start (Google Colab)

1. Unzip this folder into your Google Drive: `MyDrive/ethio-sentiment-clustering`.
2. Create a YouTube API key (Google Cloud Console → new project → enable
   "YouTube Data API v3" → Credentials → API key). In Colab, open **Secrets**
   (key icon), add `YOUTUBE_API_KEY`, and turn on "Notebook access".
3. `config.yaml` already defines the institute and its sources:
   - `institute`: the name (Ethio Telecom) and the keyword patterns that
     decide what is "about the institute" (section 5).
   - `collection.channels`: the two official channels (Ethio telecom and
     telebirr: every upload with a comment is used) and four media channels (EBC, EBS TV,
     Fana Television, Ethio Forum: only videos whose **title names Ethio
     Telecom**).
   - `collection.search`: 44 YouTube search queries (Amharic and English).
     Most run in two orders (relevance, view count); the four main queries
     (ኢትዮ ቴሌኮም, ethio telecom, ቴሌብር, telebirr) also take result pages 2
     and 3; 8 queries run in the relevance order only. A found video is kept
     only if its title names the institute.
4. Open `notebooks/main_pipeline.ipynb` in Colab. Choose **Runtime → Change
   runtime type → T4 GPU** (makes the embedding step fast).
5. Set `RUN_COLLECTION = True` in step 1 and run the cells from top to bottom.
6. At step 6a, label the annotation sample (set `START_LABELLING = True`),
   then check the removed comments (set `START_RELEVANCE_CHECK = True`).
7. Re-run steps 7 to 10 after labelling.
8. Save the report and slides in `reports/` (PDF, DOCX or PPTX) and run the
   last notebook cell. It builds `submission/` and `submission.zip`, and
   `submission/READINESS.md` lists any requirement that is still TODO.

**API quota.** The daily limit is 10,000 units; the project stops itself
at `quota_budget: 9000`. Listing uploads, downloading comments and
fetching long reply threads cost 1 unit per call, but one search call
costs **100 units**. All 44 queries together are 96 search calls, about
**9,600 units**, so a collection from scratch needs **two days**: run it,
and when it stops at the budget, run it again the next day. Finished
videos are skipped and the search results are saved in
`data/raw/search_results.json`, so nothing is paid twice. With
`search.saved_only: true` the run makes no new search calls and spends the
quota only on comments. If YouTube refuses a search (error 429 "rate
limit"), the run does not stop: it uses the saved results and goes on
downloading.

On a laptop: `pip install -r requirements.txt`, copy `.env.example` to `.env`
and put the key there, then use the notebook or `python run_pipeline.py --collect`
(`--export` builds the submission package at the end; `--export-only` does only that).

### Check the code without a key or internet

```
python tests/test_collect_offline.py     # collection logic with a fake API (channels + search)
python tests/test_pipeline_offline.py    # the whole pipeline with invented comments (incl. rule 6)
python tests/test_relevance.py           # the institute keyword rules of the real config.yaml
python tests/test_stem.py                # stemming rules on hand-made examples
python tests/test_lexicon.py             # sentiment word matching (false hits found in real data)
```

Each must print `... TESTS PASSED` (or, if pytest is installed, run them all with `python -m pytest tests`).
The invented comments exist only inside a temporary folder that is deleted
afterwards. **Never submit them as data.**

---

## 2. What YOU must still do (the code cannot do this for you)

| Task | Where | Time |
|---|---|---|
| Review the institute keyword patterns: do the `name_terms` only name Ethio Telecom and its products? are the `service_terms` services it sells? | `config.yaml` → `institute` | 20 min |
| Look at what rule 6 removed and kept per source | `reports/tables/relevance_summary.csv`, `data/interim/comments_not_about_institute.csv` | 15 min |
| Review the stop words | `resources/stopwords_am.txt`, `stopwords_en.txt` | 15 min |
| Check the joined word forms; add wrong ones to the never-stem list | `reports/tables/stemming_groups.csv` → `resources/stem_exceptions.txt` | 15 min |
| Review and extend the sentiment word list (words about networks, prices, service) | `resources/sentiment_lexicon.csv` | 30 min |
| **Review the 300 drafted labels** (sentiment towards Ethio Telecom + about yes/no): they were drafted by an AI assistant (two independent passes, agreement 96%, kappa 0.94, disagreements resolved by a third pass). Read each comment with its `draft_reason`, correct the label if you disagree, then fill `labelled_by` | `data/annotation/annotation_sample.csv` (Excel, UTF-8) | 1 h |
| **Review the 100 drafted relevance checks** (was the removed comment about Ethio Telecom? yes / no) and fill `labelled_by` | `data/annotation/relevance_check.csv` | 20 min |
| After the review: re-run `python run_pipeline.py --from evaluate --export` and update the numbers in the report and slides if any changed | | 15 min |
| Read the representative comments and confirm the cluster → sentiment mapping | notebook step 7 | 30 min |
| Check the topic keywords (already set for Ethio Telecom; they are also used for the aspect table) | `config.yaml` → `interpret.topics` | 10 min |
| Edit the report and slide drafts, fill the `[TEAM: ...]` placeholders, and state in the report how the labels were reviewed | `reports/Ethio_Telecom_Sentiment_Report_DRAFT.docx`, `reports/Ethio_Telecom_Sentiment_Presentation_DRAFT.pptx` | 3 h |

The word lists and keyword patterns were drafted for you as a starting
point. You read Amharic; check every word, because you must be able to
defend the lists.

**Labelling rule.** Label the sentiment the comment expresses **towards the
institute** (its services, prices, network, telebirr, staff, management),
not towards other things in the video (a singer in an advert, a news
story, a prize). If a comment is not about the institute at all (it passed
the keyword filter by mistake), clear the "about Ethio Telecom" checkbox
(`about_institute = no`) and still give a sentiment label or "skip".
These two hand checks measure how good the keyword filter is (precision
and recall, section 5, decision 2).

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
checked against the real comments. Note: that first run was on the old
news-channel data. Comments about a telecom company use other words
("ኔትወርክ የለም" "there is no network", "ውድ ነው" "it is expensive"), so
check the list again on the Ethio Telecom comments.
`tests/test_lexicon.py` checks these cases.

---

## 3. Folder layout

```
ethio-sentiment-clustering/
├── README.md                 this file
├── requirements.txt          packages to install
├── config.yaml               every parameter of the project (institute, channels, search ...)
├── .env.example              template for the API key (laptop use)
├── run_pipeline.py           run the stages from the command line
├── notebooks/
│   └── main_pipeline.ipynb   the full workflow with tables and figures
├── src/
│   ├── config.py             loads config.yaml and the API key
│   ├── utils.py              logging, seeds, CSV / JSON helpers
│   ├── textutils.py          shared patterns: links, emojis, scripts
│   ├── relevance.py          is a text about the institute? (keyword rules from config)
│   ├── collect.py            stage 1  YouTube Data API collection (channels + search)
│   ├── clean.py              stage 2  empty rows, spam, duplicates, rule 6 "not about the institute"
│   ├── langid.py             stage 3  script and language detection
│   ├── preprocess.py         stage 4  normalization, tokens, stop words, indicators
│   ├── stem.py               stage 4  light Amharic / English stemming (corpus-checked)
│   ├── vectorize.py          stage 5  embeddings, centering, PCA, TF-IDF
│   ├── cluster.py            stage 6  the three clustering algorithms
│   ├── interpret.py          stage 7  cluster analysis, sentiment mapping, aspects, sources
│   ├── evaluate.py           stage 8  annotation samples, metrics, relevance check, timing, ablation
│   ├── visualize.py          stage 9  all figures
│   ├── annotate.py           labelling buttons for the notebook (sentiment and relevance modes)
│   ├── document.py           writes reports/data_collection.md
│   ├── pipeline.py           connects the stages through saved files
│   └── export.py             builds the submission package and readiness checks
├── resources/
│   ├── stopwords_am.txt, stopwords_en.txt, stopwords_om.txt, stem_exceptions.txt
│   ├── sentiment_lexicon.csv, emoji_polarity.csv
│   └── fonts/                Ethiopic font for figures (open licence)
├── tests/                    offline tests (fake API, invented comments, real keyword rules)
├── reports/
│   ├── report_outline.md, presentation_outline.md
│   ├── data_collection.md    created by the notebook (deliverable 2)
│   ├── figures/              created: PNG figures
│   └── tables/               created: CSV result tables
├── data/                     created when you run the project
│   ├── raw/                  comments_raw.csv (never edited), collection_log.json,
│   │                         search_results.json (saved searches), by_video/
│   ├── interim/              comments_clean.csv, comments_not_about_institute.csv,
│   │                         comments_lang.csv, comments_preprocessed.csv
│   ├── processed/            analysis_dataset.csv, embeddings.npy, features.npy,
│   │                         embeddings_meta.json, cluster_labels.csv, cluster_info.json,
│   │                         kmeans_centers.npy, linkage.npy, final_dataset.csv
│   └── annotation/           annotation_sample.csv, relevance_check.csv (your manual labels)
└── logs/pipeline.log         created: record of every run
```

## 4. Data flow

| Stage | Reads | Writes |
|---|---|---|
| collect | config, API key | `raw/comments_raw.csv`, `raw/collection_log.json`, `raw/search_results.json` |
| clean (rules 1-6) | raw CSV | `interim/comments_clean.csv`, `interim/comments_not_about_institute.csv` (removed by rule 6), `tables/cleaning_report.csv`, `tables/relevance_summary.csv` |
| langid | clean CSV | `interim/comments_lang.csv`, `tables/language_distribution.csv` |
| preprocess | lang CSV, resources | `interim/comments_preprocessed.csv`, `tables/stemming_groups.csv` |
| vectorize | preprocessed CSV | `processed/analysis_dataset.csv`, `embeddings.npy`, `embeddings_meta.json`, `features.npy` |
| annotation | analysis dataset, removed comments | `annotation/annotation_sample.csv`, `annotation/relevance_check.csv` (both never overwritten) |
| cluster | features | `processed/cluster_labels.csv`, `linkage.npy`, `kmeans_centers.npy`, `cluster_info.json`, `tables/timing.csv` |
| interpret | features, labels | cluster tables, `tables/sentiment_mapping.csv`, `tables/aspects_by_cluster.csv`, `tables/sentiment_by_source.csv`, `tables/sentiment_by_source_type.csv`, `tables/association_tests.csv`, `processed/final_dataset.csv` |
| evaluate | features, labels, your labels | `tables/metrics.csv`, `tables/relevance_check.csv`, `scalability.csv`, `ablation.csv`, confusion tables |
| visualize | all of the above | `reports/figures/*.png` (01-13, and `14_sentiment_by_source_type.png`) |

Every stage starts from saved files, so any stage can be re-run alone.
The columns `source_type` (official / media / other), `about_match` (which
kind of keyword made the comment count: name / service / address) and
`about_terms` (the matched words) are added at collection and cleaning and
carried through to `final_dataset.csv` and the submitted dataset.

---

## 5. Main design decisions (and what was rejected)

1. **One institute, three ways to find its videos** (instructor's rule).
   All comments are about Ethio Telecom. Videos come from:
   - the institute's **official channels** (Ethio telecom, telebirr): every
     upload with at least one comment (`videos_per_channel: 2000` for these
     two; the global limit of 400 videos had cut the official channel off at
     400 of its 1,069 uploads and was lifted in the last collection round),
     because each video there is the institute speaking;
   - **media channels** (EBC, EBS TV, Fana Television, Ethio Forum): only
     videos whose **title names** Ethio Telecom (or telebirr, ቴሌ ...);
   - **YouTube search** (44 queries, e.g. "ኢትዮ ቴሌኮም ኔትወርክ", "ethio
     telecom package price"): only videos whose title names the
     institute. Channels found only this way get `source_type = other`.

   A video found twice is downloaded once. A video needs at least one
   comment (`min_comments_per_video: 1`; it was 5 at first, and was
   lowered in the second collection because the institute's own videos
   with 1-4 comments are among the most relevant). Other channels keep
   their limits: at most 400 videos and about 3,000 comments per channel
   (`videos_per_channel`, `max_comments_per_channel`), at most 2,000
   comments per video.

   Why several kinds of source: the
   assignment needs at least 3 sources, and comments under the institute's
   own promotions alone would give a one-sided picture. The survey on
   2026-12-02 showed why search is needed: the official channel has 1,069
   uploads with about 13,900 comments, but in the newest 6,000 uploads of
   the news channels only a few titles name Ethio Telecom (EBC 2, EBS 6,
   Fana 19), with few comments.

   Why YouTube only: Facebook needs business verification and app review to
   read public Page comments, and Telegram's terms forbid harvesting
   platform data to build machine-learning models.
2. **"About the institute" is a transparent keyword rule** (`config.yaml` →
   `institute`, `src/relevance.py`, cleaning rule 6). A comment is kept if:
   - it has a **name term**: a word that names the institute or its own
     products (ኢትዮ ቴሌኮም, ቴሌ, ቴሌብር, telebirr, Zemen Gebeya ...); or
   - it has a **service term**: a service the institute sells (ኔትወርክ
     "network", ኢንተርኔት, ፓኬጅ "package", SIM card, data, Wi-Fi, ደንበኛ
     "customer" ...). These count only because every collected video is
     itself about the institute: "ኔትወርክ የለም" ("there is no network")
     under such a video is about Ethio Telecom's network. Under a random
     video the same words could mean any company, so service words are
     never used to choose videos; or
   - it **speaks to the institute** ("your staff", Amharic -ችሁ as in
     ስራችሁ "your work") **and** it was posted on an official channel,
     where "you" can only mean the institute. Under a news video "you"
     could be the journalist, so there it does not count.

   Everything else (prayers, greetings, comments on the singer of an
   advert, "pick me" under a prize draw) is removed and saved in
   `comments_not_about_institute.csv`. `relevance_summary.csv` shows per
   source how many comments each kind of keyword kept and how many were
   removed. Some service terms (prices in MB/GB, account, agent, password,
   staff, "the company") were added after reading 95 removed comments of
   the first collection on 2026-12-02 (see the comment in `config.yaml`).

   Two earlier cleaning rules also matter for "about the institute":
   - **Rule 4 (spam) removes prize-draw entries.** Under prize-draw videos
     people post their telebirr transaction number (for example
     "AA46VSR596") to take part. That is an entry, not an opinion. A code is
     a token of 8-14 letters and digits that switches between letters and
     digits at least twice (`textutils.looks_like_code`), so "1000birr",
     "5GB" or "telebirr2024" are NOT removed.
   - **Rule 4b removes comments written by the channel owner.** With
     replies switched on, Ethio Telecom's customer service answers
     ("ውድ ደንበኛችን…" "Dear customer…", "please send us your service number")
     would count as comments. They are the institute speaking, not opinions
     about it. The collector stores `by_channel_owner` (True when the
     channel that posted the video wrote the comment; the author's ID itself
     is not stored). Where it is known, every comment by the channel owner
     is removed: on the official channels that is Ethio Telecom, on other
     channels the video's maker answering viewers (part of the video's
     content, not public opinion). In the final data the column is known
     for 13,643 of the 33,085 raw comments (1,699 by the owner: 1,131
     official, 568 other). The videos downloaded in the first rounds
     (19,442 comments)
     have no value; for them the rule uses the institute's reply phrases
     (`cleaning.institute_reply_patterns`), only on replies on the official
     channels. A random sample of 25 replies removed this way were all
     customer service answers.

   **People's names are not title keywords.** A search for the CEO's first
   name (ፍሬሕይወት) found singers and actresses with the same name, so only
   her full name (ፍሬህይወት ታምሩ) counts, and only in comments.

   **Why a keyword rule and not a model.** A trained relevance classifier
   would need labelled examples, which breaks the unsupervised rule of the
   assignment, and a zero-shot model is hard to check for Amharic. The
   keyword rule is transparent (every kept comment shows the matched words
   in `about_terms`), anyone can check it, and its errors are **measured**
   by hand: precision from the `about_institute` column of the annotation
   sample (kept comments that really are about the institute), and the
   missed share from `relevance_check.csv` (100 random removed comments
   that were about it after all). Together they give an estimated recall:
   kept × precision / (kept × precision + removed × missed share). The
   result is `tables/relevance_check.csv`.
3. **No author data.** Not needed for clustering, and YouTube's developer
   policies forbid storing data that identifies users without consent.
4. **Only Amharic and English are clustered** (`analysis.languages`). You
   must be able to read a language to interpret and validate its clusters.
   Other languages stay in the dataset with their label.
5. **Emojis are kept as sentiment indicators**, not deleted as noise. The
   assignment asks to remove *irrelevant* symbols; ❤️ and 😡 are relevant.
6. **Multilingual sentence embeddings** (`intfloat/multilingual-e5-base`)
   instead of TF-IDF alone. Rejected: AfroXLMR / AfriBERTa / AmRoBERTa, which
   are language models that need supervised fine-tuning to give good sentence
   vectors, and that would break the unsupervised rule. TF-IDF is kept as a
   baseline in the ablation table.
7. **Centering by language and by video.** Raw embeddings cluster by language
   and topic. Subtracting the group averages removes these. Cost: sentiment
   differences *between* videos are reduced in the embedding part; the
   sentiment features keep them. The ablation table shows the effect
   (`nmi_with_language`, `nmi_with_video`).
8. **Sentiment indicator features** (positive and negative word + emoji
   counts). These are indicators, not labels, so the method stays unsupervised.
   Their weight (`sentiment_weight: 0.5`) was fixed in advance. If you change
   it after seeing ARI, say so in the report. A question flag was also used
   at first, but on the real data it made every algorithm split off "comments
   with a question mark" as one cluster; it was removed before any labels
   existed (evidence in `config.yaml`, `sentiment_features`) and is now used
   only to describe clusters. **Report this change and the evidence.** That
   evidence comes from the first run on the old news-channel data; check
   that it still holds on the Ethio Telecom comments.
   Note also that the embeddings alone did not separate sentiment in that run
   (the `emb_centered` row of the ablation table): the indicators drove the
   sentiment structure, which is a finding to discuss.
9. **Light, corpus-checked stemming** (`src/stem.py`) for TF-IDF, top terms
   and word clouds. Amharic prefixes (የ, ለ, በ, ከ, ስለ, እንደ …) and suffixes
   (-ን, -ው, -ዎች, -ችን …) are removed only if the remaining stem is itself a
   word in the collected comments, so root words like ሰላም and ከተማ are not
   cut. English gets plural / -ed / -ing handling the same way. The embedding
   model gets full words (it splits them into sub-word pieces itself). The
   ablation compares `tfidf` with `tfidf_nostem`. Rejected: HornMorpho (heavy
   to install, slow) and fixed-rule light stemmers without a corpus check.
10. **Same matrix, same distance, k = 3 for all algorithms.** Ward linkage for
    hierarchical clustering because it minimizes the same kind of objective as
    K-Means. Rejected: average / complete linkage (one giant cluster on text).
11. **Blind annotation.** The sample is drawn before clustering and shows no
    cluster numbers. ARI and NMI need no cluster → sentiment mapping.
    `metrics.csv` also gives `ari_about` / `nmi_about`: the same measures
    on the labelled comments marked as about the institute only.
12. **Duplicates are removed across the whole dataset** (`duplicate_scope:
    global`). This also removes repeated short praise like "ጎበዝ", which makes
    the positive share a little smaller. Set `video` to keep them. Replies
    are kept (`include_replies: true`): under complaint videos the replies
    also discuss the institute. The API gives only 5 replies with each
    thread; longer threads are fetched completely with `comments.list`.
13. **Sentiment by source, source type and aspect.** Search adds many small
    channels, so sources with fewer than `interpret.min_comments_per_source`
    (100) comments are pooled into "Other channels (< 100 comments each)"
    in `sentiment_by_source.csv`. `sentiment_by_source_type.csv` (figure 14)
    compares official / media / other channels. The **topic** of a comment
    comes from its video title; the **aspect table**
    (`aspects_by_cluster.csv`) counts which aspects (network, prices,
    telebirr, customer service ...) the comment text itself mentions, per
    cluster. It is a rough keyword count to describe clusters, not a
    classifier.

## 6. Things to be honest about in the report

- **Expected quality is modest.** Low silhouette values and low ARI are
  normal for this task. The grade depends on the analysis.
- **Selection bias.**
  - Comments on the official channels are often under promotions and prize
    draws ("congratulations", "pick me"), which pushes them towards
    positive or off-topic; complaints may be deleted or hidden by the
    channel owner.
  - Search returns what YouTube ranks high (relevance, view count), not a
    random sample of all videos about Ethio Telecom.
  - The most-commented videos are chosen first.
- **The official channel may dominate the data.** It has no comment cap
  (`max_comments_per_channel: null`), while media channels are capped.
  Report the share of each source type (`sentiment_by_source_type.csv`),
  and do not read overall percentages as "what Ethiopians think of Ethio
  Telecom".
- **The relevance filter makes errors.** Report its measured precision and
  estimated recall (`relevance_check.csv`), with the sample sizes. A recall
  estimate from 100 removed comments has a wide margin.
- **If you compare variants, report all of them** (the ablation table does).
- **YouTube's 30-day rule.** YouTube's policy says stored API data such as
  comment text must be refreshed or deleted after 30 days. Collect close to
  the deadline, state the collection date, do not publish the dataset
  publicly, and ask your instructor how the submitted CSV should be handled.

## 7. What was tested, and what was not

Tested offline (`tests/`):
- collection logic with a fake API: official channels keep all uploads,
  media channels only titles that name the institute; search keeps only
  such titles, skips excluded channels and videos already taken, and
  reuses saved search results (no second payment); paging, retries,
  disabled comments, quota stop, resume;
- every stage from cleaning to figures with invented comments, including
  rule 6, `relevance_check.csv`, the relevance measures, pooling of small
  sources and figure 14;
- the real `institute` patterns of `config.yaml` on hand-made examples
  (for example ቴሌቪዥን "television" and ቴሌግራም must not count as ቴሌ);
- earlier: the notebook from top to bottom with the TF-IDF variant, and
  running time and memory with 9,000 rows.

**Tested live:**
- **2026-11-29 (old news-channel design):** the YouTube API calls, comment
  download with every column filled, and the embedding model
  (`intfloat/multilingual-e5-base`, ~1.1 GB, runs on CPU; expect several
  minutes for the encoding step, use a T4 GPU in Colab). The real Amharic
  comments were also used to check the stemmer; two wrong merges found
  there were fixed.
- **2026-12-02 (Ethio Telecom design):** the channel IDs of all six
  configured channels were checked with `channels.list`, the uploads of
  the official and news channels were surveyed (numbers in section 5), and
  the whole collection was run live in several rounds on one day (with two
  API keys): first collection; replies switched on; 8 complaint queries
  added; 20 more queries, result pages 2-3, `min_comments_per_video` 5 → 1
  and complete reply threads. Samples of kept and removed comments were
  read after the first rounds; this led to the code rule, rule 4b, the
  address rule and the extra service terms. YouTube's search rate limit
  (error 429) was hit several times; the collector now handles it. 86 of
  the 96 search calls were made; the 10 refused ones (pages 2-3 of
  "ethio telecom" by view count, and of ቴሌብር and telebirr) were not
  repeated, because the last rounds added almost no new comments. The
  intermediate files of these rounds are in
  `../archive/2026-12-02_intermediate-collections/` (not used).

**Not tested:** the optional GlotLID language model. If you run a trial,
set `max_comments_per_video` to its real value: finished videos are never
downloaded again, so a trial with a lower limit would leave those videos
short in the real run. Deleting `data/raw/by_video/` starts the collection
from scratch (and deleting `data/raw/search_results.json` pays for the
searches again).
