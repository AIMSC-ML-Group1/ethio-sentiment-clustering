"""Try a comment: place one typed comment in the final K-Means clusters.

Uses ``app/inference.py`` (the same steps as the pipeline, except centring by
video, which a typed comment cannot have). Every result number on this page
is read from ``app/data`` or ``app/artifacts`` through ``common``.

The example comments below are INVENTED for this page. They are not taken
from the collected data or from the report.
"""
from __future__ import annotations

import html
import threading
import time

import altair as alt
import pandas as pd
import streamlit as st

import common
import inference

# --------------------------------------------------------------------------- #
# Invented example comments (label, text). Each label was checked against the
# real model with inference.predict before it was written here.
# --------------------------------------------------------------------------- #
EXAMPLES: list[tuple[str, str]] = [
    ("Amharic - praise",
     "ቴሌብር በጣም አሪፍ ነው፣ ገንዘብ መላክ ቀላል ሆኗል። እናመሰግናለን!"),
    ("Amharic - complaint",
     "የኢትዮ ቴሌኮም አገልግሎት በጣም ደካማ ነው። የደንበኞች አገልግሎት ስልክ አይነሳም፣ ያሳዝናል።"),
    ("English - praise",
     "Great job Ethio Telecom, the 4G speed in our area is excellent now 👍"),
    ("English - question",
     "How can I check how much mobile data is left on my prepaid package?"),
    ("Sarcasm (fools the word list)",
     "Wow, amazing service as usual, Ethio Telecom. Three days without internet in our neighbourhood."),
    ("Complaint without list words",
     "ከትናንት ጀምሮ ኢንተርኔት አይሰራም፣ ስደውል ማንም አያነሳም።"),
]

TEXT_KEY = "try_comment_text"
RUN_KEY = "try_comment_run"
RESULT_KEY = "try_comment_result"

# The language detector can also return these codes, which common.LANGUAGE_LABELS
# does not name (src/langid.py). Local fallback labels for this page only.
EXTRA_LANGUAGE_LABELS = {"emoji_only": "Only emojis", "other": "Other language"}


# --------------------------------------------------------------------------- #
# Cached resources (loaded once per server process)
# --------------------------------------------------------------------------- #
class _EncoderLoader:
    """Loads the sentence-embedding model in a background thread.

    The load starts as soon as the page is opened, so the model is usually ready
    by the time a visitor has picked or typed a comment (the first load can take
    half a minute).
    """

    def __init__(self, model_name: str, max_seq_length: int) -> None:
        self._done = threading.Event()
        self._result: tuple[inference.Encoder, float] | None = None
        self._error: BaseException | None = None
        threading.Thread(target=self._load, args=(model_name, max_seq_length), daemon=True).start()

    def _load(self, model_name: str, max_seq_length: int) -> None:
        start = time.perf_counter()
        try:
            self._result = (inference.load_encoder(model_name, max_seq_length), time.perf_counter() - start)
        except BaseException as exc:  # re-raised in get(), in the page's own thread
            self._error = exc
        finally:
            self._done.set()

    def ready(self) -> bool:
        return self._done.is_set()

    def get(self) -> tuple[inference.Encoder, float]:
        """The encoder and how many seconds its load took (waits for the load to finish)."""
        self._done.wait()
        if self._error is not None:
            raise self._error
        assert self._result is not None
        return self._result


@st.cache_resource(show_spinner=False)
def _encoder_loader(model_name: str, max_seq_length: int) -> _EncoderLoader:
    """One loader per server process (the model then stays in memory)."""
    return _EncoderLoader(model_name, max_seq_length)


@st.cache_resource(show_spinner=False)
def _artifacts() -> inference.Artifacts:
    return inference.load_artifacts()


@st.cache_resource(show_spinner=False)
def _resources() -> dict:
    return inference.load_resources()


# --------------------------------------------------------------------------- #
# Helpers (local to this page)
# --------------------------------------------------------------------------- #
def _use_example(text: str) -> None:
    st.session_state[TEXT_KEY] = text
    st.session_state[RUN_KEY] = True


def _request_run() -> None:
    st.session_state[RUN_KEY] = True


def _clear_result() -> None:
    st.session_state.pop(RESULT_KEY, None)


def _highlight(pred: inference.Prediction) -> str:
    """Normalised text as safe HTML, with indicator words marked by how they were counted."""
    text = pred.normalised_text
    parts: list[str] = []
    pos = 0
    for m in sorted(pred.matches, key=lambda x: x.start):
        if m.start < pos:          # overlapping match: keep the first one
            continue
        parts.append(html.escape(text[pos:m.start]))
        css = "pos" if m.counted_as == "positive" else "neg"
        if m.negated:
            tip = f"listed as {m.listed_as}, counted as {m.counted_as} because of a negation"
            parts.append(f'<mark class="{css}" title="{html.escape(tip)}">'
                         f'{html.escape(text[m.start:m.end])}&nbsp;&#8635;</mark>')
        else:
            parts.append(f'<mark class="{css}" title="{html.escape(m.counted_as)} word">'
                         f'{html.escape(text[m.start:m.end])}</mark>')
        pos = m.end
    parts.append(html.escape(text[pos:]))
    body = "".join(parts).replace("\n", "<br>")
    pos_c, neg_c = common.SENTIMENT_COLORS["positive"], common.SENTIMENT_COLORS["negative"]
    legend = (f'<div style="font-size:.82rem; color:{common.MUTED}; margin-top:.5rem;">'
              f'<span style="color:{pos_c}; font-weight:700;">&#9632;</span> counted as positive &nbsp; '
              f'<span style="color:{neg_c}; font-weight:700;">&#9632;</span> counted as negative &nbsp; '
              '&#8635; flipped by a negation</div>')
    return (f'<div class="eh" style="background:#FFFFFF; border:1px solid {common.BORDER}; '
            f'border-radius:.7rem; padding:.8rem 1rem; margin:.4rem 0 1rem;">'
            f'<div style="font-size:1.15rem; line-height:1.9;">{body}</div>{legend}</div>')


def _result_banner(sentiment: str, cluster: int, lang_name: str) -> str:
    """Big coloured card with the nearest cluster and its sentiment name."""
    color = common.SENTIMENT_COLORS.get(sentiment, common.TEAL)
    # White text is too faint on the light neutral grey, so that card uses dark text.
    fg = common.TEXT if sentiment == "neutral" else "#FFFFFF"
    return (f'<div class="eh" style="background:{color}; color:{fg}; border-radius:.8rem; '
            f'padding:1rem 1.2rem; margin:.4rem 0 1rem;">'
            f'<div style="font-size:.8rem; font-weight:700; letter-spacing:.06em; text-transform:uppercase; '
            f'opacity:.9;">Nearest K-Means cluster</div>'
            f'<div style="font-size:clamp(1.4rem,5vw,1.9rem); font-weight:700; line-height:1.2; margin:.2rem 0;">'
            f'Cluster {cluster} &middot; {html.escape(sentiment.capitalize())}</div>'
            f'<div style="font-size:.92rem; opacity:.95;">Language: {html.escape(lang_name)}. The cluster was '
            'named after its sentiment indicators when the project ran (see Clusters).</div></div>')


def _distance_chart(pred: inference.Prediction, names: dict[int, str]) -> alt.Chart:
    rank = {s: i for i, s in enumerate(common.SENTIMENT_ORDER)}
    rows = sorted(pred.distances.items(), key=lambda cd: rank.get(names[cd[0]], len(rank)))
    df = pd.DataFrame(
        [{"cluster": f"{'▶ ' if c == pred.cluster else ''}Cluster {c} · {names[c]}",
          "sentiment": names[c], "distance": d, "nearest": c == pred.cluster}
         for c, d in rows]
    )
    max_d = float(df["distance"].max()) if len(df) else 1.0
    base = alt.Chart(df).encode(
        y=alt.Y("cluster:N", title=None, sort=list(df["cluster"])),
        x=alt.X("distance:Q", title="Distance to centre (shorter = closer)",
                scale=common.room_scale(max_d, 1.3)),
    )
    bars = base.mark_bar(cornerRadiusEnd=3).encode(
        color=common.sentiment_color(legend=False),
        stroke=alt.condition("datum.nearest", alt.value(common.TEXT), alt.value(None)),
        strokeWidth=alt.condition("datum.nearest", alt.value(2), alt.value(0)),
        tooltip=[alt.Tooltip("cluster:N", title="Cluster"),
                 alt.Tooltip("distance:Q", title="Distance", format=".3f")],
    )
    labels = base.mark_text(align="left", dx=4, fontSize=13).encode(
        text=alt.Text("distance:Q", format=".2f"))
    return (bars + labels).properties(height=common.rows_height(len(df)), title="Distance to each cluster centre")


# --------------------------------------------------------------------------- #
# Data (all numbers from app/data and app/artifacts)
# --------------------------------------------------------------------------- #
info = common.inference_info()
cfg = common.settings()
names = common.cluster_sentiment("kmeans")
mapping = common.table("sentiment_mapping")
km_map = mapping[mapping["algorithm"] == "kmeans"].set_index("sentiment")
km = common.metric_row("kmeans")
cons = info["consistency"]
share_same = float(cons["share_same_cluster"])
n_features = int(info["n_features"])
n_pca = int(info["pca_components"])
loader = _encoder_loader(str(info["embedding_model"]), int(info["max_seq_length"]))  # starts loading now

# --------------------------------------------------------------------------- #
# Header
# --------------------------------------------------------------------------- #
common.hero(
    "Try a comment",
    f"Type a comment about {cfg['institute']} in Amharic or English and see which "
    "K-Means cluster it lands in, and why.",
    eyebrow="Live demo",
)

common.kpi_cards([
    ("Clusters", common.fmt_int(len(names)), "positive, neutral, negative", common.GLOSSARY["kmeans"]),
    ("Numbers per comment", common.fmt_int(n_features),
     f"{common.fmt_int(n_pca)} embedding + {common.fmt_int(n_features - n_pca)} indicator counts",
     common.GLOSSARY["pca"]),
    ("Same cluster as the pipeline", common.fmt_pct(share_same, 2),
     f"of {common.fmt_int(cons['n_comments'])} project comments", common.GLOSSARY["centring"]),
    ("Accuracy on team labels", common.fmt_pct(km["accuracy_indicator_mapping"]),
     f"baseline {common.fmt_pct(km['majority_baseline_accuracy'])}", common.GLOSSARY["accuracy"]),
])

# --------------------------------------------------------------------------- #
# Input
# --------------------------------------------------------------------------- #
common.section("Your comment", "Pick an example or type your own. The examples are invented for this "
                               "app; they are not real comments.")
cols = st.columns(2)
for i, (label, text) in enumerate(EXAMPLES):
    cols[i % 2].button(label, key=f"example_{i}", on_click=_use_example, args=(text,),
                       width="stretch")

st.text_area("Comment (Amharic or English)", key=TEXT_KEY, height=110, on_change=_clear_result,
             placeholder="For example: The new data package is very good, thank you!")
st.button("Analyse", type="primary", icon=":material/search:", on_click=_request_run)

if st.session_state.pop(RUN_KEY, False):
    text = str(st.session_state.get(TEXT_KEY, "")).strip()
    if not text:
        st.session_state.pop(RESULT_KEY, None)
        st.info("Please type a comment first, or click one of the examples.")
    else:
        art = _artifacts()
        res = _resources()
        if loader.ready():
            encoder, load_seconds = loader.get()
        else:
            with st.spinner("Loading the language model. This happens only once and can take up to a minute ..."):
                encoder, load_seconds = loader.get()
        with st.spinner("Analysing ..."):
            start = time.perf_counter()
            pred = inference.predict(text, encoder, res, art)
            elapsed_ms = (time.perf_counter() - start) * 1000
        st.session_state[RESULT_KEY] = {"pred": pred, "ms": elapsed_ms, "load_s": load_seconds,
                                        "text": text}

# --------------------------------------------------------------------------- #
# Result
# --------------------------------------------------------------------------- #
result = st.session_state.get(RESULT_KEY)
if result is not None and result.get("text") != str(st.session_state.get(TEXT_KEY, "")).strip():
    # The text was changed after the analysis: do not show an old result under new text.
    st.session_state.pop(RESULT_KEY, None)
    result = None
if result is not None:
    pred: inference.Prediction = result["pred"]
    lang_name = common.LANGUAGE_LABELS.get(pred.language,
                                           EXTRA_LANGUAGE_LABELS.get(pred.language, pred.language))
    common.section("Result")

    if not pred.supported:
        common.kpi_cards([
            ("Detected language", lang_name),
            ("Language confidence", common.fmt_pct(pred.language_confidence, 0)),
        ])
        common.callout(str(pred.reason), kind="bad", title="This comment cannot be placed")
    else:
        st.html(_result_banner(str(pred.sentiment), int(pred.cluster), lang_name))
        common.kpi_cards([
            ("Language confidence", common.fmt_pct(pred.language_confidence, 0), lang_name,
             "How sure the project's rule-based language detector is (0 to 100%)."),
            ("Positive indicators", common.fmt_int(pred.positive_total), "words + emojis",
             common.GLOSSARY["indicator"]),
            ("Negative indicators", common.fmt_int(pred.negative_total), "words + emojis",
             common.GLOSSARY["indicator"]),
        ])
        if pred.code_mixed:
            common.callout(f"This comment mixes languages. The detector picked **{lang_name}**, and the "
                           "comment is centred with that language's average.", kind="note")

        common.show_chart(_distance_chart(pred, names))
        st.caption(f"Each comment is a point with {common.fmt_int(n_features)} numbers; it goes to the "
                   "cluster whose centre (average point) is nearest.")

        st.markdown("**Sentiment indicators found** (text after normalisation)")
        st.html(_highlight(pred))
        for m in (m for m in pred.matches if m.negated):
            st.caption(f"↻ \"{m.word}\" is listed as {m.listed_as}, but a nearby negation made it "
                       f"count as {m.counted_as}.")
        emoji_bits = []
        if pred.positive_emojis:
            emoji_bits.append("positive emojis: " + " ".join(pred.positive_emojis))
        if pred.negative_emojis:
            emoji_bits.append("negative emojis: " + " ".join(pred.negative_emojis))
        if emoji_bits:
            st.caption("; ".join(emoji_bits).capitalize())
        if pred.positive_total == 0 and pred.negative_total == 0:
            common.callout("No word or emoji from the list was found, so the comment will almost "
                           "always land in the neutral cluster.", kind="note")

    st.caption(f":material/timer: Analysed in {result['ms']:.0f} ms. The language model "
               f"({info['embedding_model']}) took {result['load_s']:.1f} s to load the first time; "
               "it then stays in memory.")

# --------------------------------------------------------------------------- #
# Reliability notes (numbers from app/artifacts and app/data)
# --------------------------------------------------------------------------- #
common.section("How far can you trust this answer?",
               "Four things to keep in mind. Try the examples above to see them happen.")

if share_same < 0.90:
    common.callout("The app path agrees with the real clusters for less than 90% of the project "
                   "comments, so the result on this page is unreliable.", kind="warn")

common.info_cards([
    ("Almost the same steps as the project",
     "In the project, each embedding was centred by language and by video. A typed comment has no "
     "video, so the app centres by language only. Sending all project comments through the app's "
     "path shows how little this changes.",
     [("Same cluster", common.fmt_pct(share_same, 2)),
      ("Changed", common.fmt_pct(1 - share_same, 2)),
      ("ARI", common.fmt_num(cons["ari"]))]),
    ("The answer mostly follows the word list",
     "The clusters are almost fully decided by the sentiment indicators. A comment with a listed "
     "positive word will very likely be called positive, whatever it means.",
     [("Positive cluster: more positive", common.fmt_pct(km_map.loc["positive", "share_positive_indicators"])),
      ("Negative cluster: more negative", common.fmt_pct(km_map.loc["negative", "share_negative_indicators"])),
      ("Neutral cluster: none", common.fmt_pct(km_map.loc["neutral", "share_no_indicator"]))]),
    ("Known ways it goes wrong",
     "**Sarcasm**: \"wow, amazing ...\" counts as positive. **Complaints in unlisted words** (no "
     "network, internet down) land in neutral. **Mixed sentiment**: praise and criticism both count, "
     "so the comment can go either way."),
    ("Weak agreement with people",
     f"On the {common.fmt_int(km['n_labelled'])} comments the team labelled by hand, the K-Means "
     "clusters are " + ("only a little better than" if float(km["accuracy_indicator_mapping"])
                        > float(km["majority_baseline_accuracy"]) else "no better than")
     + " always guessing the most common label.",
     [("Accuracy", common.fmt_pct(km["accuracy_indicator_mapping"])),
      ("Baseline", common.fmt_pct(km["majority_baseline_accuracy"])),
      ("ARI", common.fmt_num(km["ari"])),
      ("NMI", common.fmt_num(km["nmi"]))]),
])

common.callout("Use this page to see how the method works, not as a sentiment detector for real "
               "decisions.", kind="info")

common.terms_expander(["kmeans", "indicator", "embedding", "pca", "centring", "ari", "nmi",
                       "accuracy", "baseline"])

common.page_footer()
