"""Try a comment: place one typed comment in the final K-Means clusters.

Uses ``app/inference.py`` (the same steps as the pipeline, except centring by
video, which a typed comment cannot have). Every result number on this page
is read from ``app/data`` or ``app/artifacts`` through ``common``.

The example comments below are INVENTED for this page. They are not taken
from the collected data or from the report.
"""
from __future__ import annotations

import html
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
@st.cache_resource(show_spinner=False)
def _encoder(model_name: str, max_seq_length: int) -> tuple[inference.Encoder, float]:
    """The sentence-embedding model and how many seconds its first load took."""
    start = time.perf_counter()
    encoder = inference.load_encoder(model_name, max_seq_length)
    return encoder, time.perf_counter() - start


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
    return f'<div style="font-size:1.15rem; line-height:1.9; padding:.4rem 0;">{body}</div>'


def _badge(sentiment: str, cluster: int) -> str:
    color = common.SENTIMENT_COLORS.get(sentiment, common.TEAL)
    # White text is too faint on the light neutral grey, so that badge uses dark text.
    text_color = common.TEXT if sentiment == "neutral" else "white"
    return (f'<div style="display:inline-block; background:{color}; color:{text_color}; border-radius:.5rem; '
            f'padding:.45rem 1rem; font-size:1.25rem; font-weight:600;">'
            f'Cluster {cluster}: {html.escape(sentiment)}</div>')


def _distance_chart(pred: inference.Prediction, names: dict[int, str]) -> alt.Chart:
    rank = {s: i for i, s in enumerate(common.SENTIMENT_ORDER)}
    rows = sorted(pred.distances.items(), key=lambda cd: rank.get(names[cd[0]], len(rank)))
    df = pd.DataFrame(
        [{"cluster": f"Cluster {c} ({names[c]})" + (" - nearest" if c == pred.cluster else ""),
          "sentiment": names[c], "distance": d, "nearest": c == pred.cluster}
         for c, d in rows]
    )
    max_d = float(df["distance"].max()) if len(df) else 1.0
    base = alt.Chart(df).encode(
        y=alt.Y("cluster:N", title=None, sort=list(df["cluster"])),
        x=alt.X("distance:Q", title="Distance to centre (shorter = closer)",
                scale=alt.Scale(domainMin=0, domainMax=max_d * 1.2)),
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
    return (bars + labels).properties(height=150)


# --------------------------------------------------------------------------- #
# Page
# --------------------------------------------------------------------------- #
st.title("Try a comment")

info = common.inference_info()
cfg = common.settings()
names = common.cluster_sentiment("kmeans")
mapping = common.table("sentiment_mapping")
km_map = mapping[mapping["algorithm"] == "kmeans"].set_index("sentiment")
km = common.metric_row("kmeans")
cons = info["consistency"]
share_same = float(cons["share_same_cluster"])

st.write(
    f"Type a comment about {cfg['institute']} in **Amharic or English**, or pick an example. "
    f"The app turns it into numbers the same way as the {common.fmt_int(cons['n_comments'])} comments "
    "of the project, except one step (see note 1 below), and tells you which of the three "
    "**K-Means** clusters it is closest to."
)
common.explain("kmeans")
common.explain("indicator")

st.subheader("Your comment")
st.caption("The examples below were invented for this app. They are not real comments.")
cols = st.columns(2)
for i, (label, text) in enumerate(EXAMPLES):
    cols[i % 2].button(label, key=f"example_{i}", on_click=_use_example, args=(text,),
                       width="stretch")

def _clear_result() -> None:
    st.session_state.pop(RESULT_KEY, None)


st.text_area("Comment (Amharic or English)", key=TEXT_KEY, height=110, on_change=_clear_result,
             placeholder="For example: The new data package is very good, thank you!")
st.button("Analyse", type="primary", on_click=_request_run)

if st.session_state.pop(RUN_KEY, False):
    text = str(st.session_state.get(TEXT_KEY, "")).strip()
    if not text:
        st.session_state.pop(RESULT_KEY, None)
        st.info("Please type a comment first, or click one of the examples.")
    else:
        art = _artifacts()
        res = _resources()
        with st.spinner("Loading the language model (a large file) - only the first time ..."):
            encoder, load_seconds = _encoder(str(info["embedding_model"]), int(info["max_seq_length"]))
        with st.spinner("Analysing ..."):
            start = time.perf_counter()
            pred = inference.predict(text, encoder, res, art)
            elapsed_ms = (time.perf_counter() - start) * 1000
        st.session_state[RESULT_KEY] = {"pred": pred, "ms": elapsed_ms, "load_s": load_seconds,
                                        "text": text}

result = st.session_state.get(RESULT_KEY)
if result is not None and result.get("text") != str(st.session_state.get(TEXT_KEY, "")).strip():
    # The text was changed after the analysis: do not show an old result under new text.
    st.session_state.pop(RESULT_KEY, None)
    result = None
if result is not None:
    pred: inference.Prediction = result["pred"]
    st.subheader("Result")

    lang_name = common.LANGUAGE_LABELS.get(pred.language,
                                           EXTRA_LANGUAGE_LABELS.get(pred.language, pred.language))
    c1, c2 = st.columns(2)
    c1.metric("Detected language", lang_name,
              help="Found by the project's rule-based language detector (letters and common words).")
    c2.metric("Language confidence", common.fmt_pct(pred.language_confidence, 0),
              help="How sure the detector is about the language (0 to 100%).")
    if pred.code_mixed:
        st.caption(f"This comment mixes languages (code-mixed). The detector still picked one "
                   f"language, {lang_name}, and the comment is centred with that language's average.")

    if not pred.supported:
        st.error(pred.reason)
    else:
        st.html(_badge(str(pred.sentiment), int(pred.cluster)))
        st.caption("The cluster was named after its sentiment indicators when the project ran "
                   "(see the Clusters page). The app only says which centre is nearest.")

        st.markdown("**Distance to each cluster centre**")
        common.show_chart(_distance_chart(pred, names))
        st.caption(f"Each comment is a point with {common.fmt_int(info['n_features'])} numbers "
                   f"({common.fmt_int(info['pca_components'])} from the embedding after PCA, plus "
                   f"{common.fmt_int(int(info['n_features']) - int(info['pca_components']))} sentiment-indicator "
                   "counts). The comment goes to the cluster whose centre (average point) is nearest.")

        st.markdown("**Sentiment indicators found**")
        st.html(_highlight(pred))
        st.caption("This is the text after normalisation (the form the word list is matched "
                   "against). Green = counted as positive, red = counted as negative.")
        flipped = [m for m in pred.matches if m.negated]
        for m in flipped:
            st.caption(f"↻ \"{m.word}\" is listed as {m.listed_as}, but a negation next to it "
                       f"(for example \"not\" or an Amharic negative verb) made it count as {m.counted_as}.")
        emoji_bits = []
        if pred.positive_emojis:
            emoji_bits.append("positive emojis: " + " ".join(pred.positive_emojis))
        if pred.negative_emojis:
            emoji_bits.append("negative emojis: " + " ".join(pred.negative_emojis))
        if emoji_bits:
            st.write("; ".join(emoji_bits).capitalize())
        c3, c4 = st.columns(2)
        c3.metric("Positive indicators (words + emojis)", pred.positive_total)
        c4.metric("Negative indicators (words + emojis)", pred.negative_total)
        if pred.positive_total == 0 and pred.negative_total == 0:
            st.caption("No word or emoji from the list was found, so the comment will almost "
                       "always land in the neutral cluster.")

    st.caption(f"This comment took {result['ms']:.0f} ms to analyse.")
    with st.expander("Model loading time"):
        st.write(f"The language model ({info['embedding_model']}) took "
                 f"{result['load_s']:.1f} seconds to load the first time this app server needed it. "
                 "After that it stays in memory, so later comments are fast.")

# --------------------------------------------------------------------------- #
# Reliability and honesty notes (numbers from app/artifacts and app/data)
# --------------------------------------------------------------------------- #
st.subheader("How far can you trust this answer?")

if share_same < 0.90:
    st.warning("The app path agrees with the real clusters for less than 90% of the training "
               "comments, so the result on this page is unreliable.")

st.markdown(
    f"""
**1. The app is almost the same as the pipeline.** In the project, each comment's embedding was
*centred* twice: by its language and by its video. A typed comment has no video, so the app can only
centre it by language. To measure what this costs, all {common.fmt_int(cons['n_comments'])} training
comments were sent through the app's path. **{common.fmt_pct(share_same, 2)}** of them landed in the
same cluster as in the real result, so the missing video step changes the cluster for only
**{common.fmt_pct(1 - share_same, 2)}** of comments (ARI {common.fmt_num(cons['ari'])}).
This check was made for the app; it is not part of the report.
"""
)
common.explain("embedding")
common.explain("centring")
common.explain("ari")

st.markdown(
    f"""
**2. The answer mostly reflects the word list.** The three clusters are almost completely decided by
the sentiment indicators (the listed words and emojis):
- in the positive cluster, **{common.fmt_pct(km_map.loc['positive', 'share_positive_indicators'], 2)}**
  of comments have more positive than negative indicators;
- in the negative cluster, **{common.fmt_pct(km_map.loc['negative', 'share_negative_indicators'], 2)}**
  have more negative than positive indicators;
- in the neutral cluster, **{common.fmt_pct(km_map.loc['neutral', 'share_no_indicator'], 2)}**
  contain no indicator at all.

So if a comment has a listed positive word, it will very likely be called positive, whatever it means.
"""
)

st.markdown(
    """
**3. Known ways it goes wrong** (try the examples above):
- **Sarcasm**: positive words used to complain ("wow, amazing ...") are counted as positive.
- **Complaints in words that are not on the list**: for example a comment saying there is no network
  or that the internet does not work has no listed word, so it lands in the neutral cluster.
- **Mixed sentiment**: praise and criticism in one comment are both counted, and the comment can end
  up in either cluster.
"""
)

st.markdown(
    f"""
**4. Overall agreement with people is weak.** On {common.fmt_int(km['n_labelled'])} comments that
the team labelled by hand, the K-Means clusters gave the right sentiment for
**{common.fmt_pct(km['accuracy_indicator_mapping'])}** of them. Always guessing the most common label
already gives **{common.fmt_pct(km['majority_baseline_accuracy'])}**
(ARI {common.fmt_num(km['ari'])}, NMI {common.fmt_num(km['nmi'])}).
"""
)
common.explain("accuracy")
common.explain("baseline")
common.explain("nmi")

st.info("Use this page to see how the method works, not as a sentiment detector for real decisions.")

common.page_footer()
