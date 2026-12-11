"""Explained movie recommendations: pick a movie, get 10 similar ones and the tags that link them.

Runs on small precomputed files in app/data/ (written by the notebook). It never loads the 20M ratings.
"""
from html import escape
from pathlib import Path

import pandas as pd
import streamlit as st

DATA = Path(__file__).parent / "data"
REPO = "https://github.com/BelalAhmed55/movie-recommender-explained"
METHODS = {
    "item_cf": ("People who rated it (item-based)",
                "Movies that the same users rated in the same way (adjusted cosine similarity on 16M ratings)."),
    "mf": ("Hidden taste factors (matrix factorization)",
           "Movies whose learned taste vectors are closest (matrix factorization trained on the ratings)."),
    "tags": ("Tags only (content)",
             "Movies with the most similar Tag Genome profile. Uses no ratings at all."),
}

st.set_page_config(page_title="Explained movie recommendations", page_icon="🎬", layout="centered")


@st.cache_data
def load():
    movies = pd.read_parquet(DATA / "movies.parquet")
    recs = pd.read_parquet(DATA / "recommendations.parquet")
    tags = pd.read_csv(DATA / "tags.csv").set_index("tagId")["tag"].to_dict()
    return movies, recs, tags


movies, recs, tags = load()
info = movies.set_index("movieId")
options = movies.sort_values("n_ratings", ascending=False)["movieId"].tolist()   # most-rated first

st.title("🎬 Explained movie recommendations")
st.write(
    "Pick a movie you like. You get 10 similar movies, and for each one the **tags it shares** with your movie, "
    "taken from the MovieLens Tag Genome. Built on MovieLens 20M (20 million ratings, 1995-2015)."
)

default = options.index(1) if 1 in options else 0   # Toy Story
picked = st.selectbox(
    f"Movie (type to search, {len(options):,} movies)", options, index=default,
    format_func=lambda m: info.at[m, "title"],
)
method = st.radio("Recommend by", list(METHODS), format_func=lambda m: METHODS[m][0], horizontal=False)
st.caption(METHODS[method][1])

p = info.loc[picked]
st.markdown(
    f"**{escape(p['title'])}** · {escape(p['genres'].replace('|', ', '))} · "
    f"{int(p['n_ratings']):,} ratings · average {p['avg_rating']:.2f} / 5"
)

CHIP = ("display:inline-block;padding:2px 10px;margin:2px 4px 2px 0;border-radius:12px;"
        "background:#E8EEF7;color:#1F3A5F;font-size:0.85rem;")
rows = recs[(recs["movieId"] == picked) & (recs["method"] == method)].sort_values("rank")
st.subheader("Because you picked it")
for r in rows.itertuples():
    m = info.loc[r.recId]
    why = [tags[t] for t in (r.tag1, r.tag2, r.tag3) if t > 0]
    chips = "".join(f'<span style="{CHIP}">{escape(t)}</span>' for t in why) or \
        '<span style="color:gray;font-size:0.85rem;">no strong shared tags</span>'
    with st.container(border=True):
        st.markdown(
            f"**{r.rank}. {escape(m['title'])}**  \n"
            f"<span style='color:gray;font-size:0.85rem;'>{escape(m['genres'].replace('|', ', '))} · "
            f"{int(m['n_ratings']):,} ratings · avg {m['avg_rating']:.2f} · similarity {r.similarity:.2f}</span><br>"
            f"<span style='font-size:0.85rem;'>Shared tags:</span> {chips}",
            unsafe_allow_html=True,
        )

with st.expander("How does this work?"):
    st.markdown(
        "- **Ratings:** MovieLens 20M (GroupLens), 80% of the ratings used for training.\n"
        "- **Item-based:** cosine similarity between movies after removing each user's average rating.\n"
        "- **Matrix factorization:** each movie gets a vector of hidden factors learned from the ratings; "
        "similar vectors mean similar audiences.\n"
        "- **Shared tags:** a tag is shown when both movies have Tag Genome relevance >= 0.5; tags common to "
        "almost every movie are pushed down.\n"
        "- Only movies with at least 50 training ratings and genome tags are included. Rating counts and averages "
        "shown here are from the training ratings (80% of the data).\n\n"
        f"Code, notebook and results: [{REPO.split('github.com/')[1]}]({REPO})"
    )
