# Movie Recommender that explains itself (MovieLens 20M)

### 🎬 [Try it live: movie-recommender-explained.streamlit.app](https://movie-recommender-explained.streamlit.app/)
Pick any of 9,637 movies and get 10 recommendations, each with the tags it shares with your pick.
(Free hosting: if nobody has opened the app for a while, it sleeps. Click the wake-up button and give it about a minute.)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/BelalAhmed55/movie-recommender-explained/blob/main/notebooks/explained_movie_recommender.ipynb)

**The problem.** Most recommenders say "you liked Toy Story, watch Monsters, Inc." and give no reason.
Here, every recommendation also comes with **the tags that link it to the movie you picked** (e.g. *pixar animation, toys*),
and I measure how well those links hold up.

## Data
[Kaggle: MovieLens 20M (grouplens/movielens-20m-dataset)](https://www.kaggle.com/datasets/grouplens/movielens-20m-dataset), by GroupLens.
20,000,263 ratings (0.5 to 5 stars) from 138,493 users on 27,278 movies, 1995 to 2015. It also has 465,564 user tags,
genres per movie, and the **Tag Genome** (`genome_scores`): a relevance score from 0 to 1 for each of 10,381 movies on each of 1,128 tags.
There is no information about the users themselves.
The notebook downloads the data itself. No data is stored in this repo.

All 20M ratings are used (no sampling). With `int32`/`float32` dtypes they take about 400 MB, and the large
user x movie matrix is kept as a `scipy` sparse matrix, so the notebook fits in free Colab RAM.

## Method
- Checked the files against the description (row counts, users, movies, years, rating values, no duplicates).
- **Random 80/20 split** of the ratings, `random_state=42`: 16,000,211 training and 3,999,029 test ratings.
- **Baselines:** global mean, and user + movie bias.
- **Item-based recommender (cosine similarity).** Each movie is a vector of the ratings it received. Compared plain cosine with
  **adjusted cosine** (each user's average rating is subtracted first). Top 50 neighbours are kept for the 9,903 movies with
  at least 50 training ratings (99.1% of training ratings). Ratings are predicted from the user's ratings of those neighbours.
- **Matrix factorization** (biased, trained with SGD, written in `numba`, no heavy libraries). Factor count, regularisation and
  epochs were chosen on a validation split taken from the training data, not on the test set.
- **Top-10 evaluation** on 5,000 random test users: Precision@10 and Recall@10 against the movies they rated 4 or more in test.
- **Explanations** from the Tag Genome: a tag explains a pair when both movies have relevance >= 0.5. Tags are ranked by
  `min(relevance A, relevance B) - the tag's average relevance`, so broad tags like "great movie" or "imdb top 250" drop down
  and specific ones like "pixar animation" or "cyberpunk" come first.

## Results (test set)

**Rating prediction (3,999,029 test ratings)**

| Model | Test RMSE |
|---|---|
| Global mean | 1.0523 |
| User + movie bias | 0.8579 |
| Item-based kNN, adjusted cosine (k = 30 neighbours) | 0.8249 |
| **Matrix factorization** (64 factors) | **0.7795** |

**Top-10 lists (5,000 test users)**

| Method | Precision@10 | Recall@10 | Catalog coverage | Median ratings of recommended movies |
|---|---|---|---|---|
| Most popular | 0.113 | 0.102 | 0.7% | 41,693 |
| **Item-based (adjusted cosine)** | **0.156** | **0.134** | 14.2% | 23,895 |
| Matrix factorization | 0.054 | 0.042 | 21.1% | 3,229 |

![Model comparison](reports/figures/model_comparison.png)

- **The best RMSE did not give the best lists.** Matrix factorization predicts ratings best, but its top-10 lists score lowest,
  below "most popular". Its highest predicted ratings go to niche movies with a small, enthusiastic audience
  (median 3,229 ratings vs 23,895 for the item-based lists), and few test users have rated those.
- The item-based model gives the best top-10 lists: Precision@10 is 38% higher than the popularity list, and it covers
  about 19 times more of the catalog.

**Sanity check: neighbours of Toy Story (1995)**

| Method | Toy Story 2 | Monsters, Inc. | A Bug's Life |
|---|---|---|---|
| Plain cosine | #5 | #32 | #38 |
| Adjusted cosine | **#1** | **#2** | #12 |
| Matrix factorization (cosine of movie factors) | **#1** | **#2** | **#3** |

Plain cosine is pulled towards movies almost everyone rated (Star Wars, Independence Day). Adjusted cosine fixes most of that,
but A Bug's Life lands at #12, just outside the top 10. Matrix factorization puts all three in the top 3.

**Do the explanations hold up?** For each of the 9,637 movies in the app, I counted the strong tags (both >= 0.5) shared
with each of its top-10 recommendations, and compared against 100,000 random pairs:

| Recommendations from | Median shared strong tags | >= 5 shared | >= 10 shared |
|---|---|---|---|
| Item-based (adjusted cosine) | 11 | 76.2% | 54.4% |
| Matrix factorization | 11 | 77.8% | 53.8% |
| Tag genome only (content) | 20 | 94.9% | 82.6% |
| Random pairs (reference) | 4 | 43.7% | 18.6% |

![Shared tags](reports/figures/explainability.png)

The rating-based models never see a tag, yet their recommendations share almost **3x as many strong tags** as random pairs.
Ratings alone find movies that are similar in content, and that is what makes the tag explanations meaningful.
(Counting pairs with *at least one* shared tag says nothing here: 99.9% of random pairs have one too.)

Example, from the notebook (item-based, picked *The Matrix*):

| Recommended | Shared tags |
|---|---|
| Fight Club (1999) | philosophical, philosophy, fighting |
| Star Wars: Episode V (1980) | trilogy, scifi, futuristic |
| Memento (2000) | carrie-anne moss, confusing, philosophy |

## Demo app
**Live:** https://movie-recommender-explained.streamlit.app/ (Streamlit Community Cloud, deployed from this repo).

`app/streamlit_app.py`: pick a movie, choose one of three methods (item-based, matrix factorization, tags only), and get
10 recommendations with their shared tags. It loads only 3.7 MB of precomputed files in `app/data/` (written by the notebook),
never the 20M ratings.

![The app: Toy Story with the item-based model (left) and The Matrix with tags only (right)](reports/figures/app_screenshot.png)
*Left: Toy Story, item-based model. Right: The Matrix, tags only.*

## Limits
- **Random split.** Test ratings come from the whole 1995-2015 period, so the models partly use later ratings to predict earlier
  ones. A time-based split would give lower, more realistic scores.
- **Top-10 metrics are pessimistic.** A recommended movie the user never rated counts as a miss. They were measured on a
  sample of 5,000 test users.
- Movies with fewer than 50 training ratings, or without Tag Genome scores, are never recommended (mostly obscure or very recent titles).
- **Explanations describe, they don't prove cause.** The rating models do not use tags; the tags show what two movies have in common.
- The matrix factorization grid was small (3 settings, up to 30 epochs). The two settings with stronger regularisation were still
  improving at epoch 30, so more tuning could lower RMSE further.
- Two genome tag names containing profanity are masked in the app.

## How to run
**Colab (recommended):** click the badge above, then *Runtime > Run all*. No GPU needed. A full run took 10 to 12 minutes on a 4-core machine; free Colab (2 cores) will be somewhat slower.

**Locally:**
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt jupyter
jupyter notebook notebooks/explained_movie_recommender.ipynb
```
If you already have the MovieLens 20M CSV files, set `MOVIELENS_DIR=/path/to/folder` to skip the download.

**Demo app locally:**
```bash
pip install -r app/requirements.txt
streamlit run app/streamlit_app.py
```

## Repo layout
```
notebooks/explained_movie_recommender.ipynb   the full analysis, with outputs
app/streamlit_app.py                          the demo app
app/data/                                     small files the app reads (written by the notebook)
reports/figures/                              charts saved by the notebook
reports/metrics.json                          every number in this README, written by the notebook
```
