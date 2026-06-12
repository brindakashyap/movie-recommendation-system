import gradio as gr
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import MinMaxScaler
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
#  DATASET  (built-in sample; swap with real CSV)
# ─────────────────────────────────────────────
# ── Load MovieLens data ──────────────────────────────
df_movies  = pd.read_csv("ml-latest-small/movies.csv")   # movieId, title, genres
df_ratings = pd.read_csv("ml-latest-small/ratings.csv")  # userId, movieId, rating

# Clean genres (MovieLens uses pipe-separated e.g. "Action|Crime|Drama")
df_movies["genres"] = df_movies["genres"].str.replace("|", " ", regex=False)
df_movies["genres"] = df_movies["genres"].str.replace("(no genres listed)", "", regex=False)

# Keep only movies that have at least 50 ratings (filters obscure titles)
rating_counts = df_ratings.groupby("movieId")["rating"].count()
popular_ids   = rating_counts[rating_counts >= 50].index
df_movies     = df_movies[df_movies["movieId"].isin(popular_ids)].reset_index(drop=True)
df_ratings    = df_ratings[df_ratings["movieId"].isin(popular_ids)]

# Extract year from title e.g. "Toy Story (1995)" → 1995
df_movies["year"] = df_movies["title"].str.extract(r'\((\d{4})\)').astype(float).fillna(2000)
df_movies["title"] = df_movies["title"].str.replace(r'\s*\(\d{4}\)', '', regex=True).str.strip()

# Fix inverted titles: "Godfather, The" → "The Godfather"
def fix_title(title):
    if ", The" in title:
        return "The " + title.replace(", The", "").strip()
    if ", A" in title:
        return "A " + title.replace(", A", "").strip()
    if ", An" in title:
        return "An " + title.replace(", An", "").strip()
    return title

df_movies["title"] = df_movies["title"].apply(fix_title)

# Compute mean rating per movie
mean_ratings  = df_ratings.groupby("movieId")["rating"].mean().rename("rating")
df_movies     = df_movies.join(mean_ratings, on="movieId")

# MovieLens ratings are 0.5–5.0 scale — rescale to 0–10 to match the rest of the app
df_movies["rating"] = (df_movies["rating"] * 2).round(1)

# Add a blank description column (MovieLens has no plot text)
df_movies["description"] = ""

# Rename to match the rest of the app
df = df_movies[["movieId", "title", "genres", "year", "rating", "description"]].copy()

# ─────────────────────────────────────────────
#  FEATURE ENGINEERING
# ─────────────────────────────────────────────

def build_feature_matrix(dataframe):
    """Combine text features + numeric features for similarity."""
    # Text-based TF-IDF on genres + director + description
    dataframe["soup"] = (
        dataframe["genres"].str.replace(" ", "_") + " "
        + dataframe["genres"].str.replace(" ", "_") + " "
        + dataframe["genres"].str.replace(" ", "_") + " "
        + dataframe["description"]
    )
    tfidf = TfidfVectorizer(stop_words="english", max_features=600)
    text_matrix = tfidf.fit_transform(dataframe["soup"]).toarray()

    # Numeric features: year + rating (normalised)
    scaler = MinMaxScaler()
    numeric = scaler.fit_transform(dataframe[["year", "rating"]])

    # Weighted combination — text dominates heavily
    combined = np.hstack([text_matrix * 0.90, numeric * 0.10])
    return combined

feature_matrix = build_feature_matrix(df)
cos_sim = cosine_similarity(feature_matrix, feature_matrix)

title_to_idx = {title.lower(): idx for idx, title in enumerate(df["title"])}

# ─────────────────────────────────────────────
#  COLLABORATIVE FILTER (genre-aware synthetic ratings)
# ─────────────────────────────────────────────

np.random.seed(42)
n_users, n_movies = 300, len(df)
latent_dim = 15

# Extract unique genres and assign each movie a genre vector
all_genre_tags = sorted(set(g for row in df["genres"] for g in row.split()))
genre_matrix = np.array([
    [1 if g in row else 0 for g in all_genre_tags]
    for row in df["genres"]
], dtype=float)

# Each user has a genre preference profile (random weighted sum of genre dims)
user_genre_prefs = np.random.dirichlet(np.ones(len(all_genre_tags)) * 0.5, size=n_users)

# Affinity score: how much user u likes movie m (based on genre overlap)
affinity = user_genre_prefs @ genre_matrix.T  # (n_users, n_movies)
affinity = affinity / (affinity.max(axis=1, keepdims=True) + 1e-9)  # normalise per user

# Build ratings matrix: each user rates their top-20 affinity movies with realistic scores
ratings_matrix = np.zeros((n_users, n_movies))
# ── Real ratings matrix from MovieLens ──────────────────
# Map movieId → positional index in df
movie_id_to_idx = {mid: i for i, mid in enumerate(df["movieId"])}
n_movies = len(df)

user_ids  = df_ratings["userId"].unique()
n_users   = len(user_ids)
user_to_idx = {uid: i for i, uid in enumerate(user_ids)}

ratings_matrix = np.zeros((n_users, n_movies))
for _, row in df_ratings.iterrows():
    u = user_to_idx.get(row["userId"])
    m = movie_id_to_idx.get(row["movieId"])
    if u is not None and m is not None:
        ratings_matrix[u, m] = row["rating"]   # already on 0.5–5 scale; SGD handles it

# Re-scale for SGD stability
ratings_matrix = ratings_matrix * 2  # → 0–10 scale

# Initialise latent factors with higher variance so SGD has more signal to work with
user_factors = np.random.normal(0, 0.5, (n_users, latent_dim))
item_factors = np.random.normal(0, 0.5, (n_movies, latent_dim))

# Matrix factorisation — more iterations, lower regularisation
lr, reg = 0.001, 0.05
for _ in range(20):
    for u in range(n_users):
        rated_mask = ratings_matrix[u] > 0
        if not rated_mask.any():
            continue
        preds = np.dot(user_factors[u], item_factors[rated_mask].T)
        errors = np.clip(ratings_matrix[u][rated_mask] - preds, -5, 5)  # clip exploding gradients
        user_grad = np.dot(errors, item_factors[rated_mask]) - reg * user_factors[u]
        item_factors[rated_mask] += lr * (np.outer(errors, user_factors[u]) - reg * item_factors[rated_mask])
        user_factors[u] += lr * user_grad

# Safety: replace any NaN/Inf that survived with zeros
item_factors = np.nan_to_num(item_factors, nan=0.0, posinf=0.0, neginf=0.0)
user_factors = np.nan_to_num(user_factors, nan=0.0, posinf=0.0, neginf=0.0)

cf_sim = cosine_similarity(item_factors)  # item-item CF similarity

# ─────────────────────────────────────────────
#  HYBRID RECOMMENDER
# ─────────────────────────────────────────────

def recommend(movie_title: str, n: int = 8, mode: str = "Hybrid",
              genre_filter: str = "All", min_rating: float = 0.0):
    """Return top-N recommendations."""
    movie_title = movie_title.strip()
    idx = title_to_idx.get(movie_title.lower())
    if idx is None:
        # Fuzzy-ish fallback: find closest title
        matches = [t for t in df["title"] if movie_title.lower() in t.lower()]
        if matches:
            idx = title_to_idx[matches[0].lower()]
            used_title = matches[0]
        else:
            return None, f"❌ Movie **{movie_title}** not found. Please pick from the dropdown."
    else:
        used_title = df["title"].iloc[idx]

    if mode == "Content-Based":
        scores = cos_sim[idx]
    elif mode == "Collaborative":
        scores = cf_sim[idx]
    else:  # Hybrid
        scores = 0.75 * cos_sim[idx] + 0.25 * cf_sim[idx]

    # Exclude the query movie itself
    sim_scores = list(enumerate(scores))
    sim_scores = [(i, s) for i, s in sim_scores if i != idx]

    # Genre filter
    if genre_filter != "All":
        sim_scores = [
            (i, s) for i, s in sim_scores
            if genre_filter.lower() in df["genres"].iloc[i].lower()
        ]

    # Rating filter
    sim_scores = [
        (i, s) for i, s in sim_scores
        if df["rating"].iloc[i] >= min_rating
    ]

    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)[:n]

    results = []
    for i, score in sim_scores:
        row = df.iloc[i]
        results.append({
            "🎬 Title": row["title"],
            "🎭 Genres": row["genres"] if row["genres"].strip() else "Unknown",
            "📅 Year": int(row["year"]) if pd.notna(row["year"]) else "N/A",
            "⭐ Rating": round(float(row["rating"]), 1) if pd.notna(row["rating"]) else "N/A",
            "🔗 Match %": f"{score * 100:.1f}%",
        })

    rdf = pd.DataFrame(results)
    return rdf, f"✅ Showing recommendations based on **{used_title}** ({mode} mode)"


def get_movie_info(title):
    if not title:
        return ""
    try:
        row = df[df["title"] == title]
        if row.empty:
            return ""
        r = row.iloc[0]
        year = int(r["year"]) if pd.notna(r["year"]) else "N/A"
        rating = round(float(r["rating"]), 1) if pd.notna(r["rating"]) else "N/A"
        genres = r["genres"] if r["genres"].strip() else "Unknown"
        return (
            f"**{r['title']}** ({year})\n\n"
            f"🎭 **Genres:** {genres}\n\n"
            f"⭐ **IMDb Rating:** {rating}/10\n\n"
        )
    except Exception as e:
        return f"Could not load details: {e}"


# ─────────────────────────────────────────────
#  GRADIO UI
# ─────────────────────────────────────────────

ALL_GENRES = sorted(set(
    g for genres in df["genres"] for g in genres.split()
    if g and g != "(no"  # skip malformed tokens
))

CUSTOM_CSS = """
body { font-family: 'Inter', sans-serif; }
.gradio-container { max-width: 1100px !important; margin: auto; }
#title-banner {
    background: linear-gradient(135deg, #0f0c29, #302b63, #24243e);
    border-radius: 16px;
    padding: 32px 40px;
    margin-bottom: 24px;
    text-align: center;
    color: white;
}
#title-banner h1 { font-size: 2.4rem; font-weight: 800; margin: 0 0 8px; letter-spacing: -1px; }
#title-banner p  { font-size: 1rem; opacity: 0.75; margin: 0; }
.movie-card {
    background: #1a1a2e;
    border: 1px solid #2a2a4a;
    border-radius: 12px;
    padding: 20px;
    color: #e0e0e0;
}
.recommend-btn { background: #7c3aed !important; border: none !important; }
.recommend-btn:hover { background: #6d28d9 !important; }
"""

with gr.Blocks(css=CUSTOM_CSS, title="🎬 CineMatch – Movie Recommender") as demo:

    gr.HTML("""
    <div id="title-banner">
        <h1>🎬 CineMatch</h1>
        <p>ML-powered movie recommendations · Content-Based · Collaborative Filtering · Hybrid</p>
    </div>
    """)

    with gr.Row():
        with gr.Column(scale=2):
            movie_input = gr.Dropdown(
                choices=sorted(df["title"].tolist()),
                label="Select a Movie You Liked",
                info="Start typing to search",
                interactive=True,
            )
            movie_info = gr.Markdown(label="Movie Info", value="*Select a movie to see details*")

        with gr.Column(scale=1):
            mode = gr.Radio(
                ["Hybrid", "Content-Based", "Collaborative"],
                value="Hybrid",
                label="Recommendation Mode",
                info="Hybrid blends both ML approaches",
            )
            n_recs = gr.Slider(3, 15, value=8, step=1, label="Number of Recommendations")
            genre_filter = gr.Dropdown(
                ["All"] + ALL_GENRES,
                value="All",
                label="Filter by Genre (optional)",
            )
            min_rating = gr.Slider(0, 10, value=6.0, step=0.5, label="Minimum IMDb Rating")

    recommend_btn = gr.Button("🔍 Get Recommendations", variant="primary", elem_classes="recommend-btn")
    status_msg = gr.Markdown()
    output_table = gr.DataFrame(
        label="Your Recommendations",
        wrap=True,
        interactive=False,
    )

    # ── event handlers ──────────────────────────────
    movie_input.change(fn=get_movie_info, inputs=movie_input, outputs=movie_info)

    recommend_btn.click(
        fn=recommend,
        inputs=[movie_input, n_recs, mode, genre_filter, min_rating],
        outputs=[output_table, status_msg],
    )

    gr.Markdown("""
    ---
    ### How It Works
    | Mode | Algorithm | Best For |
    |---|---|---|
    | **Content-Based** | TF-IDF on genres, director & description + cosine similarity | "More like this exact movie" |
    | **Collaborative** | Matrix Factorisation (SGD) on synthetic user ratings | "People who liked X also liked..." |
    | **Hybrid** | Weighted blend (60% content + 40% CF) | Best overall quality |
    
    > Built with `scikit-learn`, `numpy`, `pandas` · Deployed on `gradio`
    """)

if __name__ == "__main__":
    demo.launch(share=True)