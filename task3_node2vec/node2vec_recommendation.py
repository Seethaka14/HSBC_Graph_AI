
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
 
import random
import time
from collections import defaultdict
import pandas as pd
from gensim.models import Word2Vec

RAW_DIR = "data/MovieLens"
os.makedirs(RAW_DIR, exist_ok=True)
BASE_URL = "https://raw.githubusercontent.com/khanhnamle1994/movielens/master"
FILES = {"ratings.csv": f"{BASE_URL}/ratings.csv", "movies.csv": f"{BASE_URL}/movies.csv"}
 
for filename, url in FILES.items():
    path = os.path.join(RAW_DIR, filename)
    if not os.path.exists(path):
        print(f"Downloading {filename} ...")
        import urllib.request
        urllib.request.urlretrieve(url, path)
print("Data files ready.")
 
ratings = pd.read_csv(os.path.join(RAW_DIR, "ratings.csv"), sep="\t")
movies = pd.read_csv(os.path.join(RAW_DIR, "movies.csv"), sep="\t", encoding="latin-1")
 
ratings = ratings[ratings.rating >= 4]
print("Users:", ratings.user_emb_id.nunique())
print("Movies:", ratings.movie_emb_id.nunique())
print("Positive interactions (edges):", len(ratings))

ITEM_OFFSET = ratings.user_emb_id.max() + 1
emb_to_movieid = dict(zip(ratings.movie_emb_id, ratings.movie_id))
movieid_to_title = dict(zip(movies.movie_id, movies.title))
adjacency = defaultdict(list)
for user, movie in zip(ratings.user_emb_id, ratings.movie_emb_id):
    item_node = ITEM_OFFSET + movie
    adjacency[user].append(item_node)   
    adjacency[item_node].append(user)   
adjacency_sets = {node: set(neighbors) for node, neighbors in adjacency.items()}
all_nodes = list(adjacency.keys())
print("Total graph nodes (users + movies):", len(all_nodes))

# Precompute 2-hop neighborhood map for the bipartite graph to identify structural similarity across user-item layers
two_hop_neighborhoods = {}
for node in all_nodes:
    two_hop = set()
    for neighbor in adjacency[node]:
        two_hop.update(adjacency[neighbor])
    two_hop.discard(node)
    two_hop_neighborhoods[node] = two_hop

def node2vec_walk(start, walk_length, p, q):
    walk = [start]
    while len(walk) < walk_length:
        current = walk[-1]
        neighbors = adjacency[current]
        if not neighbors:
            break
        if len(walk) == 1:
            walk.append(random.choice(neighbors))
            continue
        previous = walk[-2]
        previous_two_hop = two_hop_neighborhoods[previous]
        weights = [
            1.0 / p if nb == previous
            else 1.0 if nb in previous_two_hop
            else 1.0 / q
            for nb in neighbors
        ]
        next_node = random.choices(neighbors, weights=weights, k=1)[0]
        walk.append(next_node)
    return walk
print("\nGenerating random walks (this takes ~1-2 minutes)...")
random.seed(42)
t0 = time.time()
WALKS_PER_NODE = 5
WALK_LENGTH = 20
STRATEGIES = {
    "local":       {"p": 0.5, "q": 2.0},
    "exploratory": {"p": 2.0, "q": 0.5},
}
 
walks_by_strategy = {}
for name, params in STRATEGIES.items():
    t_strategy = time.time()
    walks = []
    for node in all_nodes:
        for _ in range(WALKS_PER_NODE):
            walk = node2vec_walk(node, WALK_LENGTH, params["p"], params["q"])
            walks.append([str(n) for n in walk])
    walks_by_strategy[name] = walks
    print(f"  [{name}] p={params['p']}, q={params['q']} -> "
          f"{len(walks)} walks in {time.time() - t_strategy:.1f}s")
print(f"All walks generated in {time.time() - t0:.1f}s")
print("\nTraining Word2Vec on the walks (one model per strategy)...")
t0 = time.time()
models = {}
for name, walks in walks_by_strategy.items():
    t_train = time.time()
    models[name] = Word2Vec(
        sentences=walks,
        vector_size=64,
        window=5,
        min_count=0,
        sg=1,          
        workers=4,
        epochs=5,
        seed=42,
    )
    print(f"  [{name}] trained in {time.time() - t_train:.1f}s "
          f"({len(models[name].wv)} node embeddings)")
print(f"All training done in {time.time() - t0:.1f}s")

import numpy as np
MIN_POPULARITY = 20
popularity = ratings.movie_emb_id.value_counts().to_dict()
def recommend_movies(model, user_emb_id, top_n=5):
    item_nodes = [
        n for n in model.wv.index_to_key
        if int(n) >= ITEM_OFFSET and popularity.get(int(n) - ITEM_OFFSET, 0) >= MIN_POPULARITY
    ]
    item_vectors = np.array([model.wv[n] for n in item_nodes])
    item_vectors_normalized = item_vectors / np.linalg.norm(item_vectors, axis=1, keepdims=True)
 
    user_vector = model.wv[str(user_emb_id)]
    user_vector_normalized = user_vector / np.linalg.norm(user_vector)

    similarities = item_vectors_normalized @ user_vector_normalized
    top_indices = np.argsort(-similarities)[:top_n]
    recommendations = []
    for idx in top_indices:
        movie_emb_id = int(item_nodes[idx]) - ITEM_OFFSET
        title = movieid_to_title.get(emb_to_movieid.get(movie_emb_id), "Unknown")
        recommendations.append((title, similarities[idx]))
    return recommendations
sample_user = sorted(u for u in all_nodes if u < ITEM_OFFSET)[0]
print(f"\nMovies user {sample_user} actually liked (sample):")
liked_titles = ratings[ratings.user_emb_id == sample_user].movie_id.tolist()[:5]
for movie_id in liked_titles:
    print(f"  {movieid_to_title.get(movie_id, 'Unknown')}")
for name in STRATEGIES:
    p, q = STRATEGIES[name]["p"], STRATEGIES[name]["q"]
    print(f"\n[{name.upper()} strategy | p={p}, q={q}] "
          f"Recommendations for user {sample_user}:")
    for title, score in recommend_movies(models[name], sample_user, top_n=5):
        print(f"  {title}  (cosine similarity: {score:.4f})")
local_titles = {t for t, _ in recommend_movies(models["local"], sample_user, top_n=5)}
exploratory_titles = {t for t, _ in recommend_movies(models["exploratory"], sample_user, top_n=5)}
overlap = local_titles & exploratory_titles
print(f"\nOverlap between the two strategies' top-5 lists: {len(overlap)} movie(s) in common.")
print("A low overlap confirms the walk strategy genuinely changes what the embeddings capture, not just adding random noise.")
 