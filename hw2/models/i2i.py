from pathlib import Path

import numpy as np
from implicit.als import AlternatingLeastSquares
from scipy.sparse import csr_matrix
from sentence_transformers import SentenceTransformer


def build_interaction_matrix(history_df, n_users, n_items):
    rows = history_df["user_idx"].to_numpy()
    cols = history_df["item_idx"].to_numpy().astype(int)
    data = np.ones(len(history_df), dtype=np.float32)
    return csr_matrix((data, (rows, cols)), shape=(n_users, n_items))


def fit_als(matrix, factors, regularization, iterations, seed):
    model = AlternatingLeastSquares(
        factors=factors,
        regularization=regularization,
        iterations=iterations,
        random_state=seed,
        use_gpu=False,
    )
    model.fit(matrix)
    return np.asarray(model.item_factors)


def encode_texts(texts, model_name, batch_size, max_seq_length, cache_path):
    cache_path = Path(cache_path)
    if cache_path.exists():
        return np.load(cache_path)
    model = SentenceTransformer(model_name)
    model.max_seq_length = max_seq_length
    emb = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )
    np.save(cache_path, emb)
    return emb


def build_i2i(als_vecs, emb, k, w_als=0.5, w_cont=0.5, chunk=512):
    n = len(als_vecs)
    idx = np.empty((n, k), dtype=np.int32)
    score = np.empty((n, k), dtype=np.float32)
    for start in range(0, n, chunk):
        end = min(start + chunk, n)
        sims = w_als * (als_vecs[start:end] @ als_vecs.T) + w_cont * (emb[start:end] @ emb.T)
        sims[np.arange(end - start), np.arange(start, end)] = -np.inf
        top = np.argpartition(-sims, k, axis=1)[:, :k]
        top_sims = np.take_along_axis(sims, top, axis=1)
        order = np.argsort(-top_sims, axis=1)
        idx[start:end] = np.take_along_axis(top, order, axis=1)
        score[start:end] = np.take_along_axis(top_sims, order, axis=1)
    return idx, score