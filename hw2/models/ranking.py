from itertools import islice

import numpy as np
import pandas as pd


def sample_sources(hist_items, max_src, seed):
    rng = np.random.default_rng(seed)
    sources = {}
    for u in sorted(hist_items):
        s = np.asarray(hist_items[u])
        sources[u] = rng.choice(s, max_src, replace=False) if len(s) > max_src else s
    return sources


def collect_pairs(sources, i2i_idx, i2i_score):
    k = i2i_idx.shape[1]
    user, src, cand, rank, score = [], [], [], [], []
    for u in sorted(sources):
        s = sources[u]
        user.append(np.full(len(s) * k, u, dtype=np.int32))
        src.append(np.repeat(s, k).astype(np.int32))
        cand.append(i2i_idx[s].ravel())
        rank.append(np.tile(np.arange(k, dtype=np.int16), len(s)))
        score.append(i2i_score[s].ravel())
    return pd.DataFrame({
        "user": np.concatenate(user),
        "src": np.concatenate(src),
        "cand": np.concatenate(cand),
        "i2i_rank": np.concatenate(rank),
        "i2i_score": np.concatenate(score),
    })


def drop_seen(pairs, seen_keys, n_items):
    keys = pairs["user"].to_numpy().astype(np.int64) * n_items + pairs["cand"].to_numpy().astype(np.int64)
    return pairs[~np.isin(keys, seen_keys)]


def top_candidates(pairs, score_col, k):
    agg = pairs.groupby(["user", "cand"], as_index=False)[score_col].max()
    agg = agg.sort_values(["user", score_col], ascending=[True, False])
    agg = agg.groupby("user").head(k)
    return {u: g["cand"].to_numpy() for u, g in agg.groupby("user")}


def to_item_ids(recs, catalog):
    return {u: catalog[idx] for u, idx in recs.items()}


def popularity_recs(users, popular_items, seen, k=10):
    recs = {}
    for u in users:
        s = seen[u]
        recs[u] = list(islice((it for it in popular_items if it not in s), k))
    return recs