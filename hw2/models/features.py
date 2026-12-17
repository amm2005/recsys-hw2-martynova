import numpy as np
import pandas as pd


def normalize(x):
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-12)


def rowwise_dot(vecs, src, cand, chunk=200000):
    out = np.empty(len(src), dtype=np.float32)
    for i in range(0, len(src), chunk):
        s = src[i:i + chunk]
        c = cand[i:i + chunk]
        out[i:i + chunk] = np.einsum("ij,ij->i", vecs[s], vecs[c])
    return out


def pair_features(src, cand, als_vecs, emb, pop, text_len):
    return pd.DataFrame({
        "als_cos": rowwise_dot(als_vecs, src, cand),
        "cont_cos": rowwise_dot(emb, src, cand),
        "pop_src": pop[src],
        "pop_cand": pop[cand],
        "pop_ratio": pop[cand] / (pop[src] + 1.0),
        "len_src": text_len[src],
        "len_cand": text_len[cand],
    })