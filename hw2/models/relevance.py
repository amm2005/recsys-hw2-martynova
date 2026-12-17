import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer

from .features import rowwise_dot

REL_FEATS = ["als_cos", "pop_src", "pop_cand", "pop_ratio", "len_src", "len_cand"]


def build_tfidf(texts, max_features):
    vec = TfidfVectorizer(max_features=max_features, sublinear_tf=True, min_df=3)
    return vec.fit_transform(texts)


def tfidf_cos(tfidf, src, cand, chunk=100000):
    out = np.empty(len(src), dtype=np.float32)
    for i in range(0, len(src), chunk):
        a = tfidf[src[i:i + chunk]]
        b = tfidf[cand[i:i + chunk]]
        out[i:i + chunk] = np.asarray(a.multiply(b).sum(axis=1)).ravel()
    return out


def sample_rel_pairs(i2i_idx, n_src, n_neg, seed):
    rng = np.random.default_rng(seed)
    n, k = i2i_idx.shape
    src = rng.choice(n, n_src, replace=False)
    list_src = np.repeat(src, k)
    list_cand = i2i_idx[src].ravel()
    neg_src = np.repeat(src, n_neg)
    neg_cand = rng.integers(0, n, len(neg_src))
    keep = neg_src != neg_cand
    pairs = pd.DataFrame({
        "src": np.concatenate([list_src, neg_src[keep]]),
        "cand": np.concatenate([list_cand, neg_cand[keep]]),
        "in_list": np.concatenate([np.ones(len(list_src), bool), np.zeros(keep.sum(), bool)]),
    })
    return pairs


def label_pairs(src, cand, emb, tfidf, emb_t, tfidf_t):
    e = rowwise_dot(emb, src, cand)
    t = tfidf_cos(tfidf, src, cand)
    return pd.DataFrame({
        "emb_cos": e,
        "tfidf_cos": t,
        "label": ((e >= emb_t) & (t >= tfidf_t)).astype(int),
    })


def split_by_source(pairs, frac, seed):
    rng = np.random.default_rng(seed)
    srcs = pairs["src"].unique()
    val_src = rng.choice(srcs, int(frac * len(srcs)), replace=False)
    return pairs["src"].isin(val_src).to_numpy()


def train_relevance(x, y, seed):
    model = HistGradientBoostingClassifier(
        max_depth=6,
        learning_rate=0.05,
        max_iter=300,
        class_weight="balanced",
        random_state=seed,
    )
    model.fit(x[REL_FEATS], y)
    return model


def predict_relevance(model, x):
    return model.predict_proba(x[REL_FEATS])[:, 1]