import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from .features import pair_features

ATTR_FEATS = [
    "als_cos", "cont_cos", "pop_src", "pop_cand", "pop_ratio",
    "len_src", "len_cand", "i2i_rank", "i2i_score", "user_len",
]


def attach_labels(pairs, rated, n_items):
    keys = rated["user_idx"].to_numpy().astype(np.int64) * n_items + rated["item_idx"].to_numpy().astype(np.int64)
    order = np.argsort(keys)
    keys = keys[order]
    labels = rated["rating"].to_numpy()[order]
    pair_keys = pairs["user"].to_numpy().astype(np.int64) * n_items + pairs["cand"].to_numpy().astype(np.int64)
    pos = np.searchsorted(keys, pair_keys)
    pos[pos >= len(keys)] = len(keys) - 1
    found = keys[pos] == pair_keys
    out = pairs[found].copy()
    out["label"] = labels[pos[found]]
    return out


def attr_features(pairs, als_vecs, emb, pop, text_len, user_len):
    f = pair_features(pairs["src"].to_numpy(), pairs["cand"].to_numpy(), als_vecs, emb, pop, text_len)
    f["user_len"] = user_len[pairs["user"].to_numpy()]
    f.index = pairs.index
    return f


def train_attractiveness(x, y, seed):
    model = HistGradientBoostingClassifier(
        max_depth=6,
        learning_rate=0.05,
        max_iter=300,
        random_state=seed,
    )
    model.fit(x[ATTR_FEATS], y)
    return model


def predict_attractiveness(model, x):
    return model.predict_proba(x[ATTR_FEATS])[:, 1]