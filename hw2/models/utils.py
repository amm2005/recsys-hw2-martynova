import ast
import random
from collections import Counter

import numpy as np
import pandas as pd


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)


def parse_dict(s):
    if pd.isna(s) or s == "":
        return {}
    return ast.literal_eval(s)


def load_ratings(path):
    df = pd.read_csv(path)
    train = dict(zip(df["userId"], df["trainRatings"].map(parse_dict)))
    test = dict(zip(df["userId"], df["testRatings"].map(parse_dict)))
    return train, test


def load_meta(path, max_chars=1000):
    meta = pd.read_csv(path)
    meta = meta.drop(columns=[c for c in meta.columns if c.startswith("Unnamed")])
    meta = meta.rename(columns={"itemId": "item_id"})
    meta["item_id"] = meta["item_id"].astype(str)
    content = meta["content"].fillna("").str.slice(0, max_chars)
    meta["text"] = (meta["title"].fillna("") + ". " + content).str.strip()
    return meta


def dataset_stats(train, test):
    rating_train, rating_test, pop = Counter(), Counter(), Counter()
    items = set()
    for d in train.values():
        rating_train.update(d.values())
        pop.update(k for k, v in d.items() if v == 1)
        items.update(d.keys())
    for d in test.values():
        rating_test.update(d.values())
        items.update(d.keys())
    return {
        "n_users": len(train),
        "n_items": len(items),
        "n_train": sum(rating_train.values()),
        "n_test": sum(rating_test.values()),
        "rating_train": rating_train,
        "rating_test": rating_test,
        "pop": pop,
        "len_train": np.array([len(d) for d in train.values()]),
        "pos_train": np.array([sum(v == 1 for v in d.values()) for d in train.values()]),
        "len_test": np.array([len(d) for d in test.values()]),
    }


def select_users(train, test, min_train_pos, min_test_pos, max_users, seed):
    users = np.array(sorted(train))
    train_pos = np.array([sum(v == 1 for v in train[u].values()) for u in users])
    test_pos = np.array([sum(v == 1 for v in test[u].values()) for u in users])
    kept = users[(train_pos >= min_train_pos) & (test_pos >= min_test_pos)]
    n_rules = len(kept)
    if max_users is not None and len(kept) > max_users:
        rng = np.random.default_rng(seed)
        kept = np.sort(rng.choice(kept, max_users, replace=False))
    return kept, n_rules


def ratings_to_df(ratings, users):
    user_col, item_col, rating_col = [], [], []
    for u in users:
        d = ratings[u]
        user_col.extend([u] * len(d))
        item_col.extend(d.keys())
        rating_col.extend(d.values())
    df = pd.DataFrame({"user_id": user_col, "item_id": item_col, "rating": rating_col})
    df["user_id"] = df["user_id"].astype(np.int64)
    df["item_id"] = df["item_id"].astype(str)
    return df


def split_train(df, seed, hist_frac=0.70, attr_train_frac=0.15):
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    g = df.groupby(["user_id", "rating"])
    frac = g.cumcount() / g["item_id"].transform("size")
    pos_split = np.where(
        frac < hist_frac,
        "history",
        np.where(frac < hist_frac + attr_train_frac, "attr_train", "attr_val"),
    )
    neg_split = np.where(frac < 0.5, "attr_train", "attr_val")
    df["split"] = np.where(df["rating"] == 1, pos_split, neg_split)
    return df.sort_values(["user_id"], kind="stable").reset_index(drop=True)


def user_metrics(ranked, targets, k=10):
    top = list(ranked[:k])
    hits = np.array([x in targets for x in top], dtype=float)
    disc = 1.0 / np.log2(np.arange(2, len(top) + 2))
    idcg = (1.0 / np.log2(np.arange(2, min(len(targets), k) + 2))).sum()
    return (hits * disc).sum() / idcg, hits.sum() / len(targets)


def evaluate_recs(recs, targets, users, k=10):
    ndcg, recall = [], []
    for u in users:
        n, r = user_metrics(recs.get(u, []), targets[u], k)
        ndcg.append(n)
        recall.append(r)
    return float(np.mean(ndcg)), float(np.mean(recall))


def group_ndcg(df, group_cols, score_col, label_col, k=10, seed=0):
    d = df[group_cols + [score_col, label_col]].sample(frac=1.0, random_state=seed)
    d = d.sort_values(group_cols + [score_col], ascending=[True] * len(group_cols) + [False])
    d["pos"] = d.groupby(group_cols, sort=False).cumcount()
    d["gain"] = np.where(d["pos"] < k, d[label_col] / np.log2(d["pos"] + 2), 0.0)
    stat = d.groupby(group_cols).agg(
        dcg=("gain", "sum"), n_pos=(label_col, "sum"), n=(label_col, "size")
    )
    ideal = np.concatenate([[0.0], np.cumsum(1.0 / np.log2(np.arange(2, k + 2)))])
    stat["idcg"] = ideal[np.minimum(stat["n_pos"], k).astype(int)]
    stat = stat[(stat["n_pos"] > 0) & (stat["n_pos"] < stat["n"])]
    return float((stat["dcg"] / stat["idcg"]).mean()), len(stat)