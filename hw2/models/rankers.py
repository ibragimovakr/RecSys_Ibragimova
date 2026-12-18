import numpy as np
from catboost import CatBoostClassifier, CatBoostRanker
from .data import SEED
from .retrieval import REL, ATTR

PARAM = dict(
    random_seed=SEED,
    thread_count=3,
    verbose=False,
    allow_writing_files=False,
    depth=6,
    learning_rate=0.09,
)
N_ANCHORS = 10


def features(pairs, names, rows):
    return np.column_stack([pairs[name][rows] for name in names]).astype("float32", copy=False)

def predict_pairs(model, pairs, names):
    scores = []
    for i in range(0, len(pairs["a"]), 100_000):
        X = features(pairs, names, slice(i, i + 100_000))
        if isinstance(model, CatBoostClassifier):
            pred = model.predict_proba(X, thread_count=3)[:, 1]
        else:
            pred = model.predict(X, thread_count=3)
        scores.append(pred.astype("float32"))
    return np.concatenate(scores)

def relevance(pairs, similarity, label_q=0.75, drop_q=0.30):
    anchor, candidate = pairs["a"], pairs["b"]
    n_items = int(anchor.max()) + 1
    rng = np.random.default_rng(SEED)
    split = rng.permutation(n_items) % 10
    train_idx = np.flatnonzero((split[anchor] >= 2) & (split[candidate] >= 2))
    tune_mask = split[anchor] == 1
    check_mask = split[anchor] == 0
    label_cutoff = float(np.quantile(similarity[train_idx], label_q))
    label = similarity >= label_cutoff
    sample = rng.choice(train_idx, min(300_000, len(train_idx)), replace=False)
    model = CatBoostClassifier(iterations=110, **PARAM)
    model.fit(features(pairs, REL, sample), label[sample].astype("int8"))
    pairs["rel"] = predict_pairs(model, pairs, REL)
    threshold = float(np.quantile(pairs["rel"][tune_mask], drop_q))
    keep = pairs["rel"] >= threshold
    audit = dict(split=np.bincount(split, minlength=10), cut=label_cutoff, tau=threshold)
    rows = []
    for title, mask in [("До", check_mask), ("После", check_mask & keep)]:
        rows.append(
            [
                title,
                int(mask.sum()),
                int(label[mask].sum()),
                label[mask].mean(),
                mask.sum() / (split == 0).sum(),
                np.bincount(anchor[mask], minlength=n_items)[split == 0].tolist().count(0),
            ]
        )
    return keep, audit, rows, check_mask, model

def anchors(known):
    rng = np.random.default_rng(SEED)
    selected = np.full((known.shape[0], N_ANCHORS), -1, dtype="int32")
    for u, (start, end) in enumerate(zip(known.indptr[:-1], known.indptr[1:])):
        liked = known.indices[start:end][known.data[start:end] > 0]
        if len(liked) > N_ANCHORS:
            liked = rng.choice(liked, N_ANCHORS, replace=False)
        selected[u, : len(liked)] = liked
    return selected

def index(pairs, keep, n_items):
    rows = np.flatnonzero(keep)
    anchor = pairs["a"][rows]
    counts = np.bincount(anchor, minlength=n_items)
    by_item = np.full((n_items + 1, int(counts.max())), -1, dtype=np.int32)
    by_item[anchor, np.arange(len(anchor)) - np.repeat(np.cumsum(counts) - counts, counts)] = rows
    return by_item

def observed(pairs, by_item, known, labels):
    selected = anchors(known)
    groups, rows, targets = [], [], []
    for start in range(0, len(selected), 128):
        pair_ids = by_item[selected[start : start + 128]]
        users = np.arange(len(pair_ids))[:, None, None]
        ratings = labels[start : start + 128].toarray()[users, pairs["b"][pair_ids]]
        ratings[pair_ids < 0] = 0
        has_both = (ratings.max(2) > 0) & (ratings.min(2) < 0)
        u, a, c = np.where((ratings != 0) & has_both[:, :, None])
        groups.append((u + start) * N_ANCHORS + a)
        rows.append(pair_ids[u, a, c])
        targets.append((ratings[u, a, c] > 0).astype("int8"))
    return tuple(map(np.concatenate, (groups, rows, targets)))

def attractiveness(pairs, by_item, data):
    group, rows, y = observed(pairs, by_item, data.history, data.attraction)
    ranker = CatBoostRanker(iterations=110, loss_function="PairLogit", **PARAM)
    ranker.fit(features(pairs, ATTR, rows), y, group_id=group)
    pairs["attr"] = predict_pairs(ranker, pairs, ATTR)
    return ranker, (len(y), len(np.unique(group)), int(y.sum()))

def group_quality(pairs, by_item, data):
    known = (data.history + data.attraction + data.personal).tocsr()
    group, rows, y = observed(pairs, by_item, known, data.validation)
    starts = np.r_[0, np.flatnonzero(np.diff(group)) + 1]
    positives = np.add.reduceat(y.astype("int64"), starts)
    counts = np.diff(np.r_[starts, len(y)])
    rank = np.arange(len(y)) - np.repeat(starts, counts)
    discount = np.where(rank < 10, 1 / np.log2(2 + rank), 0.0)
    idcg = np.cumsum(1 / np.log2(np.arange(2, 12)))[np.minimum(positives, 10) - 1]
    scores = []
    for key in ["rel", "attr"]:
        order = np.lexsort((pairs["b"][rows], -pairs[key][rows], group))
        dcg = np.add.reduceat(y[order] * discount, starts)
        scores.append([key, len(positives), len(y), int(y.sum()), float(np.mean(dcg / idcg))])
    return scores
