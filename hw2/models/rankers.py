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


def features(p, names, ix):
    return np.column_stack([p[name][ix] for name in names]).astype("float32", copy=False)


def predict_pairs(model, p, names):
    vec = []
    for i in range(0, len(p["a"]), 100_000):
        x = features(p, names, slice(i, i + 100_000))
        if isinstance(model, CatBoostClassifier):
            v = model.predict_proba(x, thread_count=3)[:, 1]
        else:
            v = model.predict(x, thread_count=3)
        vec.append(v.astype("float32"))
    return np.concatenate(vec)


def relevance(p, similarity, label_q=0.75, drop_q=0.30):
    a, b = p["a"], p["b"]
    n = int(a.max()) + 1
    rng = np.random.default_rng(SEED)
    split = rng.permutation(n) % 10
    fit = np.flatnonzero((split[a] >= 2) & (split[b] >= 2))
    tune = split[a] == 1
    check = split[a] == 0
    cut = float(np.quantile(similarity[fit], label_q))
    label = similarity >= cut
    take = rng.choice(fit, min(300_000, len(fit)), replace=False)
    model = CatBoostClassifier(iterations=110, **PARAM)
    model.fit(features(p, REL, take), label[take].astype("int8"))
    p["rel"] = predict_pairs(model, p, REL)
    tau = float(np.quantile(p["rel"][tune], drop_q))
    keep = p["rel"] >= tau
    audit = dict(
        split=np.bincount(split, minlength=10),
        cut=cut,
        tau=tau,
    )
    rows = []
    for title, mask in [("До", check), ("После", check & keep)]:
        rows.append(
            [
                title,
                int(mask.sum()),
                int(label[mask].sum()),
                label[mask].mean(),
                mask.sum() / (split == 0).sum(),
                np.bincount(a[mask], minlength=n)[split == 0].tolist().count(0),
            ]
        )
    return keep, audit, rows, check, model


def anchors(known):
    rng = np.random.default_rng(SEED)
    z = np.full((known.shape[0], N_ANCHORS), -1, dtype="int32")
    for u, (s, t) in enumerate(zip(known.indptr[:-1], known.indptr[1:])):
        pos = known.indices[s:t][known.data[s:t] > 0]
        if len(pos) > N_ANCHORS:
            pos = rng.choice(pos, N_ANCHORS, replace=False)
        z[u, : len(pos)] = pos
    return z


def index(p, keep, n):
    ix = np.flatnonzero(keep)
    a = p["a"][ix]
    counts = np.bincount(a, minlength=n)
    idx = np.full((n + 1, int(counts.max())), -1, dtype=np.int32)
    idx[a, np.arange(len(a)) - np.repeat(np.cumsum(counts) - counts, counts)] = ix
    return idx


def observed(p, idx, known, labels):
    z = anchors(known)
    groups, rows, ys = [], [], []
    for start in range(0, len(z), 128):
        r = idx[z[start : start + 128]]
        y = labels[start : start + 128].toarray()[np.arange(len(r))[:, None, None], p["b"][r]]
        y[r < 0] = 0
        both = (y.max(2) > 0) & (y.min(2) < 0)
        u, a, c = np.where((y != 0) & both[:, :, None])
        groups.append((u + start) * N_ANCHORS + a)
        rows.append(r[u, a, c])
        ys.append((y[u, a, c] > 0).astype("int8"))
    return tuple(map(np.concatenate, (groups, rows, ys)))


def attractiveness(p, idx, d):
    group, ix, y = observed(p, idx, d.history, d.attraction)
    ranker = CatBoostRanker(iterations=110, loss_function="PairLogit", **PARAM)
    ranker.fit(features(p, ATTR, ix), y, group_id=group)
    p["attr"] = predict_pairs(ranker, p, ATTR)
    return ranker, (len(y), len(np.unique(group)), int(y.sum()))


def group_quality(p, idx, d):
    known = (d.history + d.attraction + d.personal).tocsr()
    group, ix, y = observed(p, idx, known, d.validation)
    starts = np.r_[0, np.flatnonzero(np.diff(group)) + 1]
    pos = np.add.reduceat(y.astype("int64"), starts)
    counts = np.diff(np.r_[starts, len(y)])
    rank = np.arange(len(y)) - np.repeat(starts, counts)
    disc = np.where(rank < 10, 1 / np.log2(2 + rank), 0.0)
    idcg = np.cumsum(1 / np.log2(np.arange(2, 12)))[np.minimum(pos, 10) - 1]
    scores = []
    for k in ["rel", "attr"]:
        order = np.lexsort((p["b"][ix], -p[k][ix], group))
        dcg = np.add.reduceat(y[order] * disc, starts)
        scores.append([k, len(pos), len(y), int(y.sum()), float(np.mean(dcg / idcg))])
    return scores
