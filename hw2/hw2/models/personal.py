import numpy as np
from catboost import CatBoostClassifier
from .rankers import PARAM, anchors, index
from .retrieval import SOURCES
from .data import SEED

METHODS = [
    "Popularity",
    "i2i raw",
    "i2i relevance",
    "i2i attractiveness",
    "CB positive",
    "CB observed × positive",
]


def prepare(p, keep, n):
    raw = index(p, np.ones(len(keep), bool), n)
    filtered = index(p, keep, n)
    for name, ix, key in [
        ("raw", raw, "rel"),
        ("rel", filtered, "rel"),
        ("attr", filtered, "attr"),
    ]:
        score = np.where(ix >= 0, p[key][ix], -np.inf)
        order = np.argsort(-score, axis=1, kind="stable")
        ordered = np.take_along_axis(ix, order, axis=1)
        w = np.zeros(len(keep), dtype=np.float32)
        a, b = np.where(ordered >= 0)
        w[ordered[a, b]] = 1 / (11 + b)
        p["rrf_" + name] = w
    return raw, filtered


def batches(known, p, idx, block=64):
    points = anchors(known)
    n = known.shape[1]
    for start in range(0, len(points), block):
        links = idx[points[start : start + block]].reshape(len(points[start : start + block]), -1)
        h = known[start : start + block].toarray()
        u, col = np.where((links >= 0) & (h[np.arange(len(h))[:, None], p["b"][links]] == 0))
        pair = links[u, col]
        key = u * n + p["b"][pair]
        perm = np.argsort(key, kind="stable")
        key = key[perm]
        pair = pair[perm]
        first = np.flatnonzero(np.r_[True, np.diff(key) != 0]) if len(key) else np.array([], int)
        user, b = np.divmod(key[first], n)
        yield start, len(h), user, b, pair, first


def agg(p, pair, first, key):
    return np.add.reduceat(p[key][pair], first)


def profile(known, v):
    pos = (known > 0).astype("float32")
    return pos @ v / np.maximum(pos.sum(1).A, 1)


def user_features(p, batch, z, context):
    start, _, user, b, pair, first = batch
    u = user + start
    uu, vv, pr, n_seen, rate = context
    if z is None:
        z = slice(None)
    counts = np.diff(np.r_[first, len(pair)])

    def avg(k):
        return agg(p, pair, first, k) / counts

    def best(k):
        return np.maximum.reduceat(p[k][pair], first)

    def dot(v):
        return np.einsum("ij,ij->i", v[u[z]], vv[b[z]])

    cols = [
        counts,
        agg(p, pair, first, "rrf_rel"),
        agg(p, pair, first, "rrf_attr"),
        best("rel"),
        avg("rel"),
        best("attr"),
        avg("attr"),
        best("knn"),
        best("gcn"),
        best("tfidf"),
        avg("cond_ctr"),
        p["log_b"][pair[first]],
        p["ctr_b"][pair[first]],
        n_seen[u],
        rate[u],
    ]
    extra = [
        agg(p, pair, first, "knn"),
        best("views_cond"),
        avg("views_cond"),
        agg(p, pair, first, "views_cond"),
        agg(p, pair, first, "common"),
    ]
    return np.column_stack(
        [c[z] for c in cols] + [dot(uu), dot(pr)] + [c[z] for c in extra]
    ).astype("float32")


def make_context(known, uu, vv):
    n_seen = np.diff(known.indptr)
    rate = (known > 0).sum(axis=1).A1 / np.maximum(n_seen, 1)
    return uu, vv, profile(known, vv), n_seen, rate


def train(d, p, idx, uu, vv):
    known = d.history + d.attraction
    context = make_context(known, uu, vv)
    rating_features, ratings = [], []
    activity_features, has_rating = [], []
    rng = np.random.default_rng(SEED)
    sample_rate = 0.04
    for batch in batches(known, p, idx):
        start, length, user, b, _, _ = batch
        label = d.personal[start : start + length].toarray()[user, b]
        observed = label != 0
        sample = observed | (rng.random(len(user)) < sample_rate)
        activity_features.append(user_features(p, batch, sample, context))
        has_rating.append(observed[sample])
        if observed.any():
            rating_features.append(user_features(p, batch, observed, context))
            ratings.append(label[observed] > 0)
    y = np.concatenate(ratings).astype("int8")
    model = CatBoostClassifier(iterations=130, **PARAM)
    model.fit(np.vstack(rating_features), y)
    observed_labels = np.concatenate(has_rating).astype("int8")
    activity_model = CatBoostClassifier(iterations=130, **PARAM)
    activity_model.fit(
        np.vstack(activity_features),
        observed_labels,
        sample_weight=np.where(observed_labels == 1, 1.0, 1 / sample_rate),
    )
    return (model, activity_model), (len(y), int(y.sum()), len(observed_labels))


def top(user, item, score, n, k):
    result = np.full((n, k), -1, dtype=np.int32)
    order = np.lexsort((item, -score, user))
    r = user[order]
    counts = np.bincount(r, minlength=n)
    rank = np.arange(len(order)) - np.repeat(np.cumsum(counts) - counts, counts)
    ok = rank < k
    result[r[ok], rank[ok]] = item[order[ok]]
    return result


def candidates(known, p, raw, keep, M=100):
    output = {"union": [], "filtered": []}
    for start, n, u, b, ix, f in batches(known, p, raw):
        total = np.zeros(len(ix), np.float32)
        for k in SOURCES:
            r = p["rk_" + k][ix]
            total += np.where(r <= 100, 1 / (10 + r), 0.0)
        output["union"].append(top(u, b, np.add.reduceat(total, f), n, M))
        vals = np.add.reduceat(total * keep[ix], f)
        good = vals > 0
        output["filtered"].append(top(u[good], b[good], vals[good], n, M))
    return {k: np.vstack(x) for k, x in output.items()}


def recommend(d, known, p, raw, filtered, uu, vv, model, k=10):
    results = {name: [] for name in METHODS}
    context = make_context(known, uu, vv)
    pop = (d.history > 0).sum(axis=0).A1
    order = np.argsort(-pop, kind="stable")
    for start, n, u, b, ix, f in batches(known, p, raw):
        h = known[start : start + n].toarray()
        results[METHODS[0]].append(np.array([order[row[order] == 0][:k] for row in h]))
        results[METHODS[1]].append(top(u, b, agg(p, ix, f, "rrf_raw"), n, k))
    for batch in batches(known, p, filtered):
        _, n, u, b, ix, f = batch
        X = user_features(p, batch, None, context)
        scores = model[0].predict_proba(X, thread_count=3)[:, 1] if len(X) else np.empty(0)
        observed = model[1].predict_proba(X, thread_count=3)[:, 1] if len(X) else np.empty(0)
        for key, s in zip(METHODS[2:], (X[:, 1], X[:, 2], scores, scores * observed)):
            results[key].append(top(u, b, s, n, k))
    result = {key: np.vstack(v) for key, v in results.items()}
    fillers = {}
    for key, mat in result.items():
        missing = np.flatnonzero(mat[:, -1] < 0)
        fillers[key] = len(missing)
        for u in missing:
            fill = result[METHODS[0]][u]
            mat[u, mat[u] < 0] = fill[~np.isin(fill, mat[u])][: (mat[u] < 0).sum()]
        assert (np.diff(np.sort(mat, axis=1), axis=1) > 0).all()
        assert not np.asarray(known[np.repeat(np.arange(len(mat)), k), mat.ravel()]).any()
    return result, fillers
