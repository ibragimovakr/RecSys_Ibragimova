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


def prepare(pairs, keep, n_items):
    raw = index(pairs, np.ones(len(keep), bool), n_items)
    filtered = index(pairs, keep, n_items)
    for name, rows, key in [("raw", raw, "rel"), ("rel", filtered, "rel"), ("attr", filtered, "attr")]:
        score = np.where(rows >= 0, pairs[key][rows], -np.inf)
        order = np.argsort(-score, axis=1, kind="stable")
        ordered = np.take_along_axis(rows, order, axis=1)
        weights = np.zeros(len(keep), dtype=np.float32)
        row, rank = np.where(ordered >= 0)
        weights[ordered[row, rank]] = 1 / (11 + rank)
        pairs["rrf_" + name] = weights
    return raw, filtered

def batches(known, pairs, by_item, block=64):
    selected = anchors(known)
    n_items = known.shape[1]
    for start in range(0, len(selected), block):
        batch = selected[start : start + block]
        links = by_item[batch].reshape(len(batch), -1)
        history = known[start : start + block].toarray()
        rows = np.arange(len(history))[:, None]
        unseen = history[rows, pairs["b"][links]] == 0
        u, col = np.where((links >= 0) & unseen)
        pair_ids = links[u, col]
        key = u * n_items + pairs["b"][pair_ids]
        order = np.argsort(key, kind="stable")
        key = key[order]
        pair_ids = pair_ids[order]
        starts = np.flatnonzero(np.r_[True, np.diff(key) != 0]) if len(key) else np.array([], int)
        users, items = np.divmod(key[starts], n_items)
        yield start, len(history), users, items, pair_ids, starts

def agg(pairs, pair_ids, starts, key):
    return np.add.reduceat(pairs[key][pair_ids], starts)

def profile(known, item_emb):
    liked = (known > 0).astype("float32")
    return liked @ item_emb / np.maximum(liked.sum(1).A, 1)

def user_features(pairs, batch, mask, context):
    start, _, rows, items, pair_ids, starts = batch
    users = rows + start
    user_emb, item_emb, profiles, n_ratings, like_rate = context
    if mask is None:
        mask = slice(None)
    counts = np.diff(np.r_[starts, len(pair_ids)])

    def avg(key):
        return agg(pairs, pair_ids, starts, key) / counts

    def best(key):
        return np.maximum.reduceat(pairs[key][pair_ids], starts)

    def dot(emb):
        return np.einsum("ij,ij->i", emb[users[mask]], item_emb[items[mask]])

    cols = [
        counts,
        agg(pairs, pair_ids, starts, "rrf_rel"),
        agg(pairs, pair_ids, starts, "rrf_attr"),
        best("rel"),
        avg("rel"),
        best("attr"),
        avg("attr"),
        best("knn"),
        best("gcn"),
        best("tfidf"),
        avg("cond_ctr"),
        pairs["log_b"][pair_ids[starts]],
        pairs["ctr_b"][pair_ids[starts]],
        n_ratings[users],
        like_rate[users],
    ]
    extra = [
        agg(pairs, pair_ids, starts, "knn"),
        best("views_cond"),
        avg("views_cond"),
        agg(pairs, pair_ids, starts, "views_cond"),
        agg(pairs, pair_ids, starts, "common"),
    ]
    return np.column_stack(
        [c[mask] for c in cols] + [dot(user_emb), dot(profiles)] + [c[mask] for c in extra]
    ).astype("float32")

def make_context(known, user_emb, item_emb):
    n_ratings = np.diff(known.indptr)
    like_rate = (known > 0).sum(axis=1).A1 / np.maximum(n_ratings, 1)
    return user_emb, item_emb, profile(known, item_emb), n_ratings, like_rate

def train(data, pairs, by_item, user_emb, item_emb):
    known = data.history + data.attraction
    context = make_context(known, user_emb, item_emb)
    rating_features, ratings = [], []
    activity_features, has_rating = [], []
    rng = np.random.default_rng(SEED)
    sample_rate = 0.04
    for batch in batches(known, pairs, by_item):
        start, length, user, item, _, _ = batch
        scores = data.personal[start : start + length].toarray()[user, item]
        observed = scores != 0
        sample = observed | (rng.random(len(user)) < sample_rate)
        activity_features.append(user_features(pairs, batch, sample, context))
        has_rating.append(observed[sample])
        if observed.any():
            rating_features.append(user_features(pairs, batch, observed, context))
            ratings.append(scores[observed] > 0)
    y = np.concatenate(ratings).astype("int8")
    like_model = CatBoostClassifier(iterations=130, **PARAM)
    like_model.fit(np.vstack(rating_features), y)
    observed_labels = np.concatenate(has_rating).astype("int8")
    activity_model = CatBoostClassifier(iterations=130, **PARAM)
    activity_model.fit(
        np.vstack(activity_features),
        observed_labels,
        sample_weight=np.where(observed_labels == 1, 1.0, 1 / sample_rate),
    )
    return (like_model, activity_model), (len(y), int(y.sum()), len(observed_labels))

def top(user, item, score, n, k):
    result = np.full((n, k), -1, dtype=np.int32)
    order = np.lexsort((item, -score, user))
    sorted_users = user[order]
    counts = np.bincount(sorted_users, minlength=n)
    rank = np.arange(len(order)) - np.repeat(np.cumsum(counts) - counts, counts)
    keep = rank < k
    result[sorted_users[keep], rank[keep]] = item[order[keep]]
    return result

def candidates(known, pairs, raw, keep, M=100):
    output = {"union": [], "filtered": []}
    for _, n, users, items, pair_ids, starts in batches(known, pairs, raw):
        total = np.zeros(len(pair_ids), np.float32)
        for source in SOURCES:
            rank = pairs["rk_" + source][pair_ids]
            total += np.where(rank <= 100, 1 / (10 + rank), 0.0)
        output["union"].append(top(users, items, np.add.reduceat(total, starts), n, M))
        filtered = np.add.reduceat(total * keep[pair_ids], starts)
        valid = filtered > 0
        output["filtered"].append(top(users[valid], items[valid], filtered[valid], n, M))
    return {source: np.vstack(x) for source, x in output.items()}

def recommend(data, known, pairs, raw, filtered, user_emb, item_emb, models, k=10):
    results = {name: [] for name in METHODS}
    context = make_context(known, user_emb, item_emb)
    popularity = (data.history > 0).sum(axis=0).A1
    order = np.argsort(-popularity, kind="stable")
    for start, n, users, items, pair_ids, starts in batches(known, pairs, raw):
        history = known[start : start + n].toarray()
        results[METHODS[0]].append(np.array([order[row[order] == 0][:k] for row in history]))
        results[METHODS[1]].append(top(users, items, agg(pairs, pair_ids, starts, "rrf_raw"), n, k))
    for batch in batches(known, pairs, filtered):
        _, n, users, items, _, _ = batch
        X = user_features(pairs, batch, None, context)
        p_like = models[0].predict_proba(X, thread_count=3)[:, 1] if len(X) else np.empty(0)
        p_rating = models[1].predict_proba(X, thread_count=3)[:, 1] if len(X) else np.empty(0)
        for key, score in zip(METHODS[2:], (X[:, 1], X[:, 2], p_like, p_like * p_rating)):
            results[key].append(top(users, items, score, n, k))
    result = {key: np.vstack(v) for key, v in results.items()}
    fillers = {}
    for key, recs in result.items():
        missing = np.flatnonzero(recs[:, -1] < 0)
        fillers[key] = len(missing)
        for user in missing:
            fill = result[METHODS[0]][user]
            empty = recs[user] < 0
            recs[user, empty] = fill[~np.isin(fill, recs[user])][:empty.sum()]
        assert (np.diff(np.sort(recs, axis=1), axis=1) > 0).all()
        assert not np.asarray(known[np.repeat(np.arange(len(recs)), k), recs.ravel()]).any()
    return result, fillers
