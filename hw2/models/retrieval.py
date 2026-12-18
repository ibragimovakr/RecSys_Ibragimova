import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

SOURCES = ["knn", "gcn", "tfidf"]
REL = ["knn", "gcn", "tfidf", "common", "jaccard", "n_sources", "rk_knn", "rk_gcn", "rk_tfidf"]
ATTR = REL + [
    "rel",
    "log_a",
    "log_b",
    "views_b",
    "ctr_b",
    "cond_pos",
    "cond_ctr",
    "log_views_a",
    "ctr_a",
]


def ranking(a, k):
    bound = np.partition(a, -k, axis=1)[:, -k, None]
    take = a > bound
    equal = a == bound
    take |= equal & (equal.cumsum(axis=1, dtype=np.int32) <= k - take.sum(1, keepdims=True))
    i, j = np.nonzero(take)
    j = j.reshape(len(a), k)
    v = np.take_along_axis(a, j, axis=1)
    order = np.argsort(-v, axis=1, kind="stable")
    rank = np.full(a.shape, k + 1, dtype=np.int16)
    rank[np.arange(len(a))[:, None], np.take_along_axis(j, order, axis=1)] = np.arange(1, k + 1)
    rank[~np.isfinite(a)] = k + 1
    return rank


def build_pairs(d, item, k=100, block=128):
    pos = (d.history > 0).astype("float32")
    obs = abs(d.history).astype("float32")
    size = pos.sum(axis=0).A1
    seen = obs.sum(axis=0).A1
    prior = size.sum() / seen.sum()
    ctr = (size + 20 * prior) / (seen + 20)
    text = TfidfVectorizer(
        token_pattern=r"(?u)\b\w{3,}\b",
        max_df=0.17,
        min_df=3,
        max_features=80_000,
        sublinear_tf=True,
        dtype=np.float32,
    )
    tf = text.fit_transform([a + " " + a + " " + b[:1000] for a, b in zip(d.title, d.body)])
    g = normalize(item)
    n = len(size)
    out = []
    for left in range(0, n, block):
        ids = np.arange(left, min(n, left + block))
        pp = pos[:, ids].T.tocsr()
        cnt = (pp @ pos).toarray()
        knn = cnt / np.sqrt(size[ids, None] * size[None, :]) * cnt / (cnt + 5)
        gc = g[ids] @ g.T
        lex = (tf[ids] @ tf.T).toarray()
        ranks = []
        for s in (knn, gc, lex):
            s[np.arange(len(ids)), ids] = -np.inf
            ranks.append(ranking(s, k))
        src = sum((r <= k).astype("int8") for r in ranks)
        r, b = np.nonzero(src)
        a = ids[r]
        common = cnt[r, b]
        both = (pp @ obs).toarray()[r, b]
        out.append(
            np.column_stack(
                [
                    a,
                    b,
                    knn[r, b],
                    gc[r, b],
                    lex[r, b],
                    common,
                    common / (size[a] + size[b] - common),
                    src[r, b],
                    *(rank[r, b] for rank in ranks),
                    np.log1p(size[a]),
                    np.log1p(size[b]),
                    np.log1p(seen[b]),
                    ctr[b],
                    common / size[a],
                    (common + 10 * ctr[b]) / (both + 10),
                    np.log1p(seen[a]),
                    ctr[a],
                    both / size[a],
                ]
            ).astype("float32")
        )
    fields = ["a", "b"] + REL + ATTR[len(REL) + 1 :] + ["views_cond"]
    table = np.concatenate(out)
    result = {
        k: np.ascontiguousarray(table[:, j], dtype="int32" if k in ("a", "b") else "float32")
        for j, k in enumerate(fields)
    }
    assert np.all(result["a"] != result["b"])
    return result


def semantic_score(p, e):
    scores = np.empty(len(p["a"]), np.float32)
    for start in range(0, len(scores), 8192):
        s = slice(start, start + 8192)
        scores[s] = np.einsum("ij,ij->i", e[p["a"][s]], e[p["b"][s]])
    return scores
