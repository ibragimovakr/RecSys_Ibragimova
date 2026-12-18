import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

SOURCES = ["knn", "gcn", "tfidf"]
REL = ["knn", "gcn", "tfidf", "common", "jaccard", "n_sources", "rk_knn", "rk_gcn", "rk_tfidf"]
ATTR = REL + ["rel", "log_a", "log_b", "views_b", "ctr_b", "cond_pos", "cond_ctr", "log_views_a", "ctr_a"]


def ranking(scores, k):
    cutoff = np.partition(scores, -k, axis=1)[:, -k, None]
    selected = scores > cutoff
    ties = scores == cutoff
    selected |= ties & (ties.cumsum(axis=1, dtype=np.int32) <= k - selected.sum(1, keepdims=True))
    _, items = np.nonzero(selected)
    items = items.reshape(len(scores), k)
    top_scores = np.take_along_axis(scores, items, axis=1)
    order = np.argsort(-top_scores, axis=1, kind="stable")
    rank = np.full(scores.shape, k + 1, dtype=np.int16)
    rank[np.arange(len(scores))[:, None], np.take_along_axis(items, order, axis=1)] = np.arange(1, k + 1)
    rank[~np.isfinite(scores)] = k + 1
    return rank

def build_pairs(data, item_emb, k=100, block=128):
    pos = (data.history > 0).astype("float32")
    rated = abs(data.history).astype("float32")
    likes = pos.sum(axis=0).A1
    views = rated.sum(axis=0).A1
    prior = likes.sum() / views.sum()
    ctr = (likes + 20 * prior) / (views + 20)
    vectorizer = TfidfVectorizer(
        token_pattern=r"(?u)\b\w{3,}\b",
        max_df=0.17,
        min_df=3,
        max_features=80_000,
        sublinear_tf=True,
        dtype=np.float32,
    )
    texts = [title + " " + title + " " + body[:1000] for title, body in zip(data.title, data.body)]
    tfidf = vectorizer.fit_transform(texts)
    emb = normalize(item_emb)
    n = len(likes)
    blocks = []
    for left in range(0, n, block):
        items = np.arange(left, min(n, left + block))
        anchors = pos[:, items].T.tocsr()
        overlap = (anchors @ pos).toarray()
        knn = overlap / np.sqrt(likes[items, None] * likes[None, :]) * overlap / (overlap + 5)
        gcn = emb[items] @ emb.T
        text_sim = (tfidf[items] @ tfidf.T).toarray()
        ranks = []
        for scores in (knn, gcn, text_sim):
            scores[np.arange(len(items)), items] = -np.inf
            ranks.append(ranking(scores, k))
        n_sources = sum((rank <= k).astype("int8") for rank in ranks)
        row, candidate = np.nonzero(n_sources)
        anchor = items[row]
        common = overlap[row, candidate]
        also_rated = (anchors @ rated).toarray()[row, candidate]
        blocks.append(
            np.column_stack(
                [
                    anchor,
                    candidate,
                    knn[row, candidate],
                    gcn[row, candidate],
                    text_sim[row, candidate],
                    common,
                    common / (likes[anchor] + likes[candidate] - common),
                    n_sources[row, candidate],
                    *(rank[row, candidate] for rank in ranks),
                    np.log1p(likes[anchor]),
                    np.log1p(likes[candidate]),
                    np.log1p(views[candidate]),
                    ctr[candidate],
                    common / likes[anchor],
                    (common + 10 * ctr[candidate]) / (also_rated + 10),
                    np.log1p(views[anchor]),
                    ctr[anchor],
                    also_rated / likes[anchor],
                ]
            ).astype("float32")
        )
    fields = ["a", "b"] + REL + ATTR[len(REL) + 1 :] + ["views_cond"]
    table = np.concatenate(blocks)
    result = {
        name: np.ascontiguousarray(table[:, j], dtype="int32" if name in ("a", "b") else "float32")
        for j, name in enumerate(fields)
    }
    assert np.all(result["a"] != result["b"])
    return result

def semantic_score(pairs, emb):
    scores = np.empty(len(pairs["a"]), np.float32)
    for start in range(0, len(scores), 8192):
        batch = slice(start, start + 8192)
        scores[batch] = np.einsum("ij,ij->i", emb[pairs["a"][batch]], emb[pairs["b"][batch]])
    return scores
