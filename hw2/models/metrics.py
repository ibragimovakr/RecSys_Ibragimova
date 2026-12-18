import numpy as np
from scipy import sparse as sp
from .data import align, final_test


def cohort(known, targets):
    y = (targets > 0).tocsr()
    assert y.multiply(abs(known)).nnz == 0
    has_history = (known > 0).sum(axis=1).A1 > 0
    n_targets = np.diff(y.indptr)
    valid = has_history & (n_targets > 0)
    return (
        y,
        valid,
        dict(
            no_history=int((~has_history).sum()),
            no_goals=int((has_history & (n_targets == 0)).sum()),
            excluded=int(n_targets[~has_history].sum()),
            users=int(valid.sum()),
            goals=int(n_targets[valid].sum()),
        ),
    )

def test_targets(data, known):
    liked, total, zeros = final_test(data)
    users = np.repeat(np.arange(len(liked)), [len(items) for items in liked])
    cols = align(np.concatenate(liked), data.ids)
    in_catalog = cols >= 0
    user, item = users[in_catalog], cols[in_catalog]
    unseen = np.asarray(known[user, item]).ravel() == 0
    y = sp.csr_matrix((np.ones(int(unseen.sum()), np.int8), (user[unseen], item[unseen])), shape=known.shape)
    outside = int((~in_catalog).sum())
    seen = int((~unseen).sum())
    audit = dict(total=total, zeros=zeros, ones=total - zeros, outside=outside, seen=seen)
    assert y.nnz + audit["outside"] + audit["seen"] == audit["ones"]
    return y, audit

def individual(top, y, valid):
    users = np.flatnonzero(valid)
    recs = top[valid]
    k = recs.shape[1]
    items = np.maximum(0, recs.ravel())
    relevant = np.asarray(y[np.repeat(users, k), items]).reshape(recs.shape)
    hit = (recs >= 0) & (relevant > 0)
    n_targets = np.diff(y.indptr)[users]
    discount = 1 / np.log2(2 + np.arange(k))
    ndcg = (hit * discount).sum(1) / discount.cumsum()[np.minimum(k, n_targets) - 1]
    recall = hit.sum(1) / n_targets
    return ndcg, recall
