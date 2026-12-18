import numpy as np
from scipy import sparse as sp
from .data import align, final_test


def cohort(known, targets):
    y = (targets > 0).tocsr()
    assert y.multiply(abs(known)).nnz == 0
    present = (known > 0).sum(axis=1).A1 > 0
    count = np.diff(y.indptr)
    ok = present & (count > 0)
    return (
        y,
        ok,
        dict(
            no_history=int((~present).sum()),
            no_goals=int((present & (count == 0)).sum()),
            excluded=int(count[~present].sum()),
            users=int(ok.sum()),
            goals=int(count[ok].sum()),
        ),
    )


def test_targets(d, known):
    items, n, n0 = final_test(d)
    users = np.repeat(np.arange(len(items)), [len(i) for i in items])
    j = align(np.concatenate(items), d.ids)
    incat = j >= 0
    u, b = users[incat], j[incat]
    new = np.asarray(known[u, b]).ravel() == 0
    y = sp.csr_matrix((np.ones(int(new.sum()), np.int8), (u[new], b[new])), shape=known.shape)
    audit = dict(
        total=n, zeros=n0, ones=n - n0, outside=int((~incat).sum()), seen=int((~new).sum())
    )
    assert y.nnz + audit["outside"] + audit["seen"] == audit["ones"]
    return y, audit


def individual(top, y, ok):
    users = np.flatnonzero(ok)
    r = top[ok]
    hit = (r >= 0) & (
        np.asarray(y[np.repeat(users, r.shape[1]), np.maximum(0, r.ravel())]).reshape(r.shape) > 0
    )
    k = r.shape[1]
    count = np.diff(y.indptr)[users]
    w = 1 / np.log2(2 + np.arange(k))
    ndcg = (hit * w).sum(1) / w.cumsum()[np.minimum(k, count) - 1]
    recall = hit.sum(1) / count
    return ndcg, recall
