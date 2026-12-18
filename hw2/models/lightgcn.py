import numpy as np
from scipy import sparse as sp
from scipy.special import expit
from .data import SEED


def graph(pos):
    user_degree = np.asarray(pos.sum(axis=1)).ravel().clip(1)
    item_degree = np.asarray(pos.sum(axis=0)).ravel().clip(1)
    normalized = sp.diags(user_degree ** (-0.5)) @ pos @ sp.diags(item_degree ** (-0.5))
    return sp.bmat([[None, normalized], [normalized.T, None]], format="csr", dtype=np.float32)

def propagate(S, z, k):
    total = z.copy()
    for _ in range(k):
        z = S @ z
        total += z
    return total / (k + 1)

def bpr_grad(z, n_users, u, i, j):
    user, item = z[:n_users], z[n_users:]
    gap = np.einsum("ij,ij->i", user[u], item[i] - item[j])
    grad = -expit(-gap) / len(u)
    pair_grad = sp.csr_matrix((np.r_[grad, -grad], (np.r_[u, u], np.r_[i, j])), shape=(n_users, len(item)))
    return np.logaddexp(0, -gap).mean(), np.vstack([pair_grad @ item, pair_grad.T @ user])

def fit(H, dim=48, layers=2, epochs=32, lr=0.035, reg=1e-4):
    rng = np.random.default_rng(SEED)
    pos, neg = (H > 0).astype(np.float32), (H < 0).tocsr()
    S = graph(pos)
    n_users, n_items = H.shape
    u, i = pos.nonzero()
    neg_count = np.diff(neg.indptr)
    valid = neg_count[u] > 0
    u, i = u[valid], i[valid]
    z = rng.normal(0, 0.1, (n_users + n_items, dim)).astype("float32")
    m = np.zeros_like(z)
    v = np.zeros_like(z)
    losses = []
    for t in range(1, epochs + 1):
        j = neg.indices[neg.indptr[u] + rng.integers(neg_count[u])]
        propagated = propagate(S, z, layers)
        loss, emb_grad = bpr_grad(propagated, n_users, u, i, j)
        grad = propagate(S, emb_grad, layers) + (reg / len(z)) * z
        m = 0.9 * m + 0.1 * grad
        v = 0.999 * v + 0.001 * grad**2
        z -= lr * (m / (1 - 0.9**t)) / (np.sqrt(v / (1 - 0.999**t)) + 1e-8)
        losses.append(float(loss))
    emb = propagate(S, z, layers)
    return emb[:n_users], emb[n_users:], losses
