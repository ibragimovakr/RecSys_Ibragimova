import numpy as np
from scipy import sparse as sp
from scipy.special import expit
from .data import SEED


def graph(pos):
    degree_u = np.asarray(pos.sum(axis=1)).ravel().clip(1)
    degree_i = np.asarray(pos.sum(axis=0)).ravel().clip(1)
    r = sp.diags(degree_u ** (-0.5)) @ pos @ sp.diags(degree_i ** (-0.5))
    return sp.bmat([[None, r], [r.T, None]], format="csr", dtype=np.float32)


def propagate(S, z, k):
    acc = z.copy()
    for _ in range(k):
        z = S @ z
        acc += z
    return acc / (k + 1)


def bpr_grad(z, n, u, i, j):
    user, item = z[:n], z[n:]
    diff = np.einsum("ij,ij->i", user[u], item[i] - item[j])
    grad = -expit(-diff) / len(u)
    g = sp.csr_matrix((np.r_[grad, -grad], (np.r_[u, u], np.r_[i, j])), shape=(n, len(item)))
    return np.logaddexp(0, -diff).mean(), np.vstack([g @ item, g.T @ user])


def fit(H, dim=48, layers=2, epochs=32, lr=0.035, reg=1e-4):
    rng = np.random.default_rng(SEED)
    pos, neg = (H > 0).astype(np.float32), (H < 0).tocsr()
    S = graph(pos)
    n, m = H.shape
    u, i = pos.nonzero()
    count = np.diff(neg.indptr)
    valid = count[u] > 0
    u, i = u[valid], i[valid]
    z = rng.normal(0, 0.1, (n + m, dim)).astype("float32")
    first = np.zeros_like(z)
    second = np.zeros_like(z)
    losses = []
    for t in range(1, epochs + 1):
        j = neg.indices[neg.indptr[u] + rng.integers(count[u])]
        mixed = propagate(S, z, layers)
        loss, g = bpr_grad(mixed, n, u, i, j)
        grad = propagate(S, g, layers) + (reg / len(z)) * z
        first = 0.9 * first + 0.1 * grad
        second = 0.999 * second + 0.001 * grad**2
        z -= lr * (first / (1 - 0.9**t)) / (np.sqrt(second / (1 - 0.999**t)) + 1e-8)
        losses.append(float(loss))
    emb = propagate(S, z, layers)
    return emb[:n], emb[n:], losses
