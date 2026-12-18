import csv
import gzip
import json
import hashlib
import heapq
import os
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from scipy import sparse as sp

DATA = Path(os.getenv("ZEN_DATA", "data"))
CACHE = Path(os.getenv("ZEN_CACHE", ".cache"))
SEED = 42
N_USERS, N_ITEMS, MIN_EVENTS = 10_000, 10_000, 100
SPLITS = ("history", "attraction", "personal", "validation")
csv.field_size_limit(16_000_000)


def records(path):
    with gzip.open(path, "rt", encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def ratings(s):
    obj = json.loads(s.replace("'", '"'))
    i = np.fromiter(obj.keys(), np.int64, len(obj))
    y = np.fromiter(obj.values(), np.int32, len(obj))
    if not np.isin(y, [0, 1]).all():
        raise ValueError("В данных есть оценки кроме 0 и 1")
    return i, y.astype(np.int8)


def key(u):
    return int.from_bytes(hashlib.blake2b(f"{SEED}:{u}".encode(), digest_size=8).digest(), "big")


def scan_train():
    CACHE.mkdir(parents=True, exist_ok=True)
    file = CACHE / f"train_{SEED}_{N_USERS}_{MIN_EVENTS}.npz"
    if file.exists():
        return dict(np.load(file, allow_pickle=False))
    pool, sizes, hits, freq, users = [], [], [], Counter(), set()
    for row in records(DATA / "user_ratings.gz"):
        u = int(row["userId"])
        if u in users:
            raise ValueError(f"Пользователь {u} встречается дважды")
        users.add(u)
        i, y = ratings(row["trainRatings"])
        sizes.append(len(i))
        hits.append(int(y.sum()))
        freq.update(i.tolist())
        if len(i) >= MIN_EVENTS:
            entry = (-key(u), u, i, y)
            if len(pool) < N_USERS:
                heapq.heappush(pool, entry)
            elif entry[0] > pool[0][0]:
                heapq.heapreplace(pool, entry)
    result = dict(
        lengths=np.array(sizes), positives=np.array(hits), counts=np.array(list(freq.values()))
    )
    us, ix, ys, parts, lens = [], [], [], [], []
    for neg_hash, u, i, y in sorted(pool, reverse=True):
        n = len(i)
        p = np.random.default_rng(-neg_hash).permutation(n)
        us.append(u)
        lens.append(n)
        ix.append(i[p])
        ys.append(y[p])
        parts.append(
            np.searchsorted(
                [n * 60 // 100, n * 74 // 100, n * 85 // 100], np.arange(n), side="right"
            ).astype("int8")
        )
    result.update(
        users=np.array(us, np.int64),
        item=np.concatenate(ix),
        y=np.concatenate(ys),
        part=np.concatenate(parts),
        n=np.array(lens),
    )
    np.savez(file, **result)
    return result


def metadata(ids):
    wanted = set(ids.tolist())
    texts = {}
    for row in records(DATA / "item_meta.gz"):
        i = int(row["itemId"])
        if i in wanted:
            texts[i] = (" ".join(row["title"].split()), " ".join(row["content"][:1500].split()))
    return texts


def align(values, ids):
    p = np.searchsorted(ids, values).clip(max=len(ids) - 1)
    return np.where(ids[p] == values, p, -1).astype("int32")


def build():
    r = scan_train()
    u = np.repeat(np.arange(len(r["users"]), dtype=np.int32), r["n"])
    hist = r["part"] == 0
    items, c = np.unique(r["item"][hist & (r["y"] == 1)], return_counts=True)
    order = np.lexsort((items, -c))
    texts = metadata(items[order[:N_ITEMS]])
    ids = np.array(sorted(texts), np.int64)
    title, body = zip(*(texts[i] for i in ids))
    j = align(r["item"], ids)
    mat, info = {}, []
    for k, name in enumerate(SPLITS):
        mask = r["part"] == k
        have = mask & (j >= 0)
        mat[name] = sp.csr_matrix(
            (2 * r["y"][have] - 1, (u[have], j[have])),
            shape=(len(r["users"]), len(ids)),
            dtype=np.int8,
        )
        m = mat[name]
        assert m.nnz == have.sum()
        info.append(
            [
                name,
                int(mask.sum()),
                m.nnz,
                int((m.data > 0).sum()),
            ]
        )
    return SimpleNamespace(
        **mat,
        ids=ids,
        title=title,
        body=body,
        users=r["users"],
        splits=info,
        lengths=r["lengths"],
        positives=r["positives"],
        counts=r["counts"],
        sample_lengths=r["n"],
        sample_nitems=len(np.unique(r["item"])),
        sample_positive=int(r["y"].sum()),
    )


def final_test(d):
    lookup = {int(u): n for n, u in enumerate(d.users)}
    positives = [None] * len(lookup)
    total = negatives = 0
    for row in records(DATA / "user_ratings.gz"):
        n = lookup.get(int(row["userId"]))
        if n is None:
            continue
        i, y = ratings(row["testRatings"])
        total += len(i)
        negatives += int((y == 0).sum())
        positives[n] = i[y == 1]
    assert all(x is not None for x in positives)
    return positives, total, negatives
