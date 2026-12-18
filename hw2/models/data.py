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

def ratings(text):
    ratings_by_id = json.loads(text.replace("'", '"'))
    items = np.fromiter(ratings_by_id.keys(), np.int64, len(ratings_by_id))
    scores = np.fromiter(ratings_by_id.values(), np.int32, len(ratings_by_id))
    if not np.isin(scores, [0, 1]).all():
        raise ValueError("В данных есть оценки кроме 0 и 1")
    return items, scores.astype(np.int8)

def key(user_id):
    return int.from_bytes(hashlib.blake2b(f"{SEED}:{user_id}".encode(), digest_size=8).digest(), "big")

def scan_train():
    CACHE.mkdir(parents=True, exist_ok=True)
    file = CACHE / f"train_{SEED}_{N_USERS}_{MIN_EVENTS}.npz"
    if file.exists():
        return dict(np.load(file, allow_pickle=False))
    pool, lengths, likes, counts, seen_users = [], [], [], Counter(), set()
    for row in records(DATA / "user_ratings.gz"):
        user_id = int(row["userId"])
        if user_id in seen_users:
            raise ValueError(f"Пользователь {user_id} встречается дважды")
        seen_users.add(user_id)
        items, scores = ratings(row["trainRatings"])
        lengths.append(len(items))
        likes.append(int(scores.sum()))
        counts.update(items.tolist())
        if len(items) >= MIN_EVENTS:
            entry = (-key(user_id), user_id, items, scores)
            if len(pool) < N_USERS:
                heapq.heappush(pool, entry)
            elif entry[0] > pool[0][0]:
                heapq.heapreplace(pool, entry)
    result = dict(lengths=np.array(lengths), positives=np.array(likes), counts=np.array(list(counts.values())))
    user_ids, item_ids, all_scores, parts, sample_lengths = [], [], [], [], []
    for neg_hash, user_id, items, scores in sorted(pool, reverse=True):
        n = len(items)
        order = np.random.default_rng(-neg_hash).permutation(n)
        user_ids.append(user_id)
        sample_lengths.append(n)
        item_ids.append(items[order])
        all_scores.append(scores[order])
        borders = [n * 60 // 100, n * 74 // 100, n * 85 // 100]
        parts.append(np.searchsorted(borders, np.arange(n), side="right").astype("int8"))
    result.update(
        users=np.array(user_ids, np.int64),
        item=np.concatenate(item_ids),
        y=np.concatenate(all_scores),
        part=np.concatenate(parts),
        n=np.array(sample_lengths),
    )
    np.savez(file, **result)
    return result

def metadata(ids):
    wanted = set(ids.tolist())
    texts = {}
    for row in records(DATA / "item_meta.gz"):
        item_id = int(row["itemId"])
        if item_id in wanted:
            texts[item_id] = (" ".join(row["title"].split()), " ".join(row["content"][:1500].split()))
    return texts

def align(values, ids):
    pos = np.searchsorted(ids, values).clip(max=len(ids) - 1)
    return np.where(ids[pos] == values, pos, -1).astype("int32")

def build():
    train = scan_train()
    users = np.repeat(np.arange(len(train["users"]), dtype=np.int32), train["n"])
    history = train["part"] == 0
    items, likes = np.unique(train["item"][history & (train["y"] == 1)], return_counts=True)
    order = np.lexsort((items, -likes))
    texts = metadata(items[order[:N_ITEMS]])
    ids = np.array(sorted(texts), np.int64)
    title, body = zip(*(texts[i] for i in ids))
    cols = align(train["item"], ids)
    matrices, stats = {}, []
    for k, name in enumerate(SPLITS):
        mask = train["part"] == k
        in_catalog = mask & (cols >= 0)
        matrices[name] = sp.csr_matrix(
            (2 * train["y"][in_catalog] - 1, (users[in_catalog], cols[in_catalog])),
            shape=(len(train["users"]), len(ids)),
            dtype=np.int8,
        )
        matrix = matrices[name]
        assert matrix.nnz == in_catalog.sum()
        stats.append([name, int(mask.sum()), matrix.nnz, int((matrix.data > 0).sum())])
    return SimpleNamespace(
        **matrices,
        ids=ids,
        title=title,
        body=body,
        users=train["users"],
        splits=stats,
        lengths=train["lengths"],
        positives=train["positives"],
        counts=train["counts"],
        sample_lengths=train["n"],
        sample_nitems=len(np.unique(train["item"])),
        sample_positive=int(train["y"].sum()),
    )

def final_test(data):
    user_index = {int(u): idx for idx, u in enumerate(data.users)}
    liked = [None] * len(user_index)
    total = zeros = 0
    for row in records(DATA / "user_ratings.gz"):
        idx = user_index.get(int(row["userId"]))
        if idx is None:
            continue
        items, scores = ratings(row["testRatings"])
        total += len(items)
        zeros += int((scores == 0).sum())
        liked[idx] = items[scores == 1]
    assert all(x is not None for x in liked)
    return liked, total, zeros
