"""Build FULL-dataset caches: EVERY user, each user's REAL bag, NO MAX_BAG cap, NO MINBAG filter.

Output: {DATA_ROOT}/{ml25m,amazon_cds,amazon_vg}_full_users.npz with arrays
    indices  (int64, concatenated per-user item ids)
    offsets  (int64, len = n_users+1, CSR-style)
    n_movies (int, table cardinality)

This is the ALL-USERS protocol (bag ~154 / 3.6 / 2.2). It is intentionally different
from the active-user/capped caches (*_multihot_FULL.npz, bag 105/25/17).

    DATA_ROOT=/data1/sjm python build_full_users.py --dataset movielens
    DATA_ROOT=/data1/sjm python build_full_users.py --dataset cds
    DATA_ROOT=/data1/sjm python build_full_users.py --dataset vg
"""
import argparse
import json
import os

import numpy as np
from _common import RAW, CACHE


def build_movielens(raw, cache):
    try:
        import pandas as pd
        df = pd.read_csv(raw, usecols=["userId", "movieId"])
        mv, _ = pd.factorize(df["movieId"])
        df["m"] = mv
        n_movies = int(df["m"].max()) + 1
        g = df.groupby("userId")["m"].apply(lambda x: np.asarray(x, dtype=np.int64))
        lengths = g.apply(len).to_numpy()
        indices = np.concatenate(g.to_numpy())
    except Exception as ex:
        # pandas is incompatible with the pinned numpy on the 4090 box -> stream-parse instead.
        # ratings.csv header: userId,movieId,rating,timestamp ; ids remapped by first appearance.
        print(f"[movielens] pandas path failed ({type(ex).__name__}); streaming parse", flush=True)
        item_map, users = {}, {}
        with open(raw) as f:
            next(f)
            for line in f:
                c1 = line.find(","); c2 = line.find(",", c1 + 1)
                u = line[:c1]; m = line[c1 + 1:c2]
                iid = item_map.get(m)
                if iid is None:
                    iid = len(item_map); item_map[m] = iid
                users.setdefault(u, []).append(iid)
        n_movies = len(item_map)
        lengths = np.array([len(b) for b in users.values()], dtype=np.int64)
        indices = np.concatenate([np.asarray(b, dtype=np.int64) for b in users.values()])
    offsets = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
    np.savez(cache, indices=indices, offsets=offsets, n_movies=np.array(n_movies))
    return n_movies, len(lengths), indices.size / len(lengths)


def build_amazon(raw, cache):
    item_map = {}
    users = {}
    with open(raw) as f:
        for line in f:
            try:
                d = json.loads(line)
            except Exception:
                continue
            u = d.get("user_id")
            it = d.get("parent_asin")
            if not u or not it:
                continue
            iid = item_map.get(it)
            if iid is None:
                iid = len(item_map)
                item_map[it] = iid
            users.setdefault(u, []).append(iid)
    n_movies = len(item_map)
    vals, lengths = [], []
    for u, b in users.items():
        if len(b) < 1:
            continue
        vals.append(np.asarray(b, dtype=np.int64))
        lengths.append(len(b))
    indices = np.concatenate(vals)
    offsets = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
    np.savez(cache, indices=indices, offsets=offsets, n_movies=np.array(n_movies))
    return n_movies, len(lengths), indices.size / len(lengths)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["movielens", "cds", "vg"])
    ap.add_argument("--force", action="store_true", help="rebuild even if cache exists")
    args = ap.parse_args()
    raw, cache = RAW[args.dataset], CACHE[args.dataset]
    if os.path.exists(cache) and not args.force:
        d = np.load(cache)
        nU = len(d["offsets"]) - 1
        print(f"[exists] {cache}  card={int(d['n_movies'])} users={nU} "
              f"avg_bag={d['indices'].size / nU:.1f}  (use --force to rebuild)")
        return
    assert os.path.exists(raw), f"raw data not found: {raw} (set DATA_ROOT)"
    print(f"[build] {args.dataset} from {raw} ...", flush=True)
    if args.dataset == "movielens":
        card, nU, bag = build_movielens(raw, cache)
    else:
        card, nU, bag = build_amazon(raw, cache)
    print(f"[done] {cache}  card={card} users={nU} avg_bag={bag:.1f}")


if __name__ == "__main__":
    main()
