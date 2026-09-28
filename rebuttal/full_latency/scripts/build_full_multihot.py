"""
Build FULL multi-hot caches (ALL eligible users, not a single sampled 8192-user batch).

The prior caches (*_multihot_batch.npz) read the full raw dataset for cardinality but kept only ONE
random 8192-user batch -> latency was measured on a single sampled batch. This builder keeps EVERY
eligible user so the latency benchmark can iterate over the whole dataset (all 8192-user mini-batches)
and report mean per-iteration latency. Cardinality and the MAX_BAG=256 / MINBAG protocol are identical
to the prior single-batch builders; only the user coverage changes (8192 -> all).
"""
import argparse, json, time
import numpy as np

MAX_BAG = 256


def build_amazon(src, minbag, seed=0):
    t0 = time.time(); item_map = {}; users = {}; n = 0
    with open(src) as f:
        for line in f:
            try:
                d = json.loads(line)
            except Exception:
                continue
            u = d.get("user_id"); it = d.get("parent_asin")
            if not u or not it:
                continue
            iid = item_map.get(it)
            if iid is None:
                iid = len(item_map); item_map[it] = iid
            users.setdefault(u, []).append(iid); n += 1
            if n % 5000000 == 0:
                print(f"  {n} rows, {len(item_map)} items, {len(users)} users, t={time.time()-t0:.0f}s", flush=True)
    n_items = len(item_map)
    rng = np.random.RandomState(seed)
    elig = [u for u, b in users.items() if len(b) >= minbag]
    print(f"TOTAL rows={n} items={n_items} users={len(users)} eligible(>={minbag})={len(elig)} t={time.time()-t0:.0f}s", flush=True)
    vals, lengths = [], []
    for u in elig:
        b = np.asarray(users[u], dtype=np.int64)
        if len(b) > MAX_BAG:
            b = rng.choice(b, MAX_BAG, replace=False)
        vals.append(b); lengths.append(len(b))
    return n_items, vals, lengths


def build_ml25m(src, seed=0):
    # Pure streaming parse (pandas is incompatible with the pinned numpy on this box).
    t0 = time.time(); item_map = {}; users = {}; n = 0
    with open(src) as f:
        next(f)  # header: userId,movieId,rating,timestamp
        for line in f:
            c = line.find(","); c2 = line.find(",", c + 1)
            u = line[:c]; m = line[c + 1:c2]
            iid = item_map.get(m)
            if iid is None:
                iid = len(item_map); item_map[m] = iid
            users.setdefault(u, []).append(iid); n += 1
            if n % 5000000 == 0:
                print(f"  {n} rows, {len(item_map)} movies, {len(users)} users, t={time.time()-t0:.0f}s", flush=True)
    n_movies = len(item_map)
    print(f"ml25m rows={n} movies={n_movies} users={len(users)} t={time.time()-t0:.0f}s", flush=True)
    rng = np.random.RandomState(seed)
    vals, lengths = [], []
    for u in users:
        b = np.asarray(users[u], dtype=np.int64)
        if len(b) > MAX_BAG:
            b = rng.choice(b, MAX_BAG, replace=False)
        vals.append(b); lengths.append(len(b))
    return n_movies, vals, lengths


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["ml25m", "amazon_vg", "amazon_cds"])
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    if args.dataset == "ml25m":
        n_card, vals, lengths = build_ml25m("/data1/sjm/ml-25m/ratings.csv")
    elif args.dataset == "amazon_vg":
        n_card, vals, lengths = build_amazon("/data1/sjm/amazon_vg.jsonl", minbag=10)
    else:
        n_card, vals, lengths = build_amazon("/data1/sjm/amazon_cds.jsonl", minbag=10)

    indices = np.concatenate(vals)
    offsets = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
    avg = float(np.mean(lengths))
    np.savez(args.out, indices=indices, offsets=offsets,
             n_movies=np.array(n_card), avg_bag=np.array(avg), n_users=np.array(len(lengths)))
    print(f"SAVED {args.out} card={n_card} users={len(lengths)} total_idx={len(indices)} avg_bag={avg:.1f}", flush=True)


if __name__ == "__main__":
    main()
