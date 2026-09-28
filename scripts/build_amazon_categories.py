"""
Build per-category real multi-hot batches from DIFFERENT Amazon-2023 review categories, so a
DLRM can use N genuinely-different real item tables as N features (no replication).
Each category -> one item table (its own cardinality/bag size). Download .gz, build, save npz,
delete the raw jsonl to bound disk. For TIMING/e2e only, so users need not align across features.
"""
import json, time, os, subprocess, sys
import numpy as np

BASE = "https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw/review_categories"
CATS = ["All_Beauty", "Gift_Cards", "Magazine_Subscriptions", "Digital_Music",
        "Handmade_Products", "Subscription_Boxes", "Health_and_Personal_Care", "Appliances",
        "Software", "Musical_Instruments", "Amazon_Fashion", "Baby_Products",
        "Industrial_and_Scientific", "Office_Products", "Arts_Crafts_and_Sewing", "Automotive"]
BATCH_USERS, MAX_BAG, MINBAG = 8192, 256, 5
OUT_DIR = "/data/sjm"


def build_one(cat):
    out = f"{OUT_DIR}/cat_{cat}_multihot_batch.npz"
    if os.path.exists(out):
        d = np.load(out); print(f"[skip] {cat} exists n_items={int(d['n_movies'])}", flush=True); return out
    gz = f"{OUT_DIR}/_tmp_{cat}.jsonl.gz"; jf = f"{OUT_DIR}/_tmp_{cat}.jsonl"
    t0 = time.time()
    r = subprocess.run(["curl", "-sfL", f"{BASE}/{cat}.jsonl.gz", "-o", gz])
    if r.returncode != 0:
        print(f"[FAIL dl] {cat}", flush=True); return None
    subprocess.run(["gunzip", "-f", gz])
    item_map = {}; users = {}; n = 0
    with open(jf) as f:
        for line in f:
            try: d = json.loads(line)
            except: continue
            u = d.get("user_id"); it = d.get("parent_asin")
            if not u or not it: continue
            iid = item_map.get(it)
            if iid is None: iid = len(item_map); item_map[it] = iid
            users.setdefault(u, []).append(iid); n += 1
    os.remove(jf)
    n_items = len(item_map)
    rng = np.random.RandomState(0)
    elig = [u for u, b in users.items() if len(b) >= MINBAG]
    if len(elig) < BATCH_USERS:
        # pad by sampling with replacement so every feature has a full 8192-sample batch
        sel_users = list(rng.choice(elig, BATCH_USERS, replace=True)) if elig else []
    else:
        sel = rng.permutation(len(elig))[:BATCH_USERS]; sel_users = [elig[k] for k in sel]
    if not sel_users:
        print(f"[FAIL empty] {cat}", flush=True); return None
    vals, lengths = [], []
    for u in sel_users:
        b = np.array(users[u], dtype=np.int64)
        if len(b) > MAX_BAG: b = rng.choice(b, MAX_BAG, replace=False)
        vals.append(b); lengths.append(len(b))
    indices = np.concatenate(vals); offsets = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
    avg = float(np.mean(lengths))
    np.savez(out, indices=indices, offsets=offsets, n_movies=np.array(n_items), avg_bag=np.array(avg))
    print(f"[ok] {cat} n_items={n_items} users={len(lengths)} avg_bag={avg:.1f} t={time.time()-t0:.0f}s", flush=True)
    return out


if __name__ == "__main__":
    built = []
    for c in CATS:
        o = build_one(c)
        if o: built.append(o)
    print(f"BUILT {len(built)} categories")
    with open(f"{OUT_DIR}/_amazon_cats_list.txt", "w") as f:
        f.write("\n".join(built))
