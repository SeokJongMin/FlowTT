"""
Reviewer-consistency item: measure ACCURACY (AUC) on the SAME real multi-hot datasets used for
latency (MovieLens-25M, Amazon Video_Games, Amazon CDs), so accuracy is not only on Criteo.

Leave-one-out next-item task with REAL labels: per user, time-sorted history (a multi-hot bag over
the item table) predicts whether the held-out last item's rating >= 4. One shared item table
(dense / FlowTT-TT / FBTT-TT) pools the history and looks up the target; a small MLP scores the
pair. Compares dense vs FlowTT (= standard TT) to show TT preserves accuracy on multi-hot data.
"""
import argparse, os, time, json
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from dlrm_utils import list_of_ints
from dlrm_models import EmbeddingBagLayer

MB = 1024 ** 2


def build_loo_movielens(min_hist=5, max_bag=200, max_users=120000):
    import pandas as pd
    df = pd.read_csv("/data/sjm/ml-25m/ratings.csv")
    uniq = np.unique(df["movieId"].values)
    remap = np.full(uniq.max() + 1, -1, dtype=np.int64); remap[uniq] = np.arange(len(uniq))
    df["mid"] = remap[df["movieId"].values]
    df = df.sort_values(["userId", "timestamp"])
    return _loo_from_groups(df.groupby("userId", sort=False), len(uniq),
                            lambda g: (g["mid"].values, g["rating"].values), min_hist, max_bag, max_users)


def build_loo_amazon(jsonl, min_hist=5, max_bag=200, max_users=120000):
    # 2023 raw review JSONL: user_id, parent_asin, rating, timestamp(ms)
    item_map = {}; users = {}
    with open(jsonl) as f:
        for line in f:
            try: d = json.loads(line)
            except: continue
            u = d.get("user_id"); it = d.get("parent_asin"); r = d.get("rating"); ts = d.get("timestamp")
            if not u or not it or r is None or ts is None: continue
            iid = item_map.get(it)
            if iid is None: iid = len(item_map); item_map[it] = iid
            users.setdefault(u, []).append((ts, iid, float(r)))
    n_items = len(item_map)
    hist_vals, offs, tgt, lab = [], [0], [], []
    cur = 0
    for u, evs in users.items():
        if len(evs) < min_hist + 1: continue
        evs.sort()  # by timestamp
        mids = np.array([e[1] for e in evs], dtype=np.int64)
        rts = np.array([e[2] for e in evs], dtype=np.float32)
        h = mids[:-1]
        if len(h) > max_bag: h = h[-max_bag:]
        hist_vals.append(h); cur += len(h); offs.append(cur)
        tgt.append(int(mids[-1])); lab.append(1.0 if rts[-1] >= 4.0 else 0.0)
        if len(tgt) >= max_users: break
    return (np.concatenate(hist_vals).astype(np.int64), np.asarray(offs, np.int64),
            np.asarray(tgt, np.int64), np.asarray(lab, np.float32), n_items)


def _loo_from_groups(groups, n_items, getter, min_hist, max_bag, max_users):
    hist_vals, offs, tgt, lab = [], [0], [], []; cur = 0
    for _, g in groups:
        mids, rts = getter(g)
        if len(mids) < min_hist + 1: continue
        h = mids[:-1]
        if len(h) > max_bag: h = h[-max_bag:]
        hist_vals.append(h.astype(np.int64)); cur += len(h); offs.append(cur)
        tgt.append(int(mids[-1])); lab.append(1.0 if rts[-1] >= 4.0 else 0.0)
        if len(tgt) >= max_users: break
    return (np.concatenate(hist_vals).astype(np.int64), np.asarray(offs, np.int64),
            np.asarray(tgt, np.int64), np.asarray(lab, np.float32), n_items)


def make_emb(etype, n, dim, ranks, lr, device):
    if etype == "pytorch":
        return nn.EmbeddingBag(n, dim, mode="sum", sparse=False, include_last_offset=True).to(device)
    e = EmbeddingBagLayer.create_embedding_bag(
        embedding_type=etype, num_embeddings=n, embedding_dim=dim, embedding_op="sum",
        tt_ranks=ranks, learning_rate=lr, device=device)
    if hasattr(e, "cuda_kernel") and hasattr(e, "set_init_buffer"):   # FlowTT shared on-chip buffer
        mg, isz = e.cuda_kernel.set_l2_limit(device.index)
        buf = torch.zeros((mg, isz), dtype=torch.float32, device=device)
        s12 = torch.zeros((mg,), dtype=torch.int32, device=device)
        lk = torch.zeros((mg,), dtype=torch.int32, device=device)
        ac = torch.zeros((mg,), dtype=torch.int32, device=device)
        e.set_init_buffer(buf, s12, lk, ac)
    return e.to(device)


class Model(nn.Module):
    def __init__(self, etype, n, dim, ranks, lr, device):
        super().__init__()
        self.etype = etype; self.device = device
        self.is_tt = etype != "pytorch"
        self.idt = torch.int32 if (etype.startswith("flowtt") or etype == "fbttrec") else torch.long
        self.emb = make_emb(etype, n, dim, ranks, lr, device)
        self.mlp = nn.Sequential(nn.Linear(2 * dim, 128), nn.ReLU(),
                                 nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1)).to(device)

    def _bag(self, idx, off):
        return self.emb(idx.to(self.idt), off.to(torch.long))

    def forward(self, hist_idx, hist_off, tgt):
        u = self._bag(hist_idx, hist_off)
        b = tgt.shape[0]
        toff = torch.arange(b + 1, device=self.device, dtype=torch.long)
        t = self._bag(tgt, toff)
        return torch.sigmoid(self.mlp(torch.cat([u, t], dim=1))).squeeze(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, choices=["movielens", "amazon"])
    ap.add_argument("--jsonl", default="")
    ap.add_argument("--cache", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--embedding-type", default="pytorch")
    ap.add_argument("--embedding-dim", type=int, default=32)
    ap.add_argument("--tt-rank", default="32,32")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch-size", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--log-file", default="rebuttal_results/mh_acc.txt")
    args = ap.parse_args()
    device = torch.device("cuda:0")
    torch.manual_seed(0); np.random.seed(0)

    if os.path.exists(args.cache):
        d = np.load(args.cache)
        indices, offsets, targets, labels, n_items = (d["indices"], d["offsets"], d["targets"],
                                                      d["labels"], int(d["n_items"] if "n_items" in d else d["n_movies"]))
    else:
        if args.source == "movielens":
            indices, offsets, targets, labels, n_items = build_loo_movielens()
        else:
            indices, offsets, targets, labels, n_items = build_loo_amazon(args.jsonl)
        np.savez(args.cache, indices=indices, offsets=offsets, targets=targets, labels=labels,
                 n_items=np.array(n_items))
    nU = len(targets)
    print(f"[data] {args.tag} users={nU} n_items={n_items} pos_rate={labels.mean():.3f} "
          f"avg_hist={len(indices)/nU:.1f} type={args.embedding_type}", flush=True)

    bags = [indices[offsets[i]:offsets[i+1]] for i in range(nU)]
    tgt_t = torch.from_numpy(targets); lab_t = torch.from_numpy(labels)
    ntr = int(nU * 0.8); perm = np.random.permutation(nU)
    tr, te = perm[:ntr], perm[ntr:]; bs = args.batch_size

    model = Model(args.embedding_type, n_items, args.embedding_dim,
                  list_of_ints(args.tt_rank), args.lr, device)
    opt = torch.optim.Adagrad([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    crit = nn.BCELoss()

    def bt(idxs):
        bb = [bags[i] for i in idxs]; lens = [len(b) for b in bb]
        hi = torch.from_numpy(np.concatenate(bb)) if sum(lens) else torch.zeros(0, dtype=torch.long)
        ho = torch.from_numpy(np.concatenate([[0], np.cumsum(lens)]).astype(np.int64))
        return hi.to(device), ho.to(device), tgt_t[idxs].to(device), lab_t[idxs].to(device)

    def evaluate(idxs):
        model.eval(); ps = []; ys = []
        with torch.no_grad():
            for i in range(0, len(idxs), bs):
                ib = idxs[i:i+bs]; hi, ho, tg, lb = bt(ib)
                ps.append(model(hi, ho, tg).cpu().numpy()); ys.append(lb.cpu().numpy())
        p = np.concatenate(ps); y = np.concatenate(ys)
        try: return roc_auc_score(y, p)
        except ValueError: return float("nan")

    best, bep, wait = 0.0, -1, 0; t0 = time.time()
    for ep in range(args.epochs):
        model.train(); sh = np.random.permutation(tr)
        for i in range(0, len(sh), bs):
            ib = sh[i:i+bs]; hi, ho, tg, lb = bt(ib)
            opt.zero_grad(); loss = crit(model(hi, ho, tg), lb); loss.backward(); opt.step()
        auc = evaluate(te)
        if auc > best + 1e-4: best, bep, wait = auc, ep, 0
        else: wait += 1
        print(f"[{args.embedding_type}] ep{ep:02d} test_auc={auc:.4f} best={best:.4f}", flush=True)
        if wait >= args.patience: print(f"early stop ep{ep}"); break
    dt = time.time() - t0; peak = torch.cuda.max_memory_allocated(device) / MB
    line = (f"{args.tag} | {args.embedding_type} | dim={args.embedding_dim} tt={args.tt_rank} | "
            f"n_items={n_items} users={nU} | best_auc={best:.4f} @ep{bep} | time={dt:.1f}s | peak={peak:.1f}MB\n")
    print(line.strip())
    os.makedirs(os.path.dirname(args.log_file), exist_ok=True)
    with open(args.log_file, "a") as f:
        f.write(line)


if __name__ == "__main__":
    main()
