"""
Reviewer C.1 / item-5: real multi-hot ACCURACY (not just latency).

Real labels, real multi-hot structure. MovieLens-25M leave-one-out rating prediction:
  - each user's rated movies (sorted by time) -> history = all but last (a multi-hot bag),
    target = last movie, label = (last rating >= 4.0).
  - one shared movie embedding table (dense nn.EmbeddingBag, or FBTT TT, or FBTT TT+cache)
    pools the history bag and also looks up the target; a small MLP scores the pair.
This tests whether TT compression preserves accuracy on a REAL multi-hot trace, and whether
TT-Rec's init+cache (FBTT built-in) closes any dense-TT gap on multi-hot data.
"""
import argparse, os, time
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from dlrm_utils import list_of_ints

MB = 1024 ** 2
CACHE = "/data/sjm/ml25m_loo_acc.npz"


def build_dataset(min_hist=5, max_bag=200, max_users=120000):
    import pandas as pd
    df = pd.read_csv("/data/sjm/ml-25m/ratings.csv")
    uniq = np.unique(df["movieId"].values)
    remap = np.full(uniq.max() + 1, -1, dtype=np.int64); remap[uniq] = np.arange(len(uniq))
    df["mid"] = remap[df["movieId"].values]
    df = df.sort_values(["userId", "timestamp"])
    n_movies = len(uniq)
    hist_vals, offs, tgt, lab = [], [0], [], []
    cur = 0
    for uid, g in df.groupby("userId", sort=False):
        mids = g["mid"].values; rts = g["rating"].values
        if len(mids) < min_hist + 1:
            continue
        h = mids[:-1]
        if len(h) > max_bag:
            h = h[-max_bag:]
        hist_vals.append(h.astype(np.int64)); cur += len(h); offs.append(cur)
        tgt.append(int(mids[-1])); lab.append(1.0 if rts[-1] >= 4.0 else 0.0)
        if len(tgt) >= max_users:
            break
    indices = np.concatenate(hist_vals).astype(np.int64)
    offsets = np.asarray(offs, dtype=np.int64)
    targets = np.asarray(tgt, dtype=np.int64)
    labels = np.asarray(lab, dtype=np.float32)
    np.savez(CACHE, indices=indices, offsets=offsets, targets=targets, labels=labels,
             n_movies=np.array(n_movies))
    return indices, offsets, targets, labels, n_movies


def make_emb(etype, n, dim, ranks, lr, cache_frac, device):
    if etype == "pytorch":
        # include_last_offset=True -> offsets has b+1 entries for b bags (matches FBTT convention)
        return nn.EmbeddingBag(n, dim, mode="sum", sparse=False, include_last_offset=True).to(device)
    from embedding_kernels.fbttrec.ttrec import fbtembedding as fbte
    use_cache = etype == "fbtt_cache"
    kw = dict(num_embeddings=n, embedding_dim=dim, tt_ranks=ranks,
              enforce_embedding_dim=True, learning_rate=lr)
    if use_cache:
        kw.update(use_cache=True, cache_size=max(1, int(cache_frac * n)), hashtbl_size=n)
    return fbte.FBTTEmbeddingBag(**kw).to(device)


class Model(nn.Module):
    def __init__(self, etype, n, dim, ranks, lr, cache_frac, device):
        super().__init__()
        self.etype = etype; self.device = device
        self.is_tt = etype != "pytorch"
        self.emb = make_emb(etype, n, dim, ranks, lr, cache_frac, device)
        self.mlp = nn.Sequential(nn.Linear(2 * dim, 128), nn.ReLU(),
                                 nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1)).to(device)

    def _bag(self, idx, off):
        idt = torch.int32 if self.is_tt else torch.long
        return self.emb(idx.to(idt), off.to(torch.long if self.is_tt else torch.long))

    def forward(self, hist_idx, hist_off, tgt):
        u = self._bag(hist_idx, hist_off)                       # (B,dim) pooled history
        b = tgt.shape[0]
        toff = torch.arange(b + 1, device=self.device, dtype=torch.long)
        t = self._bag(tgt, toff)                                # (B,dim) target lookup
        z = torch.cat([u, t], dim=1)
        return torch.sigmoid(self.mlp(z)).squeeze(1)

    def cache_populate(self):
        if self.etype == "fbtt_cache":
            self.emb.cache_populate()

    def cache_hit(self):
        return float(self.emb.last_cache_hit_ratio()) if self.etype == "fbtt_cache" else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--embedding-type", default="pytorch", choices=["pytorch", "fbtt", "fbtt_cache"])
    ap.add_argument("--embedding-dim", type=int, default=32)
    ap.add_argument("--tt-rank", default="32,32")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch-size", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--cache-frac", type=float, default=0.05)
    ap.add_argument("--populate-after", type=int, default=1)
    ap.add_argument("--log-file", default="rebuttal_results/movielens_acc.txt")
    args = ap.parse_args()
    device = torch.device("cuda:0")
    torch.manual_seed(0); np.random.seed(0)

    if os.path.exists(CACHE):
        d = np.load(CACHE)
        indices, offsets, targets, labels, n_movies = (d["indices"], d["offsets"], d["targets"],
                                                       d["labels"], int(d["n_movies"]))
    else:
        indices, offsets, targets, labels, n_movies = build_dataset()
    nU = len(targets)
    print(f"[data] users={nU} n_movies={n_movies} pos_rate={labels.mean():.3f} "
          f"avg_hist={len(indices)/nU:.1f} type={args.embedding_type}", flush=True)

    # bag tensors stay on CPU; per-batch slices to GPU. Build per-user bag lists once.
    bags = [indices[offsets[i]:offsets[i+1]] for i in range(nU)]
    tgt_t = torch.from_numpy(targets); lab_t = torch.from_numpy(labels)
    ntr = int(nU * 0.8); perm = np.random.permutation(nU)
    tr, te = perm[:ntr], perm[ntr:]
    bs = args.batch_size

    model = Model(args.embedding_type, n_movies, args.embedding_dim,
                  list_of_ints(args.tt_rank), args.lr, args.cache_frac, device)
    opt = torch.optim.Adagrad([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    crit = nn.BCELoss()

    def batch_tensors(idxs):
        bb = [bags[i] for i in idxs]
        lens = [len(b) for b in bb]
        hi = torch.from_numpy(np.concatenate(bb)) if sum(lens) else torch.zeros(0, dtype=torch.long)
        ho = torch.from_numpy(np.concatenate([[0], np.cumsum(lens)]).astype(np.int64))
        return hi.to(device), ho.to(device), tgt_t[idxs].to(device), lab_t[idxs].to(device)

    def evaluate(idxs):
        model.eval(); ps = []; ys = []
        with torch.no_grad():
            for i in range(0, len(idxs), bs):
                ib = idxs[i:i+bs]
                hi, ho, tg, lb = batch_tensors(ib)
                ps.append(model(hi, ho, tg).cpu().numpy()); ys.append(lb.cpu().numpy())
        p = np.concatenate(ps); y = np.concatenate(ys)
        try: return roc_auc_score(y, p)
        except ValueError: return float("nan")

    best, bep, wait, populated = 0.0, -1, 0, False
    t0 = time.time()
    for ep in range(args.epochs):
        model.train(); sh = np.random.permutation(tr)
        for i in range(0, len(sh), bs):
            ib = sh[i:i+bs]
            hi, ho, tg, lb = batch_tensors(ib)
            opt.zero_grad(); out = model(hi, ho, tg)
            loss = crit(out, lb); loss.backward(); opt.step()
        if args.embedding_type == "fbtt_cache" and not populated and ep + 1 >= args.populate_after:
            model.cache_populate(); populated = True
        auc = evaluate(te)
        if auc > best + 1e-4: best, bep, wait = auc, ep, 0
        else: wait += 1
        print(f"[{args.embedding_type}] ep{ep:02d} test_auc={auc:.4f} cache_hit={model.cache_hit():.3f} best={best:.4f}", flush=True)
        if wait >= args.patience: print(f"early stop ep{ep}"); break
    dt = time.time() - t0
    peak = torch.cuda.max_memory_allocated(device) / MB
    line = (f"movielens_loo | {args.embedding_type} | dim={args.embedding_dim} tt={args.tt_rank} | "
            f"users={nU} | best_auc={best:.4f} @ep{bep} | time={dt:.1f}s | peak={peak:.1f}MB\n")
    print(line.strip())
    os.makedirs(os.path.dirname(args.log_file), exist_ok=True)
    with open(args.log_file, "a") as f:
        f.write(line)


if __name__ == "__main__":
    main()
