"""
Reviewer C.1 follow-up: does TT-Rec's init + LFU cache close the dense-TT accuracy gap?

FlowTT is an *execution* optimization of standard TT; the dense-TT accuracy gap is a TT
*recipe* issue, not a FlowTT issue. TT-Rec's recipe = sampled-Gaussian init (FBTT's
weight_dist="approx-normal", the default) + a software LFU cache that stores the hottest
rows UNCOMPRESSED (full-rank trainable). Both are already implemented in the FBTT kernel
(embedding_kernels/fbttrec): use_cache / cache_size / cache_populate().

This trainer builds one FBTTEmbeddingBag per sparse feature, optionally with the cache on,
and trains a small DLRM on Criteo. Comparing fbtt-no-cache vs fbtt-cache vs dense isolates
the cache's effect with the SAME kernel and math.
"""
import argparse, os, time
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from dlrm_utils import list_of_ints
from embedding_kernels.fbttrec.ttrec import fbtembedding as fbte

MB = 1024 ** 2


def build_embeddings(cards, dim, tt_ranks, lr, use_cache, cache_frac, device):
    embs = nn.ModuleList()
    for c in cards:
        c = int(c)
        if use_cache:
            csz = max(1, int(cache_frac * c))
            e = fbte.FBTTEmbeddingBag(
                num_embeddings=c, embedding_dim=dim, tt_ranks=tt_ranks,
                enforce_embedding_dim=True, learning_rate=lr,
                use_cache=True, cache_size=csz, hashtbl_size=c)   # weight_dist default = approx-normal
        else:
            e = fbte.FBTTEmbeddingBag(
                num_embeddings=c, embedding_dim=dim, tt_ranks=tt_ranks,
                enforce_embedding_dim=True, learning_rate=lr, use_cache=False)
        embs.append(e.to(device))
    return embs


class DLRM(nn.Module):
    def __init__(self, cards, dim, n_dense, tt_ranks, lr, use_cache, cache_frac, device):
        super().__init__()
        self.embs = build_embeddings(cards, dim, tt_ranks, lr, use_cache, cache_frac, device)
        self.use_cache = use_cache
        self.n_feat = len(cards)
        self.bottom = nn.Sequential(
            nn.Linear(n_dense, 128), nn.ReLU(), nn.Linear(128, dim), nn.ReLU()).to(device)
        top_in = dim * (self.n_feat + 1)
        self.top = nn.Sequential(
            nn.Linear(top_in, 256), nn.ReLU(),
            nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 1)).to(device)
        self.device = device

    def forward(self, x_int, x_cat):
        b = x_int.shape[0]
        parts = [self.bottom(x_int)]
        offs = torch.arange(b + 1, device=self.device, dtype=torch.long)
        for j, e in enumerate(self.embs):
            col = x_cat[:, j].to(torch.int32).contiguous()
            parts.append(e(col, offs))
        z = torch.cat(parts, dim=1)
        return torch.sigmoid(self.top(z)).squeeze(1)

    def cache_populate(self):
        if not self.use_cache:
            return
        for e in self.embs:
            e.cache_populate()

    def mean_cache_hit(self):
        if not self.use_cache:
            return 0.0
        rs = [float(e.last_cache_hit_ratio()) for e in self.embs]
        return sum(rs) / len(rs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", default="/data/sjm/criteo_kaggle/kaggleAdDisplayChallenge_processed.npz")
    ap.add_argument("--embedding-dim", type=int, default=32)
    ap.add_argument("--tt-rank", default="32,32")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=8192)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--max-rows", type=int, default=2000000)
    ap.add_argument("--use-cache", action="store_true")
    ap.add_argument("--cache-frac", type=float, default=0.05, help="fraction of each table cached uncompressed")
    ap.add_argument("--populate-after", type=int, default=1, help="call cache_populate after this many epochs")
    ap.add_argument("--log-file", default="rebuttal_results/ttrec_cache.txt")
    args = ap.parse_args()
    device = torch.device("cuda:0")
    torch.manual_seed(0); np.random.seed(0)

    d = np.load(args.npz)
    cards = d["counts"].tolist()
    nrows = d["y"].shape[0]
    sl = slice(0, args.max_rows) if (args.max_rows and nrows > args.max_rows) else slice(0, nrows)
    X_int = d["X_int"][sl].astype(np.float32)
    X_cat = d["X_cat"][sl].astype(np.int64)
    y = d["y"][sl].astype(np.float32)
    _c = np.asarray(cards, dtype=np.int64)
    for j in range(X_cat.shape[1]):
        np.clip(X_cat[:, j], 0, _c[j] - 1, out=X_cat[:, j])
    X_int = np.log1p(np.clip(X_int, 0, None))
    X_int = (X_int - X_int.mean(0)) / (X_int.std(0) + 1e-6)
    n = len(y); print(f"[data] rows={n} feats={X_cat.shape[1]} cache={args.use_cache} frac={args.cache_frac}", flush=True)

    Xi = torch.from_numpy(np.ascontiguousarray(X_int))
    Xc = torch.from_numpy(np.ascontiguousarray(X_cat))
    yc = torch.from_numpy(np.ascontiguousarray(y))
    ntr = int(n * 0.8); perm = np.random.permutation(n)
    tr = torch.from_numpy(perm[:ntr]); te = torch.from_numpy(perm[ntr:])
    bs = args.batch_size

    model = DLRM(cards, args.embedding_dim, Xi.shape[1], list_of_ints(args.tt_rank),
                 args.lr, args.use_cache, args.cache_frac, device)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adagrad(params, lr=args.lr)
    crit = nn.BCELoss()

    def evaluate(idx):
        model.eval(); outs = []; ys = []
        with torch.no_grad():
            for i in range(0, len(idx), bs):
                ib = idx[i:i+bs]
                outs.append(model(Xi[ib].to(device), Xc[ib].to(device)).cpu()); ys.append(yc[ib])
        p = torch.cat(outs).numpy(); yt = torch.cat(ys).numpy()
        try: auc = roc_auc_score(yt, p)
        except ValueError: auc = float("nan")
        return auc

    best_auc, best_ep, wait = 0.0, -1, 0
    populated = False
    t0 = time.time()
    for ep in range(args.epochs):
        model.train()
        sh = tr[torch.randperm(len(tr))]
        for i in range(0, len(sh), bs):
            ib = sh[i:i+bs]
            opt.zero_grad()
            out = model(Xi[ib].to(device), Xc[ib].to(device))
            loss = crit(out, yc[ib].to(device))
            loss.backward(); opt.step()
        # after warmup epochs the LFU frequencies are populated -> materialize the hot-row cache
        if args.use_cache and not populated and ep + 1 >= args.populate_after:
            model.cache_populate(); populated = True
            print(f"[cache] populated after ep{ep}", flush=True)
        auc = evaluate(te)
        hit = model.mean_cache_hit()
        if auc > best_auc + 1e-4: best_auc, best_ep, wait = auc, ep, 0
        else: wait += 1
        print(f"[{'fbtt_cache' if args.use_cache else 'fbtt'}] ep{ep:02d} test_auc={auc:.4f} "
              f"cache_hit={hit:.3f} best={best_auc:.4f}", flush=True)
        if wait >= args.patience: print(f"early stop ep{ep}"); break
    dt = time.time() - t0
    peak = torch.cuda.max_memory_allocated(device) / MB
    tag = f"fbtt_cache(frac{args.cache_frac})" if args.use_cache else "fbtt_nocache"
    line = (f"{os.path.basename(args.npz)} | {tag} | dim={args.embedding_dim} tt={args.tt_rank} | "
            f"nrows={n} | best_test_auc={best_auc:.4f} @ep{best_ep} | train_time={dt:.1f}s | peak={peak:.1f}MB\n")
    print(line.strip())
    os.makedirs(os.path.dirname(args.log_file), exist_ok=True)
    with open(args.log_file, "a") as f:
        f.write(line)


if __name__ == "__main__":
    main()
