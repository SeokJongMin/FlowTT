"""
Reviewer C1: Is model accuracy preserved with TT (FlowTT) embeddings vs dense?

Self-contained single-GPU DLRM trainer. Builds one EmbeddingBag per sparse
feature via the SAME factory used by the system (create_embedding_bag), so
'pytorch' = dense and 'flowtt' = TT execute the real kernels. Trains to
convergence on an 80/20 split and reports best held-out test AUC.

FlowTT is mathematically a standard TT-Rec embedding (an execution optimization),
so dense-vs-flowtt AUC parity demonstrates that TT compression preserves accuracy.
"""
import argparse, os, time
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from dlrm_models import EmbeddingBagLayer
from dlrm_utils import list_of_ints

MB = 1024 ** 2


def build_embeddings(cards, etype, dim, tt_ranks, lr, device):
    embs = nn.ModuleList()
    sample = None
    for c in cards:
        e = EmbeddingBagLayer.create_embedding_bag(
            embedding_type=etype, num_embeddings=int(c), embedding_dim=dim,
            embedding_op="sum", tt_ranks=tt_ranks, learning_rate=lr, device=device)
        embs.append(e)
        if sample is None and hasattr(e, "cuda_kernel"):
            sample = e
    # FlowTT requires shared on-chip buffers (mirror tt_emb_perf.build_keyed_embeddings)
    if sample is not None and hasattr(sample, "set_init_buffer"):
        mg, isz = sample.cuda_kernel.set_l2_limit(device.index)
        buf = torch.zeros((mg, isz), dtype=torch.float32, device=device)
        s12 = torch.zeros((mg,), dtype=torch.int32, device=device)
        lk = torch.zeros((mg,), dtype=torch.int32, device=device)
        ac = torch.zeros((mg,), dtype=torch.int32, device=device)
        for e in embs:
            if hasattr(e, "set_init_buffer"):
                e.set_init_buffer(buf, s12, lk, ac)
    return embs


class DLRM(nn.Module):
    def __init__(self, cards, etype, dim, n_dense, tt_ranks, lr, device):
        super().__init__()
        self.is_tt = etype != "pytorch"
        self.idx_dtype = torch.int32 if (etype.startswith("flowtt") or etype == "fbttrec") else torch.long
        self.embs = build_embeddings(cards, etype, dim, tt_ranks, lr, device)
        self.n_feat = len(cards)
        self.bottom = nn.Sequential(
            nn.Linear(n_dense, 128), nn.ReLU(), nn.Linear(128, dim), nn.ReLU()).to(device)
        top_in = dim * (self.n_feat + 1)
        self.top = nn.Sequential(
            nn.Linear(top_in, 256), nn.ReLU(),
            nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 1)).to(device)
        self.device = device

    def forward(self, x_int, x_cat):
        # x_cat: (batch, n_feat) int ; x_int: (batch, n_dense) float
        b = x_int.shape[0]
        parts = [self.bottom(x_int)]
        offs = torch.arange(b + 1, device=self.device, dtype=torch.long)
        for j, e in enumerate(self.embs):
            col = x_cat[:, j].to(self.idx_dtype).contiguous()
            if self.is_tt:
                out = e(col, offs)
            else:
                out = e(col, offs[:-1] if not getattr(e, 'include_last_offset', True) else offs)
            parts.append(out)
        z = torch.cat(parts, dim=1)
        return torch.sigmoid(self.top(z)).squeeze(1)


def run_training(args, device, X_int, X_cat, y, cards):
    """CPU-resident data; batches streamed to GPU each step (handles >100M rows)."""
    Xi = torch.from_numpy(np.ascontiguousarray(X_int))   # shares numpy buffer, stays on CPU
    Xc = torch.from_numpy(np.ascontiguousarray(X_cat))
    yc = torch.from_numpy(np.ascontiguousarray(y))
    n = len(y); ntr = int(n * 0.8)
    perm = np.random.permutation(n)
    tr = torch.from_numpy(perm[:ntr]); te = torch.from_numpy(perm[ntr:])
    bs = args.batch_size
    model = DLRM(cards, args.embedding_type, args.embedding_dim,
                 Xi.shape[1], list_of_ints(args.tt_rank), args.lr, device)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adagrad(params, lr=args.lr) if params else None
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
        ll = float(nn.functional.binary_cross_entropy(torch.from_numpy(p), torch.from_numpy(yt)))
        return auc, ll

    best_auc, best_ep, wait = 0.0, -1, 0
    t0 = time.time()
    for ep in range(args.epochs):
        model.train()
        sh = tr[torch.randperm(len(tr))]
        for i in range(0, len(sh), bs):
            ib = sh[i:i+bs]
            if opt: opt.zero_grad()
            out = model(Xi[ib].to(device), Xc[ib].to(device))
            loss = crit(out, yc[ib].to(device))
            loss.backward()
            if opt: opt.step()
        auc, ll = evaluate(te)
        if auc > best_auc + 1e-4: best_auc, best_ep, wait = auc, ep, 0
        else: wait += 1
        print(f"[{args.embedding_type}] ep{ep:02d} test_auc={auc:.4f} test_ll={ll:.4f} best={best_auc:.4f}", flush=True)
        if wait >= args.patience: print(f"early stop at ep{ep}"); break
    dt = time.time() - t0
    peak = torch.cuda.max_memory_allocated(device) / MB
    src = (os.path.basename(args.day_files.split(",")[0]) + f"x{len(args.day_files.split(','))}days"
           if args.day_files else os.path.basename(args.npz))
    line = (f"{src} | {args.embedding_type} | dim={args.embedding_dim} tt={args.tt_rank} | "
            f"nrows={n} | best_test_auc={best_auc:.4f} @ep{best_ep} | train_time={dt:.1f}s | peak={peak:.1f}MB\n")
    print(line.strip())
    os.makedirs(os.path.dirname(args.log_file), exist_ok=True)
    with open(args.log_file, "a") as f:
        f.write(line)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", default="")
    ap.add_argument("--embedding-type", default="pytorch")
    ap.add_argument("--embedding-dim", type=int, default=32)
    ap.add_argument("--tt-rank", default="32,32")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--log-file", default="rebuttal_results/accuracy.txt")
    ap.add_argument("--teacher", action="store_true",
                    help="replace random labels with a learnable neutral per-index additive teacher signal")
    ap.add_argument("--teacher-noise", type=float, default=0.4)
    ap.add_argument("--max-rows", type=int, default=0, help="subsample first N rows (0=all)")
    ap.add_argument("--day-files", default="", help="comma-sep terabyte day_X_reordered.npz files (raw column format)")
    ap.add_argument("--counts-npz", default="/data/sjm/criteo_terabyte/train_fea_count.npz")
    args = ap.parse_args()
    device = torch.device("cuda:0")
    torch.manual_seed(0); np.random.seed(0)

    if args.day_files:
        files = args.day_files.split(",")
        cards = np.load(args.counts_npz)["counts"].astype(np.int32).tolist()
        ys, xis, xcs = [], [], []
        for f in files:
            dd = np.load(f)  # lazy; one column loaded at a time
            nr = dd["y"].shape[0]
            if args.max_rows: nr = min(nr, args.max_rows)
            ys.append(dd["y"][:nr].astype(np.float32))
            xis.append(dd["X_int"][:nr].astype(np.float32))
            xc = np.empty((nr, 26), dtype=np.int32)
            for i in range(26):
                # clamp to valid range [0, card-1]; a few full-day indices exceed the
                # stored counts (assert/illegal-access for dense & EcoRec otherwise).
                xc[:, i] = np.clip(dd[f"X_cat_{i}"][:nr], 0, cards[i] - 1)
            xcs.append(xc)
            print(f"[data] loaded {os.path.basename(f)} rows={nr}", flush=True)
        y = np.concatenate(ys); X_int = np.concatenate(xis); X_cat = np.concatenate(xcs)
        del ys, xis, xcs
        print(f"[data] total rows={len(y)} pos_rate={y.mean():.4f}")
        # log1p-normalize dense, then go straight to split (skip the .npz path below)
        X_int = np.log1p(np.clip(X_int, 0, None)); X_int = (X_int - X_int.mean(0)) / (X_int.std(0) + 1e-6)
        return run_training(args, device, X_int, X_cat, y, cards)

    d = np.load(args.npz)
    cards = d["counts"].tolist()
    nrows = d["y"].shape[0]
    if args.max_rows and nrows > args.max_rows:
        # contiguous head slice (Criteo is time-ordered); keeps memory bounded
        sl = slice(0, args.max_rows)
        X_int = d["X_int"][sl].astype(np.float32)
        X_cat = d["X_cat"][sl].astype(np.int64)
        y = d["y"][sl].astype(np.float32)
        print(f"[data] using {args.max_rows}/{nrows} rows")
    else:
        X_int = d["X_int"].astype(np.float32)
        X_cat = d["X_cat"].astype(np.int64)
        y = d["y"].astype(np.float32)
    # clamp any index >= cardinality (avoids device-side asserts)
    _c = np.asarray(cards, dtype=np.int64)
    for j in range(X_cat.shape[1]):
        np.clip(X_cat[:, j], 0, _c[j] - 1, out=X_cat[:, j])
    # log1p-normalize dense
    X_int = np.log1p(np.clip(X_int, 0, None))
    mu, sd = X_int.mean(0, keepdims=True), X_int.std(0, keepdims=True) + 1e-6
    X_int = (X_int - mu) / sd
    if args.teacher:
        # Neutral per-index additive teacher: y = Bernoulli(sigmoid(sum_j latent_j[idx] + dense.w)).
        # A dense table can represent latent_j exactly (dim>=1); TT must approximate it via
        # low-rank factorization -> a genuine, dense-favouring capacity test.
        rng = np.random.RandomState(123)
        n = len(y)
        logit = np.zeros(n, dtype=np.float64)
        F = X_cat.shape[1]
        for j in range(F):
            latent = rng.randn(int(cards[j]) + 1).astype(np.float64)
            logit += latent[X_cat[:, j]] / np.sqrt(F)
        w = rng.randn(X_int.shape[1]) / np.sqrt(X_int.shape[1])
        logit += X_int @ w
        logit = (logit - logit.mean()) / (logit.std() + 1e-9)
        logit += args.teacher_noise * rng.randn(n)
        prob = 1.0 / (1.0 + np.exp(-logit))
        y = (rng.rand(n) < prob).astype(np.float32)
        print(f"[teacher] pos_rate={y.mean():.3f}")
    return run_training(args, device, X_int, X_cat, y, cards)


if __name__ == "__main__":
    main()
