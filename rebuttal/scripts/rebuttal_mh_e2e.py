"""
Reviewer B.1 follow-up (item High#1): end-to-end DLRM step on a REAL multi-hot dataset.

The headline end-to-end win (1106 vs 1537/1940 ms) was on SYNTHETIC Meta. Industrial DLRM has
MANY embedding features (Meta-240/480/788), which is why the embedding dominates the forward.
This builds the SAME full-DLRM structure with F embedding features whose indices come from a
REAL multi-hot trace (MovieLens-25M / Amazon), a realistic Meta-sized MLP (bottom 256,512 /
top 512,256,128,1), and times the WHOLE training step (fwd+bwd+opt, compute-only, data resident,
CUDA events). Real data + many tables + realistic MLP => embedding dominates as in production,
and we measure whether FlowTT's embedding win transfers to the end-to-end step on real data.
Reports per-method end-to-end step time, forward-only time, embedding fraction of the forward.
"""
import argparse, os
import numpy as np
import torch
import torch.nn as nn
from dlrm_models import EmbeddingBagLayer
from dlrm_utils import list_of_ints
MB = 1024 ** 2


def build_embeddings(etype, n_items, dim, ranks, F, device):
    embs = nn.ModuleList()
    sample = None
    for _ in range(F):
        e = EmbeddingBagLayer.create_embedding_bag(
            embedding_type=etype, num_embeddings=n_items, embedding_dim=dim,
            embedding_op="sum", tt_ranks=ranks, learning_rate=0.01, device=device).to(device)
        embs.append(e)
        if sample is None and hasattr(e, "cuda_kernel"):
            sample = e
    # FlowTT: all features share one on-chip buffer (mirrors tt_emb_perf / the real DLRM)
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


class MHDLRM(nn.Module):
    def __init__(self, etype, n_items, dim, ranks, F, n_dense, device):
        super().__init__()
        self.device = device
        self.F = F
        self.embs = build_embeddings(etype, n_items, dim, ranks, F, device)
        self.bottom = nn.Sequential(
            nn.Linear(n_dense, 256), nn.ReLU(), nn.Linear(256, 512), nn.ReLU(),
            nn.Linear(512, dim), nn.ReLU()).to(device)
        self.top = nn.Sequential(
            nn.Linear((F + 1) * dim, 512), nn.ReLU(), nn.Linear(512, 256), nn.ReLU(),
            nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 1)).to(device)

    def emb_forward(self, idx, off):
        return torch.cat([e(idx, off) for e in self.embs], dim=1)

    def forward(self, x_dense, idx, off):
        b = self.bottom(x_dense)
        e = self.emb_forward(idx, off)
        z = torch.cat([b, e], dim=1)
        return self.top(z).squeeze(1)


def timeit(fn, device, warmup, iters):
    s = torch.cuda.Event(enable_timing=True); e = torch.cuda.Event(enable_timing=True)
    for _ in range(warmup): fn()
    torch.cuda.synchronize(device); s.record()
    for _ in range(iters): fn()
    e.record(); torch.cuda.synchronize(device)
    return s.elapsed_time(e) / iters


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--embedding-type", default="flowtt")
    ap.add_argument("--embedding-dim", type=int, default=32)
    ap.add_argument("--tt-rank", default="32,32")
    ap.add_argument("--n-features", type=int, default=128)
    ap.add_argument("--n-dense", type=int, default=13)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--cache", default="/data/sjm/ml25m_multihot_batch.npz")
    ap.add_argument("--tag", default="movielens")
    ap.add_argument("--log-file", default="rebuttal_results/mh_e2e.txt")
    args = ap.parse_args()
    device = torch.device("cuda:0")

    d = np.load(args.cache)
    indices, offsets, n_items = d["indices"], d["offsets"], int(d["n_movies"])
    B = len(offsets) - 1
    idx_dtype = torch.int32 if (args.embedding_type.startswith("flowtt") or args.embedding_type == "fbttrec") else torch.long
    idx = torch.from_numpy(indices).to(device).to(idx_dtype).contiguous()
    off = torch.from_numpy(offsets).to(device).to(torch.int64)
    x_dense = torch.randn(B, args.n_dense, device=device)
    y = (torch.rand(B, device=device) > 0.5).float()
    print(f"[data] {args.tag} F={args.n_features} n_items={n_items} batch={B} type={args.embedding_type}", flush=True)

    model = MHDLRM(args.embedding_type, n_items, args.embedding_dim,
                   list_of_ints(args.tt_rank), args.n_features, args.n_dense, device)
    opt = torch.optim.Adagrad([p for p in model.parameters() if p.requires_grad], lr=0.01)
    crit = nn.BCEWithLogitsLoss()

    def full_step():
        model.train(); opt.zero_grad()
        loss = crit(model(x_dense, idx, off), y); loss.backward(); opt.step()

    def fwd_only():
        model.eval()
        with torch.no_grad():
            return model(x_dense, idx, off)

    def emb_only():
        model.eval()
        with torch.no_grad():
            return model.emb_forward(idx, off)

    t_full = timeit(full_step, device, args.warmup, args.iters)
    t_fwd = timeit(fwd_only, device, args.warmup, args.iters)
    t_emb = timeit(emb_only, device, args.warmup, args.iters)
    frac = 100.0 * t_emb / t_fwd
    peak = torch.cuda.max_memory_allocated(device) / MB
    line = (f"{args.tag} | {args.embedding_type} | F={args.n_features} n_items={n_items} batch={B} | "
            f"e2e_step={t_full:.2f}ms fwd={t_fwd:.2f}ms emb_fwd={t_emb:.2f}ms emb_frac={frac:.1f}% | peak={peak:.0f}MB\n")
    print(line.strip())
    os.makedirs(os.path.dirname(args.log_file), exist_ok=True)
    with open(args.log_file, "a") as f:
        f.write(line)


if __name__ == "__main__":
    main()
