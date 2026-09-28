"""Tab.R3b — End-to-end full-DLRM step on a FULL-dataset batch (real bags, no cap).

Builds the SAME full-DLRM structure (bottom MLP -> F real embedding tables -> concat ->
top MLP) used in the paper, with indices taken from the FULL real trace: the first
--batch users with their REAL per-user bags (no sampling, no MAX_BAG cap). Times the whole
training step (fwd+bwd+opt), forward-only, and embedding-only with CUDA events.

    DATA_ROOT=/data1/sjm CUDA_VISIBLE_DEVICES=0 MKL_THREADING_LAYER=GNU \
      python run_full_e2e.py --dataset cds --embedding-type flowtt --n-features 1
"""
import argparse
import os

import numpy as np
import torch
import torch.nn as nn
from _common import CACHE, is_int32_type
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
    if sample is not None and hasattr(sample, "set_init_buffer"):
        mg, isz = sample.cuda_kernel.set_l2_limit(device.index or 0)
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
        return self.top(torch.cat([b, e], dim=1)).squeeze(1)


def timeit(fn, device, warmup, iters):
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize(device)
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    torch.cuda.synchronize(device)
    return s.elapsed_time(e) / iters


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["movielens", "cds", "vg"])
    ap.add_argument("--embedding-type", default="flowtt")
    ap.add_argument("--embedding-dim", type=int, default=32)
    ap.add_argument("--tt-rank", default="32,32")
    ap.add_argument("--n-features", type=int, default=1)
    ap.add_argument("--n-dense", type=int, default=13)
    ap.add_argument("--batch", type=int, default=8192)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--log-file", default="results/full_e2e.txt")
    args = ap.parse_args()
    device = torch.device("cuda:0")

    d = np.load(CACHE[args.dataset])
    idx_all, off_all, n_items = d["indices"], d["offsets"], int(d["n_movies"])
    B = args.batch
    s, e = int(off_all[0]), int(off_all[B])
    vals = idx_all[s:e]
    boff = (off_all[0:B + 1] - off_all[0]).astype(np.int64)
    idt = torch.int32 if is_int32_type(args.embedding_type) else torch.long
    idx = torch.from_numpy(vals).to(device).to(idt).contiguous()
    off = torch.from_numpy(boff).to(device).to(torch.int64)
    x_dense = torch.randn(B, args.n_dense, device=device)
    y = (torch.rand(B, device=device) > 0.5).float()
    real_bag = len(vals) / B
    print(f"[data] {args.dataset} F={args.n_features} n_items={n_items} batch={B} "
          f"real_bag={real_bag:.1f} type={args.embedding_type}", flush=True)

    model = MHDLRM(args.embedding_type, n_items, args.embedding_dim,
                   list_of_ints(args.tt_rank), args.n_features, args.n_dense, device)
    opt = torch.optim.Adagrad([p for p in model.parameters() if p.requires_grad], lr=0.01)
    crit = nn.BCEWithLogitsLoss()

    def full_step():
        model.train()
        opt.zero_grad()
        loss = crit(model(x_dense, idx, off), y)
        loss.backward()
        opt.step()

    def fwd_only():
        model.eval()
        with torch.no_grad():
            return model(x_dense, idx, off)

    def emb_only():
        model.eval()
        with torch.no_grad():
            return model.emb_forward(idx, off)

    def emb_train():       # embedding forward + backward (its contribution to the training step)
        model.train()
        opt.zero_grad()
        model.emb_forward(idx, off).sum().backward()

    t_full = timeit(full_step, device, args.warmup, args.iters)
    t_fwd = timeit(fwd_only, device, args.warmup, args.iters)
    t_emb = timeit(emb_only, device, args.warmup, args.iters)
    t_emb_tr = timeit(emb_train, device, args.warmup, args.iters)
    frac = 100.0 * t_emb / t_fwd               # embedding share of the forward
    frac_step = 100.0 * t_emb_tr / t_full      # embedding (fwd+bwd) share of the full training step
    peak = torch.cuda.max_memory_allocated(device) / MB
    line = (f"{args.dataset} | {args.embedding_type} | F={args.n_features} n_items={n_items} "
            f"batch={B} real_bag={real_bag:.1f} | e2e_step={t_full:.2f}ms fwd={t_fwd:.2f}ms "
            f"emb_fwd={t_emb:.2f}ms emb_train={t_emb_tr:.2f}ms emb_frac_fwd={frac:.1f}% "
            f"emb_frac_step={frac_step:.1f}% | peak={peak:.0f}MB\n")
    print(line.strip())
    os.makedirs(os.path.dirname(args.log_file) or ".", exist_ok=True)
    with open(args.log_file, "a") as f:
        f.write(line)


if __name__ == "__main__":
    main()
