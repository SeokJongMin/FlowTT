"""
Reviewer B.1 (item #2): end-to-end DLRM where each feature is a DIFFERENT real multi-hot table
(no replication). We load F per-category Amazon multi-hot batches (each its own cardinality/bag
size), build one embedding per feature, and time the whole training step (compute-only). This
answers "Tab.R3b replicated one table" — here the F features are genuinely different real tables.
"""
import argparse, os, glob
import numpy as np
import torch
import torch.nn as nn
from dlrm_models import EmbeddingBagLayer
from dlrm_utils import list_of_ints
MB = 1024 ** 2


def build_embeddings(etype, cards, dim, ranks, device):
    embs = nn.ModuleList()
    sample = None
    for c in cards:
        e = EmbeddingBagLayer.create_embedding_bag(
            embedding_type=etype, num_embeddings=int(c), embedding_dim=dim,
            embedding_op="sum", tt_ranks=ranks, learning_rate=0.01, device=device).to(device)
        embs.append(e)
        if sample is None and hasattr(e, "cuda_kernel"):
            sample = e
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


class MultiDLRM(nn.Module):
    def __init__(self, etype, cards, dim, ranks, n_dense, device):
        super().__init__()
        self.device = device; self.F = len(cards)
        self.embs = build_embeddings(etype, cards, dim, ranks, device)
        self.bottom = nn.Sequential(nn.Linear(n_dense, 256), nn.ReLU(),
                                    nn.Linear(256, 512), nn.ReLU(), nn.Linear(512, dim), nn.ReLU()).to(device)
        self.top = nn.Sequential(nn.Linear((self.F + 1) * dim, 512), nn.ReLU(),
                                 nn.Linear(512, 256), nn.ReLU(), nn.Linear(256, 128), nn.ReLU(),
                                 nn.Linear(128, 1)).to(device)

    def emb_forward(self, idxs, offs):
        return torch.cat([e(idxs[j], offs[j]) for j, e in enumerate(self.embs)], dim=1)

    def forward(self, x_dense, idxs, offs):
        b = self.bottom(x_dense)
        e = self.emb_forward(idxs, offs)
        return self.top(torch.cat([b, e], dim=1)).squeeze(1)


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
    ap.add_argument("--n-dense", type=int, default=13)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--cache-glob", default="/data/sjm/cat_*_multihot_batch.npz")
    ap.add_argument("--max-feats", type=int, default=16)
    ap.add_argument("--log-file", default="rebuttal_results/mh_e2e_multi.txt")
    args = ap.parse_args()
    device = torch.device("cuda:0")

    files = sorted(glob.glob(args.cache_glob))[:args.max_feats]
    int32 = args.embedding_type.startswith("flowtt") or args.embedding_type == "fbttrec"
    idt = torch.int32 if int32 else torch.long
    cards, idxs, offs = [], [], []
    B = None
    for f in files:
        d = np.load(f)
        cards.append(int(d["n_movies"]))
        idxs.append(torch.from_numpy(d["indices"]).to(device).to(idt).contiguous())
        offs.append(torch.from_numpy(d["offsets"]).to(device).to(torch.int64))
        b = len(d["offsets"]) - 1
        B = b if B is None else min(B, b)
    # all category batches were built with the same BATCH_USERS=8192, so B is uniform
    x_dense = torch.randn(B, args.n_dense, device=device)
    y = (torch.rand(B, device=device) > 0.5).float()
    print(f"[data] F={len(cards)} feats cards={cards} batch={B} type={args.embedding_type}", flush=True)

    model = MultiDLRM(args.embedding_type, cards, args.embedding_dim, list_of_ints(args.tt_rank),
                      args.n_dense, device)
    opt = torch.optim.Adagrad([p for p in model.parameters() if p.requires_grad], lr=0.01)
    crit = nn.BCEWithLogitsLoss()

    def full_step():
        model.train(); opt.zero_grad()
        loss = crit(model(x_dense, idxs, offs), y); loss.backward(); opt.step()

    def fwd_only():
        model.eval()
        with torch.no_grad(): return model(x_dense, idxs, offs)

    def emb_only():
        model.eval()
        with torch.no_grad(): return model.emb_forward(idxs, offs)

    t_full = timeit(full_step, device, args.warmup, args.iters)
    t_fwd = timeit(fwd_only, device, args.warmup, args.iters)
    t_emb = timeit(emb_only, device, args.warmup, args.iters)
    frac = 100.0 * t_emb / t_fwd
    peak = torch.cuda.max_memory_allocated(device) / MB
    line = (f"multi-{len(cards)}feat | {args.embedding_type} | batch={B} | "
            f"e2e_step={t_full:.2f}ms fwd={t_fwd:.2f}ms emb_fwd={t_emb:.2f}ms emb_frac={frac:.1f}% | peak={peak:.0f}MB\n")
    print(line.strip())
    os.makedirs(os.path.dirname(args.log_file), exist_ok=True)
    with open(args.log_file, "a") as f:
        f.write(line)


if __name__ == "__main__":
    main()
