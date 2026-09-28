"""
Reviewer B1: End-to-end DLRM latency + embedding fraction.

Builds the full DLRM (bottom MLP -> per-feature embeddings -> concat -> top MLP)
and times, on a FIXED on-device synthetic batch (no data-loader I/O noise):
  - embedding-stage time (sum of per-feature embedding calls)
  - full forward time
  - full forward+backward (train step) time
for each embedding method. Reports embedding fraction of the full model and the
implied system-level speedup of FlowTT vs each baseline.
"""
import argparse, os, time
import numpy as np
import torch
import torch.nn as nn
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
        self.bottom = nn.Sequential(nn.Linear(n_dense, 256), nn.ReLU(),
                                    nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, dim), nn.ReLU()).to(device)
        top_in = dim * (len(cards) + 1)
        self.top = nn.Sequential(nn.Linear(top_in, 512), nn.ReLU(), nn.Linear(512, 256),
                                 nn.ReLU(), nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 1)).to(device)
        self.device = device

    def embed(self, x_cat, offs):
        return [e(x_cat[:, j].to(self.idx_dtype).contiguous(), offs) for j, e in enumerate(self.embs)]

    def forward(self, x_int, x_cat, offs):
        parts = [self.bottom(x_int)] + self.embed(x_cat, offs)
        return torch.sigmoid(self.top(torch.cat(parts, dim=1))).squeeze(1)


def timed(fn, iters, device):
    torch.cuda.synchronize(device)
    s = torch.cuda.Event(enable_timing=True); e = torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        fn()
    e.record(); torch.cuda.synchronize(device)
    return s.elapsed_time(e) / iters


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--embedding-type", default="flowtt")
    ap.add_argument("--num-sparse-features", type=int, default=240)
    ap.add_argument("--embedding-dim", type=int, default=32)
    ap.add_argument("--tt-rank", default="32,32")
    ap.add_argument("--batch-size", type=int, default=8192)
    ap.add_argument("--n-dense", type=int, default=13)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--log-file", default="rebuttal_results/end2end.txt")
    ap.add_argument("--npz", default="", help="real npz (counts + real index batch); else synthetic Meta")
    ap.add_argument("--tag", default="meta")
    args = ap.parse_args()
    device = torch.device("cuda:0")
    torch.manual_seed(0); np.random.seed(0)

    b = args.batch_size
    if args.npz:
        d = np.load(args.npz)
        cards = [max(1, int(c)) for c in d["counts"].tolist()]
        args.num_sparse_features = len(cards)
        args.n_dense = d["X_int"].shape[1]
        xc = d["X_cat"][:b].astype(np.int64)          # real index distribution -> real sharing
        xi = d["X_int"][:b].astype(np.float32)
        x_cat = torch.from_numpy(xc).to(device)
        x_int = torch.from_numpy(np.log1p(np.clip(xi, 0, None))).to(device)
    else:
        card = torch.load("/data/sjm/ecorec/dlrm_pt/2022/splits/num_indices_per_key.pt",
                          map_location="cpu", weights_only=False)
        cards = [max(1, int(card[f"f{i}"])) for i in range(args.num_sparse_features)]
        x_int = torch.randn(b, args.n_dense, device=device)
        x_cat = torch.stack([torch.randint(0, c, (b,), device=device, dtype=torch.int64) for c in cards], dim=1)
    model = DLRM(cards, args.embedding_type, args.embedding_dim, args.n_dense,
                 list_of_ints(args.tt_rank), 0.01, device)
    offs = torch.arange(b + 1, device=device, dtype=torch.long)
    grad = torch.rand(b, device=device)

    def fwd():
        with torch.no_grad(): return model(x_int, x_cat, offs)
    def emb_only():
        with torch.no_grad(): _ = model.embed(x_cat, offs)
    def train_step():
        out = model(x_int, x_cat, offs); out.backward(grad)
        for p in model.parameters():
            p.grad = None

    for _ in range(args.warmup): fwd()
    for _ in range(args.warmup): train_step()
    torch.cuda.synchronize(device)

    t_emb = timed(emb_only, args.iters, device)
    t_fwd = timed(fwd, args.iters, device)
    t_train = timed(train_step, args.iters, device)
    peak = torch.cuda.max_memory_allocated(device) / MB
    frac = 100.0 * t_emb / t_fwd if t_fwd else 0.0
    line = (f"[{args.tag}] {args.embedding_type} | n_feat={args.num_sparse_features} bs={b} "
            f"d{args.embedding_dim} r{args.tt_rank} | emb_only={t_emb:.3f}ms "
            f"full_fwd={t_fwd:.3f}ms emb_frac={frac:.1f}% train_step={t_train:.3f}ms peak={peak:.1f}MB\n")
    print(line.strip())
    os.makedirs(os.path.dirname(args.log_file), exist_ok=True)
    with open(args.log_file, "a") as f:
        f.write(line)


if __name__ == "__main__":
    main()
