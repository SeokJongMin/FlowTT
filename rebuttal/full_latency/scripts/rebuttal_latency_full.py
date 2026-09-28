"""
FULL-dataset multi-hot embedding latency: iterate over EVERY 8192-user mini-batch of the whole
dataset and report MEAN per-iteration latency (vs the prior protocol, which timed ONE sampled
8192-user batch repeated N times). Cardinality = full table; protocol otherwise identical to
rebuttal_multihot.py (single table, CUDA events, data movement excluded -- all per-batch tensors are
pre-staged on the GPU before timing).
"""
import argparse, os
import numpy as np
import torch
from dlrm_models import EmbeddingBagLayer
from dlrm_utils import list_of_ints
MB = 1024 ** 2


def setup_flowtt_buffers(emb, device):
    if hasattr(emb, "cuda_kernel") and hasattr(emb, "set_init_buffer"):
        mg, isz = emb.cuda_kernel.set_l2_limit(device.index)
        buf = torch.zeros((mg, isz), dtype=torch.float32, device=device)
        s12 = torch.zeros((mg,), dtype=torch.int32, device=device)
        lk = torch.zeros((mg,), dtype=torch.int32, device=device)
        ac = torch.zeros((mg,), dtype=torch.int32, device=device)
        emb.set_init_buffer(buf, s12, lk, ac)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--embedding-type", default="flowtt")
    ap.add_argument("--embedding-dim", type=int, default=32)
    ap.add_argument("--tt-rank", default="32,32")
    ap.add_argument("--batch-users", type=int, default=8192)
    ap.add_argument("--warmup-epochs", type=int, default=2, help="full passes over the dataset before timing")
    ap.add_argument("--epochs", type=int, default=5, help="timed full passes over the dataset")
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--max-batches", type=int, default=0, help="0 = all batches")
    ap.add_argument("--drop-last", action="store_true", help="skip final partial batch")
    ap.add_argument("--cache", required=True)
    ap.add_argument("--log-file", default="rebuttal_results/latency_full.txt")
    args = ap.parse_args()
    device = torch.device("cuda:0")

    d = np.load(args.cache)
    indices, offsets, card = d["indices"], d["offsets"], int(d["n_movies"])
    avg_bag = float(d["avg_bag"]) if "avg_bag" in d.files else 0.0
    n_users = len(offsets) - 1
    bs = args.batch_users

    is_int32 = args.embedding_type.startswith("flowtt") or args.embedding_type == "fbttrec"
    idx_dtype = torch.int32 if is_int32 else torch.long
    idx_all = torch.from_numpy(indices).to(device).to(idx_dtype).contiguous()
    off_all = torch.from_numpy(offsets).to(device).to(torch.int64)

    # Pre-stage every mini-batch on the GPU (offsets rebased to 0 per batch) -> timing excludes I/O.
    batches = []
    u = 0
    while u < n_users:
        u2 = min(u + bs, n_users)
        if args.drop_last and (u2 - u) < bs:
            break
        o0 = off_all[u]; o1 = off_all[u2]
        b_idx = idx_all[o0:o1].contiguous()
        b_off = (off_all[u:u2 + 1] - o0).contiguous()
        batches.append((b_idx, b_off))
        u = u2
    if args.max_batches and len(batches) > args.max_batches:
        batches = batches[:args.max_batches]
    n_batches = len(batches)

    emb = EmbeddingBagLayer.create_embedding_bag(
        embedding_type=args.embedding_type, num_embeddings=card, embedding_dim=args.embedding_dim,
        embedding_op="sum", tt_ranks=list_of_ints(args.tt_rank), learning_rate=0.01, device=device)
    emb.train(args.train)
    setup_flowtt_buffers(emb, device)
    grad = None

    def fwd(bi, bo):
        return emb(bi, bo)
    def step(bi, bo):
        nonlocal grad
        out = emb(bi, bo)
        if grad is None or grad.shape != out.shape:
            grad = torch.randn_like(out) * 1e-6
        out.backward(grad)
        for p in emb.parameters():
            p.grad = None

    s = torch.cuda.Event(enable_timing=True); e = torch.cuda.Event(enable_timing=True)
    n_iters = args.epochs * n_batches
    if args.train:
        for _ in range(args.warmup_epochs):
            for bi, bo in batches: step(bi, bo)
        torch.cuda.synchronize(device); s.record()
        for _ in range(args.epochs):
            for bi, bo in batches: step(bi, bo)
        e.record()
    else:
        with torch.no_grad():
            for _ in range(args.warmup_epochs):
                for bi, bo in batches: fwd(bi, bo)
            torch.cuda.synchronize(device); s.record()
            for _ in range(args.epochs):
                for bi, bo in batches: fwd(bi, bo)
            e.record()
    torch.cuda.synchronize(device)
    total = s.elapsed_time(e)
    t = total / n_iters
    peak = torch.cuda.max_memory_allocated(device) / MB
    mode = "train" if args.train else "inf"
    epoch_ms = total / args.epochs
    line = (f"{args.embedding_type} | {mode} | card={card} avg_bag={avg_bag:.0f} "
            f"users={n_users} n_batch={n_batches} d{args.embedding_dim} r{args.tt_rank} | "
            f"mean/iter={t:.3f}ms epoch={epoch_ms:.1f}ms peak={peak:.1f}MB\n")
    print(line.strip(), flush=True)
    os.makedirs(os.path.dirname(args.log_file), exist_ok=True)
    with open(args.log_file, "a") as f:
        f.write(line)


if __name__ == "__main__":
    main()
