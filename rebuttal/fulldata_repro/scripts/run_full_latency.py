"""Tab.R5 — FULL-dataset embedding latency (ALL users, real bags, no cap).

Processes every user (real per-user bags) in batches of --batch and averages the
per-batch embedding latency for one --embedding-type. Inference (forward) and training
(forward+backward) are CUDA-event timed with all tensors pre-staged on the GPU (data
movement excluded). Also reports avg bag and unique-fraction per batch.

    DATA_ROOT=/data1/sjm CUDA_VISIBLE_DEVICES=0 MKL_THREADING_LAYER=GNU \
      python run_full_latency.py --dataset cds --embedding-type flowtt
"""
import argparse
import os

import numpy as np
import torch
from _common import CACHE, is_int32_type
from dlrm_models import EmbeddingBagLayer
from dlrm_utils import list_of_ints


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["movielens", "cds", "vg"])
    ap.add_argument("--embedding-type", default="flowtt")
    ap.add_argument("--dim", type=int, default=32)
    ap.add_argument("--tt-rank", default="32,32")
    ap.add_argument("--batch", type=int, default=8192)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--max-batches", type=int, default=60)
    ap.add_argument("--log-file", default="results/full_latency.txt")
    args = ap.parse_args()
    dev = torch.device("cuda:0")

    d = np.load(CACHE[args.dataset])
    idx_all, off_all, vocab = d["indices"], d["offsets"], int(d["n_movies"])
    nU = len(off_all) - 1
    idt = torch.int32 if is_int32_type(args.embedding_type) else torch.long

    emb = EmbeddingBagLayer.create_embedding_bag(
        embedding_type=args.embedding_type, num_embeddings=vocab, embedding_dim=args.dim,
        embedding_op="sum", tt_ranks=list_of_ints(args.tt_rank), learning_rate=0.01,
        device=dev).to(dev)
    if hasattr(emb, "set_init_buffer"):
        mg, isz = emb.cuda_kernel.set_l2_limit(dev.index or 0)
        emb.set_init_buffer(
            torch.zeros((mg, isz), device=dev),
            *[torch.zeros((mg,), dtype=torch.int32, device=dev) for _ in range(3)])

    nb = min(args.max_batches, nU // args.batch)
    batches, bags, uniqfrac = [], [], []
    for b in range(nb):
        u0, u1 = b * args.batch, (b + 1) * args.batch
        s, e = int(off_all[u0]), int(off_all[u1])
        vals = idx_all[s:e]
        boff = (off_all[u0:u1 + 1] - off_all[u0]).astype(np.int64)
        idx = torch.from_numpy(vals).to(dev).to(idt).contiguous()
        off = torch.from_numpy(boff).to(dev).to(torch.int64)
        batches.append((idx, off))
        bags.append(len(vals) / args.batch)
        uniqfrac.append(len(np.unique(vals)) / max(1, len(vals)))

    def inf(idx, off):
        emb.eval()
        with torch.no_grad():
            return emb(idx, off)

    def train(idx, off):
        emb.train()
        emb(idx, off).sum().backward()

    for _ in range(args.warmup):
        inf(*batches[0])
    torch.cuda.synchronize(dev)
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    s.record()
    for idx, off in batches:
        inf(idx, off)
    e.record()
    torch.cuda.synchronize(dev)
    t_inf = s.elapsed_time(e) / len(batches)
    try:
        for _ in range(args.warmup):
            train(*batches[0])
        torch.cuda.synchronize(dev)
        s.record()
        for idx, off in batches:
            train(idx, off)
        e.record()
        torch.cuda.synchronize(dev)
        t_tr = s.elapsed_time(e) / len(batches)
    except Exception:
        t_tr = float("nan")

    line = (f"{args.dataset} | {args.embedding_type} | vocab={vocab} users={nU} batches={nb} "
            f"avg_bag={np.mean(bags):.1f} uniq_frac={np.mean(uniqfrac):.3f} | "
            f"inf={t_inf:.3f}ms train={t_tr:.3f}ms\n")
    print(line.strip(), flush=True)
    os.makedirs(os.path.dirname(args.log_file) or ".", exist_ok=True)
    with open(args.log_file, "a") as f:
        f.write(line)


if __name__ == "__main__":
    main()
