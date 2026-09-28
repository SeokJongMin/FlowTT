"""Fig.R3 — batch-size scaling on FULL data (ALL users, real bags).

For one --embedding-type, sweeps batch size on the full user pool. At each batch it
reports prefix-sharing stats (dup-reuse, avg prefix-group, prefix-saving) and CUDA-event
latency (inference + training). As batch grows, more users => more shared prefixes =>
duplicate-reuse rises and FlowTT's advantage over EcoRec grows (paper Fig.9 on real data).

NOTE: --minbag 1 --maxbag huge => ALL users with their real bags (the all-users protocol).
Run flowtt + ecorec across batches to form the FlowTT/EcoRec speedup curve.

    DATA_ROOT=/data1/sjm CUDA_VISIBLE_DEVICES=0 MKL_THREADING_LAYER=GNU \
      python run_batch_sweep.py --dataset cds --embedding-type flowtt \
        --minbag 1 --maxbag 100000000 --batches 8192,16384,32768
"""
import argparse
import os

import numpy as np
import torch
from _common import CACHE, is_int32_type
from dlrm_models import EmbeddingBagLayer
from dlrm_utils import list_of_ints, suggested_tt_shapes


def load_bags(cache, minbag, maxbag, seed=0):
    d = np.load(cache)
    idx, off, vocab = d["indices"], d["offsets"], int(d["n_movies"])
    rng = np.random.RandomState(seed)
    bags = [idx[off[i]:off[i + 1]] for i in range(len(off) - 1)]
    bags = [b for b in bags if len(b) >= minbag]
    bags = [(b if len(b) <= maxbag else rng.choice(b, maxbag, replace=False)) for b in bags]
    return bags, vocab


def stats(idx, vocab):
    p = [int(v) for v in suggested_tt_shapes(int(vocab), 3)]
    N = len(idx)
    uniq = np.unique(idx)
    U = len(uniq)
    pref = np.unique(uniq // p[2])
    P = len(pref)
    return dict(dup_reuse=1 - U / N, avg_group=U / P, prefix_saving=1 - P / U)


def build(bags, n, device, int32):
    sel = bags[:n]
    vals = np.concatenate(sel)
    lengths = np.array([len(b) for b in sel])
    off = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
    idt = torch.int32 if int32 else torch.long
    return (torch.from_numpy(vals).to(device).to(idt).contiguous(),
            torch.from_numpy(off).to(device).to(torch.int64), vals)


def timeit(fn, dev, w, it):
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    for _ in range(w):
        fn()
    torch.cuda.synchronize(dev)
    s.record()
    for _ in range(it):
        fn()
    e.record()
    torch.cuda.synchronize(dev)
    return s.elapsed_time(e) / it


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["movielens", "cds", "vg"])
    ap.add_argument("--embedding-type", default="flowtt")
    ap.add_argument("--dim", type=int, default=32)
    ap.add_argument("--tt-rank", default="32,32")
    ap.add_argument("--minbag", type=int, default=1)
    ap.add_argument("--maxbag", type=int, default=100000000)
    ap.add_argument("--batches", default="8192,16384,32768")
    ap.add_argument("--warmup", type=int, default=8)
    ap.add_argument("--iters", type=int, default=25)
    ap.add_argument("--log-file", default="results/batch_sweep.txt")
    args = ap.parse_args()
    dev = torch.device("cuda:0")

    bags, vocab = load_bags(CACHE[args.dataset], args.minbag, args.maxbag)
    int32 = is_int32_type(args.embedding_type)
    emb = EmbeddingBagLayer.create_embedding_bag(
        embedding_type=args.embedding_type, num_embeddings=vocab, embedding_dim=args.dim,
        embedding_op="sum", tt_ranks=list_of_ints(args.tt_rank), learning_rate=0.01,
        device=dev).to(dev)
    if hasattr(emb, "set_init_buffer"):
        mg, isz = emb.cuda_kernel.set_l2_limit(dev.index or 0)
        emb.set_init_buffer(
            torch.zeros((mg, isz), device=dev),
            *[torch.zeros((mg,), dtype=torch.int32, device=dev) for _ in range(3)])

    os.makedirs(os.path.dirname(args.log_file) or ".", exist_ok=True)
    for bs in list_of_ints(args.batches):
        if bs > len(bags):
            continue
        idx, off, vals = build(bags, bs, dev, int32)
        st = stats(vals, vocab)

        def inf():
            emb.eval()
            with torch.no_grad():
                return emb(idx, off)

        def tr():
            emb.train()
            emb(idx, off).sum().backward()

        t_inf = timeit(inf, dev, args.warmup, args.iters)
        try:
            t_tr = timeit(tr, dev, args.warmup, args.iters)
        except Exception:
            t_tr = float("nan")
        line = (f"{args.dataset} | {args.embedding_type} | bs={bs} avg_bag={len(vals)/bs:.1f} "
                f"dup_reuse={st['dup_reuse']:.3f} avg_group={st['avg_group']:.2f} "
                f"prefix_saving={st['prefix_saving']:.3f} | inf={t_inf:.3f}ms train={t_tr:.3f}ms\n")
        print(line.strip(), flush=True)
        with open(args.log_file, "a") as f:
            f.write(line)


if __name__ == "__main__":
    main()
