"""
Real multi-hot CTR embedding benchmark (MovieLens-25M).
Each sample = one user; the multi-hot feature = the user's rated-movie list (a bag over the
~62k-movie embedding table). This reproduces the multi-hot lookup structure of the Meta
benchmark on a REAL dataset, to test whether FlowTT's prefix-reuse advantage holds off-synthetic.
Times the embedding forward (and train step) for each method, like tt_emb_perf.
"""
import argparse, os, time
import numpy as np
import pandas as pd
import torch
from dlrm_models import EmbeddingBagLayer
from dlrm_utils import list_of_ints
MB = 1024 ** 2


def build_multihot_batch(batch_users, max_bag, seed=0):
    df = pd.read_csv("/data/sjm/ml-25m/ratings.csv", usecols=["userId", "movieId"])
    # contiguous movie ids
    uniq = np.unique(df["movieId"].values)
    remap = {m: i for i, m in enumerate(uniq)}
    n_movies = len(uniq)
    df["mid"] = df["movieId"].map(remap).astype(np.int64)
    groups = df.groupby("userId")["mid"].apply(lambda s: s.values)
    rng = np.random.RandomState(seed)
    users = rng.permutation(len(groups))[:batch_users]
    vals, lengths = [], []
    glist = groups.values
    for u in users:
        b = glist[u]
        if len(b) > max_bag:
            b = rng.choice(b, max_bag, replace=False)
        vals.append(b.astype(np.int64)); lengths.append(len(b))
    indices = np.concatenate(vals)
    offsets = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
    return indices, offsets, n_movies, float(np.mean(lengths))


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
    ap.add_argument("--max-bag", type=int, default=256)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--log-file", default="rebuttal_results/multihot.txt")
    ap.add_argument("--cache", default="/data/sjm/ml25m_multihot_batch.npz")
    args = ap.parse_args()
    device = torch.device("cuda:0")

    if os.path.exists(args.cache):
        d = np.load(args.cache)
        indices, offsets, n_movies, avg_bag = d["indices"], d["offsets"], int(d["n_movies"]), float(d["avg_bag"])
    else:
        indices, offsets, n_movies, avg_bag = build_multihot_batch(args.batch_users, args.max_bag)
        np.savez(args.cache, indices=indices, offsets=offsets, n_movies=np.array(n_movies), avg_bag=np.array(avg_bag))
    print(f"[data] n_movies={n_movies} batch_users={len(offsets)-1} total_idx={len(indices)} avg_bag={avg_bag:.1f}", flush=True)

    is_tt_int32 = args.embedding_type.startswith("flowtt") or args.embedding_type == "fbttrec"
    idx_dtype = torch.int32 if is_tt_int32 else torch.long
    idx = torch.from_numpy(indices).to(device).to(idx_dtype).contiguous()
    off = torch.from_numpy(offsets).to(device).to(torch.int64)

    emb = EmbeddingBagLayer.create_embedding_bag(
        embedding_type=args.embedding_type, num_embeddings=n_movies, embedding_dim=args.embedding_dim,
        embedding_op="sum", tt_ranks=list_of_ints(args.tt_rank), learning_rate=0.01, device=device)
    emb.train(args.train)
    setup_flowtt_buffers(emb, device)
    opt = torch.optim.Adagrad([p for p in emb.parameters() if p.requires_grad], lr=0.01) \
        if args.train and any(p.requires_grad for p in emb.parameters()) else None
    grad = None

    def fwd():
        return emb(idx, off)
    def step():
        nonlocal grad
        if opt: opt.zero_grad()
        out = emb(idx, off)
        if grad is None: grad = torch.randn_like(out) * 1e-6
        out.backward(grad)
        if opt: opt.step()

    s = torch.cuda.Event(enable_timing=True); e = torch.cuda.Event(enable_timing=True)
    if args.train:
        for _ in range(args.warmup): step()
        torch.cuda.synchronize(device); s.record()
        for _ in range(args.iters): step()
        e.record()
    else:
        with torch.no_grad():
            for _ in range(args.warmup): fwd()
            torch.cuda.synchronize(device); s.record()
            for _ in range(args.iters): fwd()
            e.record()
    torch.cuda.synchronize(device)
    t = s.elapsed_time(e) / args.iters
    peak = torch.cuda.max_memory_allocated(device) / MB
    mode = "train" if args.train else "inf"
    line = f"{args.embedding_type} | {mode} | n_movies={n_movies} avg_bag={avg_bag:.0f} | time={t:.3f}ms peak={peak:.1f}MB\n"
    print(line.strip())
    os.makedirs(os.path.dirname(args.log_file), exist_ok=True)
    with open(args.log_file, "a") as f:
        f.write(line)


if __name__ == "__main__":
    main()
