"""Full-dataset latency: process EVERY user (real per-user bags) in batches of 8192 and average
per-batch embedding latency, for FlowTT / EcoRec / EL-Rec. Also reports the unique fraction
(unique indices / total lookups) per batch — the quantity FlowTT's reuse acts on — to explain
why FlowTT's relative standing differs across datasets."""
import argparse, os, glob, time, json, gzip
import numpy as np, torch
from dlrm_models import EmbeddingBagLayer
from dlrm_utils import list_of_ints

def build_movielens_full(cache="/data/sjm/ml25m_full_users.npz"):
    if os.path.exists(cache):
        d = np.load(cache); return d["indices"], d["offsets"], int(d["n_movies"])
    import pandas as pd
    df = pd.read_csv("/data/sjm/ml-25m/ratings.csv", usecols=["userId","movieId"])
    mv, _ = pd.factorize(df["movieId"]); df["m"] = mv
    n_movies = int(df["m"].max()) + 1
    g = df.groupby("userId")["m"].apply(lambda x: np.asarray(x, dtype=np.int64))
    lengths = g.apply(len).to_numpy(); indices = np.concatenate(g.to_numpy())
    offsets = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
    np.savez(cache, indices=indices, offsets=offsets, n_movies=np.array(n_movies))
    return indices, offsets, n_movies

def build_amazon_full(jsonl, cache):
    if os.path.exists(cache):
        d = np.load(cache); return d["indices"], d["offsets"], int(d["n_movies"])
    item_map = {}; users = {}
    with open(jsonl) as f:
        for line in f:
            try: d = json.loads(line)
            except: continue
            u = d.get("user_id"); it = d.get("parent_asin")
            if not u or not it: continue
            iid = item_map.get(it)
            if iid is None: iid = len(item_map); item_map[it] = iid
            users.setdefault(u, []).append(iid)
    n_movies = len(item_map)
    vals, lengths = [], []
    for u, b in users.items():
        if len(b) < 1: continue
        vals.append(np.asarray(b, dtype=np.int64)); lengths.append(len(b))
    indices = np.concatenate(vals); offsets = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
    np.savez(cache, indices=indices, offsets=offsets, n_movies=np.array(n_movies))
    return indices, offsets, n_movies

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["movielens","cds","vg"])
    ap.add_argument("--embedding-type", default="flowtt")
    ap.add_argument("--dim", type=int, default=32); ap.add_argument("--tt-rank", default="32,32")
    ap.add_argument("--batch", type=int, default=8192)
    ap.add_argument("--warmup", type=int, default=5); ap.add_argument("--max-batches", type=int, default=60)
    ap.add_argument("--log-file", default="rebuttal_results/full_latency.txt")
    args = ap.parse_args()
    dev = torch.device("cuda:0")
    if args.dataset == "movielens": idx_all, off_all, vocab = build_movielens_full()
    elif args.dataset == "cds": idx_all, off_all, vocab = build_amazon_full("/data/sjm/amazon_cds.jsonl","/data/sjm/amazon_cds_full_users.npz")
    else: idx_all, off_all, vocab = build_amazon_full("/data/sjm/amazon_vg.jsonl","/data/sjm/amazon_vg_full_users.npz")
    nU = len(off_all) - 1
    int32 = args.embedding_type.startswith("flowtt") or args.embedding_type == "fbttrec"
    idt = torch.int32 if int32 else torch.long
    emb = EmbeddingBagLayer.create_embedding_bag(
        embedding_type=args.embedding_type, num_embeddings=vocab, embedding_dim=args.dim,
        embedding_op="sum", tt_ranks=list_of_ints(args.tt_rank), learning_rate=0.01, device=dev).to(dev)
    if hasattr(emb, "set_init_buffer"):
        mg, isz = emb.cuda_kernel.set_l2_limit(0)
        emb.set_init_buffer(torch.zeros((mg, isz), device=dev), *[torch.zeros((mg,), dtype=torch.int32, device=dev) for _ in range(3)])
    # build per-batch tensors (real per-user bags), cover the whole dataset
    nb = min(args.max_batches, nU // args.batch)
    batches, bags, uniqfrac = [], [], []
    for b in range(nb):
        u0, u1 = b*args.batch, (b+1)*args.batch
        s, e = int(off_all[u0]), int(off_all[u1])
        vals = idx_all[s:e]
        boff = (off_all[u0:u1+1] - off_all[u0]).astype(np.int64)
        idx = torch.from_numpy(vals).to(dev).to(idt).contiguous()
        off = torch.from_numpy(boff).to(dev).to(torch.int64)
        batches.append((idx, off))
        bags.append(len(vals)/args.batch); uniqfrac.append(len(np.unique(vals))/max(1,len(vals)))
    def inf(idx, off):
        emb.eval()
        with torch.no_grad(): return emb(idx, off)
    def train(idx, off):
        emb.train(); emb(idx, off).sum().backward()
    # warmup
    for _ in range(args.warmup): inf(*batches[0])
    torch.cuda.synchronize(dev)
    s = torch.cuda.Event(enable_timing=True); e = torch.cuda.Event(enable_timing=True)
    s.record()
    for idx, off in batches: inf(idx, off)
    e.record(); torch.cuda.synchronize(dev); t_inf = s.elapsed_time(e)/len(batches)
    try:
        for _ in range(args.warmup): train(*batches[0])
        torch.cuda.synchronize(dev); s.record()
        for idx, off in batches: train(idx, off)
        e.record(); torch.cuda.synchronize(dev); t_tr = s.elapsed_time(e)/len(batches)
    except Exception as ex: t_tr = float('nan')
    line = (f"{args.dataset} | {args.embedding_type} | vocab={vocab} users={nU} batches={nb} "
            f"avg_bag={np.mean(bags):.1f} uniq_frac={np.mean(uniqfrac):.3f} | inf={t_inf:.3f}ms train={t_tr:.3f}ms\n")
    print(line.strip(), flush=True)
    os.makedirs("rebuttal_results", exist_ok=True)
    with open(args.log_file, "a") as f: f.write(line)

if __name__ == "__main__":
    main()
