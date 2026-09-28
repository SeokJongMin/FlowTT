"""Batch-size sweep on real traces (active multi-hot users): does FlowTT's advantage grow with
batch (= more prefix sharing, as Reviewer B noted)? At each batch we report prefix-sharing
statistics (dup-reuse, avg prefix-group size, prefix-saving) and FlowTT/EcoRec/EL-Rec latency.
Uses each dataset's own active users (bag>=MINBAG), capped at MAX_BAG — the multi-hot regime."""
import argparse, os, numpy as np, torch
from dlrm_models import EmbeddingBagLayer
from dlrm_utils import list_of_ints
from dlrm_utils import suggested_tt_shapes

FULL = {"movielens": "/data/sjm/ml25m_full_users.npz",
        "cds": "/data/sjm/amazon_cds_full_users.npz",
        "vg": "/data/sjm/amazon_vg_full_users.npz"}

def active_users(cache, minbag, maxbag, seed=0):
    d = np.load(cache); idx, off, vocab = d["indices"], d["offsets"], int(d["n_movies"])
    rng = np.random.RandomState(seed)
    bags = [idx[off[i]:off[i+1]] for i in range(len(off)-1)]
    bags = [b for b in bags if len(b) >= minbag]
    bags = [(b if len(b) <= maxbag else rng.choice(b, maxbag, replace=False)) for b in bags]
    return bags, vocab

def stats(idx, vocab):
    p = [int(v) for v in suggested_tt_shapes(int(vocab), 3)]
    N = len(idx); uniq = np.unique(idx); U = len(uniq)
    pref = np.unique(uniq // p[2]); P = len(pref)
    return dict(dup_reuse=1-U/N, avg_group=U/P, prefix_saving=1-P/U)

def build(bags, n, vocab, device, int32):
    sel = bags[:n]; vals = np.concatenate(sel)
    lengths = np.array([len(b) for b in sel]); off = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
    idt = torch.int32 if int32 else torch.long
    return (torch.from_numpy(vals).to(device).to(idt).contiguous(),
            torch.from_numpy(off).to(device).to(torch.int64), vals)

def timeit(fn, dev, w, it):
    s=torch.cuda.Event(enable_timing=True); e=torch.cuda.Event(enable_timing=True)
    for _ in range(w): fn()
    torch.cuda.synchronize(dev); s.record()
    for _ in range(it): fn()
    e.record(); torch.cuda.synchronize(dev); return s.elapsed_time(e)/it

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=list(FULL))
    ap.add_argument("--embedding-type", default="flowtt")
    ap.add_argument("--dim", type=int, default=32); ap.add_argument("--tt-rank", default="32,32")
    ap.add_argument("--minbag", type=int, default=10); ap.add_argument("--maxbag", type=int, default=256)
    ap.add_argument("--batches", default="1024,2048,4096,8192,16384,32768")
    ap.add_argument("--warmup", type=int, default=10); ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--log-file", default="rebuttal_results/batch_sweep.txt")
    args=ap.parse_args(); dev=torch.device("cuda:0")
    bags, vocab = active_users(FULL[args.dataset], args.minbag, args.maxbag)
    int32 = args.embedding_type.startswith("flowtt") or args.embedding_type=="fbttrec"
    emb = EmbeddingBagLayer.create_embedding_bag(embedding_type=args.embedding_type, num_embeddings=vocab,
        embedding_dim=args.dim, embedding_op="sum", tt_ranks=list_of_ints(args.tt_rank),
        learning_rate=0.01, device=dev).to(dev)
    if hasattr(emb,"set_init_buffer"):
        mg,isz=emb.cuda_kernel.set_l2_limit(0)
        emb.set_init_buffer(torch.zeros((mg,isz),device=dev), *[torch.zeros((mg,),dtype=torch.int32,device=dev) for _ in range(3)])
    os.makedirs("rebuttal_results", exist_ok=True)
    for bs in list_of_ints(args.batches):
        if bs > len(bags): continue
        idx, off, vals = build(bags, bs, vocab, dev, int32)
        st = stats(vals, vocab)
        def inf():
            emb.eval()
            with torch.no_grad(): return emb(idx, off)
        def tr(): emb.train(); emb(idx, off).sum().backward()
        t_inf = timeit(inf, dev, args.warmup, args.iters)
        try: t_tr = timeit(tr, dev, args.warmup, args.iters)
        except Exception: t_tr=float('nan')
        line=(f"{args.dataset} | {args.embedding_type} | bs={bs} active_avg_bag={len(vals)/bs:.1f} "
              f"dup_reuse={st['dup_reuse']:.3f} avg_group={st['avg_group']:.2f} prefix_saving={st['prefix_saving']:.3f} "
              f"| inf={t_inf:.3f}ms train={t_tr:.3f}ms\n")
        print(line.strip(), flush=True)
        with open(args.log_file,"a") as f: f.write(line)

if __name__=="__main__":
    main()
