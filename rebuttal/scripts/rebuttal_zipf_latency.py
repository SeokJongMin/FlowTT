"""Re-measure FlowTT inference latency vs zipf skew (Figure 1 / Fig.R2).
20 features x 32768 rows, dim 32, rank 32, batch 8192, inference forward only (CUDA-event timed,
data pre-staged). Reports total embedding forward latency + the prefix-sharing stats per skew, so
we can see whether latency truly falls monotonically with sharing or rises at extreme skew."""
import argparse, numpy as np, torch
from dlrm_models import EmbeddingBagLayer
from dlrm_utils import list_of_ints, suggested_tt_shapes

SKEWS = ["1.1", "1.5", "2.0", "3.0"]
NPZ = "/data/sjm/zipf_processed_%s.npz"


def stats(idx, card):
    p = [int(v) for v in suggested_tt_shapes(int(card), 3)]
    N = len(idx); U = len(np.unique(idx))
    pref = np.unique(np.unique(idx) // p[2]); P = len(pref)
    return 1 - U / N, U / P  # dup_reuse, avg_group


def timeit(fn, dev, w, it):
    s = torch.cuda.Event(enable_timing=True); e = torch.cuda.Event(enable_timing=True)
    for _ in range(w): fn()
    torch.cuda.synchronize(dev); s.record()
    for _ in range(it): fn()
    e.record(); torch.cuda.synchronize(dev); return s.elapsed_time(e) / it


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dim", type=int, default=32); ap.add_argument("--tt-rank", default="32,32")
    ap.add_argument("--batch", type=int, default=8192)
    ap.add_argument("--warmup", type=int, default=20); ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--log-file", default="rebuttal_results/zipf_latency.txt")
    args = ap.parse_args(); dev = torch.device("cuda:0")
    open(args.log_file, "w").close()
    for sk in SKEWS:
        d = np.load(NPZ % sk); X = d["X_cat"][:args.batch]; counts = d["counts"]
        nfeat = X.shape[1]
        embs = []
        sample = None
        for j in range(nfeat):
            emb = EmbeddingBagLayer.create_embedding_bag(
                embedding_type="flowtt", num_embeddings=int(counts[j]), embedding_dim=args.dim,
                embedding_op="sum", tt_ranks=list_of_ints(args.tt_rank), learning_rate=0.01, device=dev).to(dev)
            embs.append(emb)
            if sample is None and hasattr(emb, "cuda_kernel"): sample = emb
        if sample is not None and hasattr(sample, "set_init_buffer"):
            mg, isz = sample.cuda_kernel.set_l2_limit(0)
            buf = torch.zeros((mg, isz), device=dev)
            s12 = [torch.zeros((mg,), dtype=torch.int32, device=dev) for _ in range(3)]
            for emb in embs:
                if hasattr(emb, "set_init_buffer"): emb.set_init_buffer(buf, *s12)
        # pre-stage per-feature (idx, off); zipf is one-hot -> bag 1
        feat = []
        drs, ags = [], []
        for j in range(nfeat):
            col = X[:, j].astype(np.int64)
            idx = torch.from_numpy(col).to(dev).to(torch.int32).contiguous()
            off = torch.arange(args.batch + 1, dtype=torch.int64, device=dev)
            feat.append((idx, off))
            dr, ag = stats(col, int(counts[j])); drs.append(dr); ags.append(ag)

        def inf():
            for emb, (idx, off) in zip(embs, feat):
                emb.eval()
                with torch.no_grad():
                    emb(idx, off)
        t = timeit(inf, dev, args.warmup, args.iters)
        line = (f"zipf-{sk} | flowtt inf | nfeat={nfeat} card=32768 batch={args.batch} | "
                f"dup_reuse={np.mean(drs):.3f} avg_group={np.mean(ags):.2f} | total_fwd={t:.3f}ms "
                f"per_feat={t/nfeat:.4f}ms\n")
        print(line.strip(), flush=True)
        with open(args.log_file, "a") as f: f.write(line)


if __name__ == "__main__":
    main()
