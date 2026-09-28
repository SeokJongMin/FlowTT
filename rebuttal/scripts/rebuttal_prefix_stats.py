"""
Reviewer B2 / A2: Prefix-sharing statistics for TT-embedding lookups.

For each sparse feature with cardinality C, FlowTT factorizes the row index g via
mixed-radix shapes [p1,p2,p3] = suggested_tt_shapes(C,3) (paper Eq.2):
    d1 = g // (p2*p3),  d2 = (g//p3) % p2,  d3 = g % p3
The first two TT cores depend only on the PREFIX (d1,d2) == (g // p3); indices that
share a prefix reuse the stage-1 contraction (A.B). We quantify:
  - dup_reuse        = 1 - U/N         (exact-duplicate reuse; U=unique idx, N=lookups)
  - avg_group_size   = U / P           (unique suffixes per prefix; P=unique prefixes)
  - prefix_saving    = 1 - P/U         (stage-1 contractions saved by prefix grouping
                                        on top of exact dedup)
  - total_saving     = 1 - P/N         (stage-1 contractions vs naive per-lookup)
Reported per dataset, aggregated over features (sum of N,U,P), plus group-size dist.
"""
import argparse, glob, json, os
import numpy as np
import torch
from dlrm_utils import suggested_tt_shapes

BATCH = 8192


def feature_stats(idx: np.ndarray, cardinality: int):
    """idx: 1D int array of lookups for one feature."""
    p = [int(x) for x in suggested_tt_shapes(int(cardinality), 3)]
    p3 = p[2]
    N = idx.size
    uniq = np.unique(idx)
    U = uniq.size
    prefixes = uniq // p3                      # prefix key per unique index
    uniq_pref, counts = np.unique(prefixes, return_counts=True)
    P = uniq_pref.size
    return dict(N=int(N), U=int(U), P=int(P), p_shapes=p,
                group_sizes=counts.astype(np.int64))


def aggregate(per_feat):
    N = sum(f["N"] for f in per_feat)
    U = sum(f["U"] for f in per_feat)
    P = sum(f["P"] for f in per_feat)
    gs = np.concatenate([f["group_sizes"] for f in per_feat]) if per_feat else np.array([1])
    out = dict(
        num_features=len(per_feat),
        total_lookups=N, unique_indices=U, unique_prefixes=P,
        dup_reuse=round(1 - U / N, 4) if N else 0.0,
        avg_group_size=round(U / P, 4) if P else 0.0,
        prefix_saving=round(1 - P / U, 4) if U else 0.0,
        total_saving=round(1 - P / N, 4) if N else 0.0,
        group_size_p50=int(np.percentile(gs, 50)),
        group_size_p90=int(np.percentile(gs, 90)),
        group_size_max=int(gs.max()),
        frac_prefix_groups_gt1=round(float((gs > 1).mean()), 4),
    )
    return out


def load_meta(nfeat, splits="/data/sjm/ecorec/dlrm_pt/2022/splits", batch=BATCH):
    card = torch.load(os.path.join(splits, "num_indices_per_key.pt"),
                      map_location="cpu", weights_only=False)
    per_feat = []
    for i in range(nfeat):
        files = sorted(glob.glob(os.path.join(splits, f"f{i}_4096_*.pt")))
        if not files:
            continue
        obj = torch.load(files[0], map_location="cpu", weights_only=False)
        vals = []
        for chunk in obj:
            vals.append(chunk["chunk"].values().numpy())
            if sum(v.size for v in vals) >= batch:
                break
        idx = np.concatenate(vals)[:batch]
        per_feat.append(feature_stats(idx, int(card[f"f{i}"])))
    return per_feat


def load_real(npz, batch=BATCH):
    d = np.load(npz)
    X = d["X_cat"]            # (n_samples, n_features)
    counts = d["counts"]
    X = X[:batch]
    per_feat = []
    for j in range(X.shape[1]):
        per_feat.append(feature_stats(X[:, j].astype(np.int64), int(counts[j])))
    return per_feat


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="rebuttal_results/prefix_stats.json")
    ap.add_argument("--batch", type=int, default=BATCH)
    args = ap.parse_args()

    datasets = [
        ("meta-240", lambda: load_meta(240, batch=args.batch)),
        ("meta-480", lambda: load_meta(480, batch=args.batch)),
        ("meta-788", lambda: load_meta(788, batch=args.batch)),
        ("avazu", lambda: load_real("/data/sjm/avazu_processed.npz", args.batch)),
        ("aliccp", lambda: load_real("/data/sjm/aliccp_processed.npz", args.batch)),
        ("zipf-1.1", lambda: load_real("/data/sjm/zipf_processed_1.1.npz", args.batch)),
        ("zipf-1.5", lambda: load_real("/data/sjm/zipf_processed_1.5.npz", args.batch)),
        ("zipf-2.0", lambda: load_real("/data/sjm/zipf_processed_2.0.npz", args.batch)),
        ("zipf-3.0", lambda: load_real("/data/sjm/zipf_processed_3.0.npz", args.batch)),
    ]
    results = {}
    for name, fn in datasets:
        try:
            pf = fn()
            results[name] = aggregate(pf)
            r = results[name]
            print(f"{name:10s} feats={r['num_features']:4d}  N={r['total_lookups']:>9d}  "
                  f"dup_reuse={r['dup_reuse']:.3f}  avg_grp={r['avg_group_size']:.2f}  "
                  f"prefix_saving={r['prefix_saving']:.3f}  total_saving={r['total_saving']:.3f}  "
                  f"grp>1={r['frac_prefix_groups_gt1']:.3f}")
        except Exception as e:
            print(f"{name}: FAILED {e}")
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
