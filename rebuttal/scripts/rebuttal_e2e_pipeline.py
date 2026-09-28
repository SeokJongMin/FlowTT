"""
Reviewer B.1: real end-to-end DLRM step time INCLUDING the data pipeline.

Builds the full DLRM (bottom MLP -> per-feature embeddings -> concat -> top MLP), feeds it
from a real torch DataLoader over Criteo Kaggle (num_workers, pin_memory, shuffle), and
times a full training step: data fetch -> H2D -> forward -> BCE -> backward -> optimizer.
Also times compute-only (batch pre-resident) to expose the data-pipeline fraction.
Reports per-step time for each embedding method so the embedding speedup can be seen
against MLP + interaction + framework + data-loading overhead.
"""
import argparse, os, time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from dlrm_utils import list_of_ints
from rebuttal_end2end import DLRM, MB


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", default="/data/sjm/criteo_kaggle/kaggleAdDisplayChallenge_processed.npz")
    ap.add_argument("--embedding-type", default="flowtt")
    ap.add_argument("--embedding-dim", type=int, default=32)
    ap.add_argument("--tt-rank", default="32,32")
    ap.add_argument("--batch-size", type=int, default=8192)
    ap.add_argument("--max-rows", type=int, default=2_000_000)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--log-file", default="rebuttal_results/e2e_pipeline.txt")
    args = ap.parse_args()
    device = torch.device("cuda:0")
    torch.manual_seed(0)

    d = np.load(args.npz)
    cards = [max(1, int(c)) for c in d["counts"].tolist()]
    n = d["y"].shape[0] if args.max_rows <= 0 else min(args.max_rows, d["y"].shape[0])
    X_int = d["X_int"][:n].astype(np.float32)
    X_int = np.log1p(np.clip(X_int, 0, None)); X_int = (X_int - X_int.mean(0)) / (X_int.std(0) + 1e-6)
    X_cat = d["X_cat"][:n].astype(np.int64)
    y = d["y"][:n].astype(np.float32)
    ds = TensorDataset(torch.from_numpy(X_int), torch.from_numpy(X_cat), torch.from_numpy(y))
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, drop_last=True,
                        num_workers=args.num_workers, pin_memory=True, persistent_workers=args.num_workers > 0)

    model = DLRM(cards, args.embedding_type, args.embedding_dim, X_int.shape[1],
                 list_of_ints(args.tt_rank), 0.01, device)
    opt = torch.optim.Adagrad([p for p in model.parameters() if p.requires_grad], lr=0.01)
    crit = nn.BCELoss()
    offs = torch.arange(args.batch_size + 1, device=device, dtype=torch.long)

    def step(xi, xc, yy):
        opt.zero_grad()
        out = model(xi.to(device, non_blocking=True), xc.to(device, non_blocking=True), offs)
        loss = crit(out, yy.to(device, non_blocking=True))
        loss.backward(); opt.step()

    # ---- end-to-end (with dataloader) ----
    model.train()
    it = iter(loader); done = 0
    for _ in range(args.warmup):
        try: xi, xc, yy = next(it)
        except StopIteration: it = iter(loader); xi, xc, yy = next(it)
        step(xi, xc, yy)
    torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    while done < args.iters:
        try: xi, xc, yy = next(it)
        except StopIteration: it = iter(loader); xi, xc, yy = next(it)
        step(xi, xc, yy); done += 1
    torch.cuda.synchronize(device)
    e2e_ms = 1000.0 * (time.perf_counter() - t0) / args.iters

    # ---- compute-only (batch pre-resident on GPU) ----
    xi, xc, yy = next(iter(loader))
    xi, xc, yy = xi.to(device), xc.to(device), yy.to(device)
    for _ in range(args.warmup): step(xi, xc, yy)
    torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    for _ in range(args.iters): step(xi, xc, yy)
    torch.cuda.synchronize(device)
    comp_ms = 1000.0 * (time.perf_counter() - t0) / args.iters

    peak = torch.cuda.max_memory_allocated(device) / MB
    epoch_s = e2e_ms * (n // args.batch_size) / 1000.0
    line = (f"{args.embedding_type} | rows={n} bs={args.batch_size} workers={args.num_workers} | "
            f"e2e_step={e2e_ms:.3f}ms compute_only={comp_ms:.3f}ms "
            f"data_overhead={100*(e2e_ms-comp_ms)/e2e_ms:.1f}% epoch~={epoch_s:.0f}s peak={peak:.1f}MB\n")
    print(line.strip())
    os.makedirs(os.path.dirname(args.log_file), exist_ok=True)
    with open(args.log_file, "a") as f:
        f.write(line)


if __name__ == "__main__":
    main()
