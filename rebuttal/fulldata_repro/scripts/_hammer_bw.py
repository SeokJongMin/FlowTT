"""Hammer the FlowTT backward race: many forward+backward on a large batch in ONE process.
Weights are re-initialized each iter so divergence-nan (a benchmark artifact) can't mask the
kernel fault we care about (illegal memory access). Success = no CUDA crash over N iters.
"""
import argparse, numpy as np, torch
from _common import CACHE, is_int32_type
from dlrm_models import EmbeddingBagLayer
from dlrm_utils import list_of_ints

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", default="cds")
ap.add_argument("--batch", type=int, default=32768)
ap.add_argument("--iters", type=int, default=60)
a = ap.parse_args()
dev = torch.device("cuda:0")
d = np.load(CACHE[a.dataset])
idx_all, off_all, vocab = d["indices"], d["offsets"], int(d["n_movies"])
B = a.batch
s, e = int(off_all[0]), int(off_all[B])
vals = idx_all[s:e]
boff = (off_all[0:B + 1] - off_all[0]).astype(np.int64)
idx = torch.from_numpy(vals).to(dev).to(torch.int32).contiguous()
off = torch.from_numpy(boff).to(dev).to(torch.int64)
emb = EmbeddingBagLayer.create_embedding_bag(
    embedding_type="flowtt", num_embeddings=vocab, embedding_dim=32,
    embedding_op="sum", tt_ranks=list_of_ints("32,32"), learning_rate=0.01, device=dev).to(dev)
mg, isz = emb.cuda_kernel.set_l2_limit(dev.index or 0)
emb.set_init_buffer(torch.zeros((mg, isz), device=dev),
                    *[torch.zeros((mg,), dtype=torch.int32, device=dev) for _ in range(3)])
emb.train()
# snapshot fresh weights to restore each iter (avoid fused-SGD divergence)
init = [p.detach().clone() for p in emb.parameters()]
nan_count = 0
for i in range(a.iters):
    with torch.no_grad():
        for p, w in zip(emb.parameters(), init):
            p.copy_(w)
    out = emb(idx, off)
    loss = out.sum()
    loss.backward()
    torch.cuda.synchronize(dev)
    if not np.isfinite(loss.item()):
        nan_count += 1
print(f"[hammer OK] {a.dataset} bs{B} nnz={len(vals)} iters={a.iters} survived; "
      f"non-finite-loss={nan_count} (weights reset each iter, so finite expected)", flush=True)
