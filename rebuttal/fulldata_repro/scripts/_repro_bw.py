"""Minimal single-backward repro of the FlowTT-train large-batch fault (caveat 2).
Usage: python _repro_bw.py --dataset cds --batch 16384
Runs ONE forward+backward (no warmup loop) so compute-sanitizer can localize the fault.
"""
import argparse, numpy as np, torch
from _common import CACHE, is_int32_type
from dlrm_models import EmbeddingBagLayer
from dlrm_utils import list_of_ints

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", default="cds")
ap.add_argument("--embedding-type", default="flowtt")
ap.add_argument("--batch", type=int, default=16384)
a = ap.parse_args()
dev = torch.device("cuda:0")
d = np.load(CACHE[a.dataset])
idx_all, off_all, vocab = d["indices"], d["offsets"], int(d["n_movies"])
B = a.batch
s, e = int(off_all[0]), int(off_all[B])
vals = idx_all[s:e]
boff = (off_all[0:B + 1] - off_all[0]).astype(np.int64)
idt = torch.int32 if is_int32_type(a.embedding_type) else torch.long
idx = torch.from_numpy(vals).to(dev).to(idt).contiguous()
off = torch.from_numpy(boff).to(dev).to(torch.int64)
emb = EmbeddingBagLayer.create_embedding_bag(
    embedding_type=a.embedding_type, num_embeddings=vocab, embedding_dim=32,
    embedding_op="sum", tt_ranks=list_of_ints("32,32"), learning_rate=0.01, device=dev).to(dev)
if hasattr(emb, "set_init_buffer"):
    mg, isz = emb.cuda_kernel.set_l2_limit(dev.index or 0)
    print(f"[buf] mg(max_griddim)={mg} isz={isz}", flush=True)
    emb.set_init_buffer(torch.zeros((mg, isz), device=dev),
                        *[torch.zeros((mg,), dtype=torch.int32, device=dev) for _ in range(3)])
emb.train()
out = emb(idx, off)
loss = out.sum()
loss.backward()
torch.cuda.synchronize(dev)
print(f"[ok] {a.dataset} bs{B} nnz={len(vals)} backward done, loss={loss.item():.4f}", flush=True)
