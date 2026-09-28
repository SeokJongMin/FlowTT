"""Forward-only hammer + report num_prefixs/unique_length, to localize whether the residual
CDs bs32768 fault is in forward (unfenced) or backward."""
import argparse, numpy as np, torch
from _common import CACHE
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
    embedding_type="flowtt", num_embeddings=vocab, embedding_dim=32, embedding_op="sum",
    tt_ranks=list_of_ints("32,32"), learning_rate=0.01, device=dev).to(dev)
mg, isz = emb.cuda_kernel.set_l2_limit(0)
emb.set_init_buffer(torch.zeros((mg, isz), device=dev),
                    *[torch.zeros((mg,), dtype=torch.int32, device=dev) for _ in range(3)])
I123, uoff, flag, roff, runi, sbi = emb.indices_to_mixed_radix(idx, off, None)
print(f"[stats] {a.dataset} bs{B} num_prefixs={uoff.numel()-1} unique_length={I123[0].numel()} "
      f"nnz={len(vals)} grid(fwd/bw via mg)={mg}", flush=True)
emb.eval()
with torch.no_grad():
    for i in range(a.iters):
        emb(idx, off)
        torch.cuda.synchronize(dev)
print(f"[fwd OK] {a.dataset} bs{B} inference survived {a.iters} iters", flush=True)
