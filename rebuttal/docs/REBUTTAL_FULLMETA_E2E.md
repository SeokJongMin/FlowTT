# Full-DLRM end-to-end on Meta-788 (real `dlrm_pytorch.py`) — B.1 detail

All results use the **real `.pt` KeyedJaggedTensor meta loader**. Meta is **multi-hot**
(avg ≈ 11.5 indices/sample/feature, up to 193), d=32, tt-rank=(32,32), `--feature-interaction=cat`,
bottom MLP 256,512,256 / top MLP 512,256,128,1.

## 1. Single GPU, full meta-788 (per-iter incl data loading; NVTX: embedding = 99.7% of forward)
| method | end-to-end per-iter | embedding fwd (NVTX) | vs FlowTT |
|---|---|---|---|
| **FlowTT** | **1106 ms** | 744 ms | — |
| EcoRec | 1537 ms | — | 1.39× |
| EL-Rec | 1548 ms | — | 1.40× |
| FBTT | 1940 ms | 1463 ms | 1.75× |

FlowTT is fastest end-to-end (embedding fwd 744 ms vs FBTT 1463 ms = 2×), matching the standalone
`tt_emb_perf` ordering and the paper.

## 2. 4-GPU table-wise model parallel + communication (global batch 32768)
Forward-compute breakdown (NVTX, data-load-independent), `--pipeline-type=wo`:
| method | forward total | embedding fwd | AllToAll comm |
|---|---|---|---|
| **FlowTT** | **333 ms** | **277 ms** | ~1 ms |
| EcoRec | 438 ms | 410 ms | ~1 ms |
| EL-Rec | 874 ms | 807 ms | ~1 ms |
| FBTT | 1545 ms | 1453 ms | ~1 ms |

- FlowTT fastest distributed too (1.3× EcoRec, 4.6× FBTT; embedding 277 vs FBTT 1453 = 5.2×).
- **AllToAll communication ≈ 1 ms — negligible** vs the multi-hot embedding compute. Redistributing
  the small embedding-output vectors is far cheaper than the lookup, so communication is NOT a
  bottleneck and the embedding speedup governs the distributed step.
- FlowTT runs under the comm-overlap pipeline `--pipeline-type=bw` (1310 ms/iter wall vs 1494 wo);
  `tw` failed (separate pipeline issue, not embedding-related).

## 3. Dense does not fit — TT is necessary
At 4-GPU table-wise model parallel on full meta-788, **dense (`pytorch`) OOMs** (each rank
44–46 GB of 48 GB, tried to allocate +3.4 GB). The dense embedding tables exceed 4×48 GB, while
TT methods use ~4.3 GB/GPU. TT compression is required, not optional, at this scale. (This is
cardinality-determined and independent of the bag structure.)

## 4. Data-loading bottleneck (confirms the I/O hypothesis)
Real meta `.pt` loader, single GPU, FlowTT, varying `--num-workers`:
- 4 workers → 27.8 s/iter; 32 workers → 0.9 s/iter (small cached set); full 256-batch → ~15 s/iter
  (GPU idle ~90%; 50–174 s stalls every ~32 batches deserializing the next `.pt` range file).
⇒ The bottleneck is the loader's per-batch KJT deserialization, not the embedding kernel and not
cross-GPU contention. It is method-independent and prefetchable; the cross-method comparison above
uses the NVTX compute breakdown to factor it out.

## 5. Methodology lesson (why an earlier npz attempt was discarded)
A prior attempt cached meta into an npz flattened to **one index per sample/feature (bag-1)**.
Meta is multi-hot, so that removed ~11.5× of the indices and the prefix sharing FlowTT exploits,
giving FBTT/EL-Rec ~10–13× less work and wrongly making them look fastest. Verified by swapping
only the loader in the *same* `tt_emb_perf` harness: FBTT 1531 ms (real KJT) vs 113 ms (npz);
FlowTT stable (552 vs 459 ms). **Always use the real KJT loader for meta.** (Few-feature
single-valued public traces like Criteo/avazu ARE genuinely bag-1 — there the input pipeline
dominates and lean kernels win at inference; that is the B.3 crossover, not a meta result.)

## 2b. Table-wise (tw) pipeline — FlowTT wins even with EcoRec's overlap pipeline
4-GPU, real multi-hot meta, `--pipeline-type=tw` (EcoRec's signature comm-overlap pipeline),
after fixing the generic tw-config harness bug:

| method | per-iter wall | fwd compute (NVTX) | embedding fwd | AllToAll |
|---|---|---|---|---|
| **FlowTT** | **1366 ms** | **900 ms** | 876 ms | ~0.6 ms |
| EcoRec | 1684 ms | 1172 ms | 1139 ms | ~0.6 ms |
| EL-Rec | 1845 ms | 1235 ms | 1200 ms | ~0.6 ms |
| FBTT | 2525 ms | — | — | ~0.6 ms |

**FlowTT is fastest under tw too (1.3× over EcoRec)** — even giving EcoRec the table-wise pipeline
it was designed for, FlowTT leads. tw also helped FlowTT vs its own wo (wall 1494→1366).
Communication stays negligible (~0.6 ms). Closes the earlier fairness concern.
