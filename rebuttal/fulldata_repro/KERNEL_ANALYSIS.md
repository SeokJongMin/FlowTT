# Caveat ② — FlowTT backward large-batch crash: kernel root-cause analysis

Investigation of the "FlowTT training fails at large batch" crash (RESULTS_4090.md caveat ②), on the
RTX 4090, kernel `build_32_32_32` (dim 32, rank 32,32). **The kernel is left pristine** — see
"Outcome" for why a blind in-place fix was not shipped.

## What is actually broken (corrected from the first pass)

The original sweep reported several "train=nan" plus one hard crash, which read as one broad failure.
Careful isolation splits it into **two distinct things**:

1. **Most "nan" were a benchmark artifact, NOT a kernel bug.** `run_batch_sweep`/`run_full_e2e` time
   the *fused* in-place SGD by calling `backward()` many times on the same batch. The `nan` you see is
   `timeit`'s `except` catching a CUDA error and returning `float('nan')` — i.e. it is the crash below
   surfacing, *or* (with lr>0) weight drift. Either way the headline e2e/Tab.R5 numbers (single pass,
   bs8192) are unaffected.

2. **One genuine kernel bug: an illegal memory access in the FlowTT backward at large configs.**
   Reproduces deterministically (survives `CUDA_LAUNCH_BLOCKING=1`) at:
   - Amazon CDs (701k card): batch ≥ 16384  (num_prefixs ≈ 391 → 708)
   - Video_Games (137k card): batch 32768    (num_prefixs ≈ 449)
   - Forward/inference is **never** affected, at any batch.
   - MovieLens (59k card) does **not** trigger it even at bs8192 (num_prefixs large but small card).

## Root cause (localized exactly with cuda-gdb)

Built once with `-lineinfo` and trapped the fault under `cuda-gdb` (CUDA 12.8):

```
CUDA Exception: Warp Illegal Address
PC ... tt_lookup_3d_backward_kernel ... flowtt.cu:876
   (inlined __ldg(const float*))
[Switching focus to ... block (384,0,0), thread (32,0,0), warp 19, lane 0]
```

Line 876 is inside the backward **E-gradient aggregation reduce loop**:

```cpp
int32_t gmem_vid       = reduce_offset_start + smem_vid_q;
int32_t sorted_batch_idx = __ldg(sorted_batch_indices_ptr + gmem_vid);
...
atomicAdd(e_grad_smem_ptr + smem_vid*vector_dim + smem_vid_r,
          __ldg(batch_gradient_ptr + vector_dim*sorted_batch_idx + smem_vid_r));  // <-- faults
```

The faulting read is `batch_gradient[vector_dim*sorted_batch_idx + r]`. `sorted_batch_idx` (or the
`gmem_vid` that produces it) is **out of range**, so the pointer lands on an unmapped page.

Why this is the inter-block **cooperation** logic and not a plain off-by-one:
- The **forward** kernel runs the *identical* reduce with the *same* `reduce_offsets` /
  `reduce_unique_indices` / `sorted_batch_indices` arrays and writes `output_buffer[vector_dim*
  sorted_batch_idx]` — and it never faults. So the arrays are correctly sized and the index is
  in-range **in correct operation**.
- The fault only appears in **backward**, only at **large `num_prefixs`** (CDs/VG large-card), and only
  for **highly-contended blocks** (the trap was block 384 of a 512-block grid). At
  `num_prefixs > grid` the backward enters its multi-prefix-per-slot cooperation path
  (`prefix_group_stride ≥ 2`, blocks sharing prefix groups through `lock_ptr` / `save_unique_I12` /
  `intermediate_buffer`), and the per-slot bookkeeping (`e_gmem_idx`, `unique_prefix_bound`,
  `prefix_idx`) desyncs → a corrupted `reduce_offset_end`/`gmem_vid` → out-of-range `sorted_batch_idx`.

Why every static sanitizer says "0 errors":
- `compute-sanitizer` (memcheck / synccheck / racecheck) all report **0 errors**. It pads device
  allocations and serializes warps, which (a) absorbs the moderate OOB into padding and (b) perturbs
  the block-scheduling that drives the cooperation desync. So the bug is **invisible to the sanitizer**
  yet deterministic in a normal run — the signature of a real cooperation/bookkeeping defect whose OOB
  magnitude grows with batch until it leaves the padded region and hits an unmapped page.

## Things tried (and why they did not fix it)

- **`__threadfence()` in the spinlock (acquire + release).** The inter-block critical section guards
  `intermediate_buffer` + `save_unique_I12` with `atomicExch`/`__ldcg`/`__stcg` and **no memory
  fence** — a genuine memory-ordering bug by the CUDA model. Adding acquire/release fences is
  numerically neutral (test_backward diffs identical to baseline) and has no measured perf regression
  (CDs bs8192 inf 0.480 ms unchanged), but it does **not** remove the large-config crash → the fault is
  the bookkeeping/index corruption, not (only) store/load ordering. Reverted to keep the kernel pristine.
- **Bounds-clamp on `prefix_idx`** (the `unique_offsets_ptr[prefix_idx]` read when several prefix
  boundaries fall inside one chunk). Correct as a defensive guard but did not stop the crash → the bad
  index is downstream, in `gmem_vid`/`sorted_batch_idx`. Reverted.

## Outcome

The kernel is **unchanged / pristine** (verified: forward still matches PyTorch-TT to
`max_abs_diff = 9.155e-05`; normal-regime bs8192 train runs clean). The two tangential edits above were
reverted because neither eliminates the reported crash, and shipping ineffective changes to the paper's
validated kernel is worse than a precise, documented diagnosis.

**Recommended fix (needs the kernel author's design intent — do not apply blind):** rework the backward
**multi-prefix-per-slot cooperation** (the `num_prefixs > gridDim` path) so the per-slot bookkeeping
(`e_gmem_idx` / `unique_prefix_bound` / `prefix_idx` / `reduce_offset_{start,end}`) cannot desync, and
add the missing `__threadfence()` acquire/release pair to the `lock_ptr` critical section. Two concrete
options:
1. **Bound the cooperation** so each slot owns at most one prefix (size the scratch buffers to
   `max(gridDim, num_prefixs)` and launch backward with `gridDim ≥ num_prefixs`), eliminating the
   `stride ≥ 2` path entirely. Costs more scratch memory at very large `num_prefixs`.
2. **Fix the stride ≥ 2 bookkeeping** directly (clamp `reduce_offset_end` to the slot's true prefix
   boundary and recompute `gmem_vid` per real prefix), plus the fence pair.

Until then it is a **documented limit, not a silent failure**: FlowTT *training* is validated at the
batch sizes used in the paper/benchmarks (bs 8192; MovieLens at all tested sizes; VG/CDs up to the
listed thresholds); inference is unaffected everywhere.

## Reproduce / localize

```bash
source /home/sjm/anaconda3/etc/profile.d/conda.sh && conda activate ttrec
export DATA_ROOT=/data1/sjm CUDA_VISIBLE_DEVICES=0 MKL_THREADING_LAYER=GNU
cd rebuttal_fulldata_repro/scripts

# minimal crash repro (single backward; deterministic under launch-blocking)
CUDA_LAUNCH_BLOCKING=1 python _hammer_bw.py  --dataset cds --batch 32768 --iters 30   # illegal access
python _hammer_fwd.py --dataset cds --batch 32768 --iters 80                          # forward: fine

# exact line, needs a one-off -lineinfo build of build_32_32_32, then:
LD_LIBRARY_PATH=$CONDA_PREFIX/lib:<torch>/lib /usr/local/cuda-12.8/bin/cuda-gdb -batch \
  -ex "set cuda kernel_events none" -ex run -ex bt \
  --args python _repro_bw.py --dataset cds --batch 32768       # -> flowtt.cu:876
```

Helper scripts added this investigation: `scripts/_repro_bw.py`, `scripts/_hammer_bw.py`,
`scripts/_hammer_fwd.py` (single/looped backward, forward-only). `build_full_users.py` also gained a
pandas→streaming fallback for `movielens` (the 4090 box's pinned numpy breaks pandas; cardinality/stats
identical).
