# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

Distributed PyTorch DLRM (Deep Learning Recommendation Model) used as the research codebase for
**FlowTT**, a GPU execution framework for Tensor-Train (TT) embedding lookup. It benchmarks several
TT-embedding implementations against a dense baseline on recommendation datasets. The headline
contribution lives in `embedding_kernels/flowtt/` (custom CUDA/cuBLASDx kernel); the other kernels
(`ecorec`, `elrec`, `fbttrec`) are baselines.

## Environment

- Conda env **`ttrec`** (Python 3.12, torch 2.x cu128). Activate before anything:
  `source /home/sjm/anaconda3/etc/profile.d/conda.sh && conda activate ttrec`
- `setup.sh` pip-installs torch/torchrec and builds the `ecorec`/`fbttrec`/`elrec` C++/CUDA kernels.
- Datasets live under `/data/sjm/` (see "Data" below). **Never delete other files in `/data/`** —
  only `/data/sjm/` is writable for new datasets.

## Two execution entry points (don't confuse them)

1. **Full DLRM** — `dlrm_pytorch.py`, driven by `test.sh`. Runs bottom MLP → embeddings →
   feature interaction → top MLP, with multi-GPU DDP (MLPs) + table-wise model-parallel
   (embeddings). Reports AUC/loss to stdout and `Time per Iteration` / peak memory to `--log-file`.
   `Time per Iteration` is a CUDA-event wall span over the measured loop and **includes data-loading
   stalls** (so it is end-to-end, and on the meta `.pt` loader it is I/O-dominated — see Gotchas).

2. **Embedding-only latency micro-benchmark** — `embedding_test/tt_emb_perf.py`, driven by
   `embedding_test/run.sh`. Run **single-GPU** (`--nproc-per-node=1`). Builds one embedding module
   per feature, times only the embedding forward (inference) or train step with CUDA events
   (data movement excluded). **This is the harness the paper's latency figures come from.** Note:
   the standalone embedding ordering (FlowTT fastest) does not necessarily reproduce in the full
   `dlrm_pytorch` end-to-end.

Typical full-DLRM invocation (see `test.sh` `run_test_meta`):
```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --nnodes=1 --nproc-per-node=4 dlrm_pytorch.py \
  --feature-interaction-op=cat --dataset-type meta \
  --data-path /data/sjm/ecorec/dlrm_pt/2022/splits --num-sparse-features=788 \
  --num-dense-features=13 --bottom-mlp-sizes=256,512,256 --top-mlp-sizes=512,256,128,1 \
  --embedding-dim=32 --tt-rank=32,32 --local-mini-batch-size=8192 \
  --embedding-type=flowtt --pipeline-type=wo
```
- `--embedding-type`: `pytorch` (dense), `fbttrec`, `elrec`, `ecorec`, `flowtt`,
  and FlowTT ablations `flowtt_no_optim`, `flowtt_pt_ws`, `flowtt_no_dedup`, `flowtt_unique_only`.
- `--dataset-type`: `kaggle`, `terabyte`, `meta`, `avazu`, `aliccp`.
- `--pipeline-type`: `wo` (no overlap) / `bw` (batch-wise micro-batch overlap) / `tw` (table-wise).
- Add `--inference-only` for inference; `--nvtx` to enable NVTX ranges for Nsight.

## FlowTT kernel build system (`embedding_kernels/flowtt/`)

- The CUDA kernel is **specialized at compile time per (embedding-dim, tt-ranks) config**, baked via
  `-DQ_*`/`-DTT_RANK_*` macros. Prebuilt `.so`s live in `build_{dim}_{r1}_{r2}/` (e.g.
  `build_32_32_32`, `build_32_16_16`, `build_64_32_32`). `model.py:import_kernel_module()` loads the
  matching build and auto-builds if missing.
- Rebuild one config (needs `MATHDX_ROOT`, default `/opt/nvidia/mathdx/25.06`):
  ```bash
  cd embedding_kernels/flowtt
  BUILD_VERSION=32_32_32 MKL_THREADING_LAYER=GNU python setup.py build_ext --build-lib build_32_32_32
  ```
- The kernel is **hard-wired to 3 TT cores** (`Q_1,Q_2,Q_3`, `TT_RANK_1,TT_RANK_2`); 4+ cores would
  require a kernel rewrite. Compute is FP32 via cuBLASDx tensor-core GEMM.
- `FLOWTT_L2_FRAC` env var (0–0.75) sets the persisting-L2 budget for inter-block checkpoint reuse
  (read in `flowtt.cu:set_l2_cache_limit_and_blockdim`); default 0 = disabled.
- **Quirk:** importing the flowtt model **re-execs the Python process** once to inject
  `LD_LIBRARY_PATH` (torch libs). Harmless, but it reloads data twice and doubles startup on huge
  datasets. Look for "Re-executing script with updated environment...".
- Correctness reference: `embedding_kernels/flowtt/test_backward.py` compares forward/backward to a
  PyTorch `torch.bmm` TT reference.

## Data

- Meta synthetic (paper's main): `/data/sjm/ecorec/dlrm_pt/2022/splits/`. Per-feature files
  `f{i}_4096_[a,b].pt` are lists of torchrec `KeyedJaggedTensor` chunks (load with
  `torch.load(..., weights_only=False)`). Cardinalities in `num_indices_per_key.pt`. The data is
  **multi-hot** (avg ≈ 11.5 indices per sample per feature, up to ~193; a minority of features are
  bag-size-1). `--num-sparse-features` ∈ {240,480,788}. **Do not flatten meta to one index per
  feature** — that destroys the multi-hot pooling and gives non-prefix-reuse kernels (FBTT/EL-Rec)
  ~10× less work, invalidating any comparison. Always go through the real KJT loader.
- Criteo Kaggle/Terabyte: `/data/sjm/criteo_kaggle/`, `/data/sjm/criteo_terabyte/` (real labels,
  cardinalities up to 10M/20M). Kaggle is a single `*_processed.npz` (X_int, X_cat, y, counts).
- Realworld npz path (`avazu`/`aliccp`, and reusable for any npz with X_int/X_cat/y/counts):
  `data_preprocess.get_realworld_dataloader()`, loaded full into RAM.

## Distributed model parallelism

`get_global_emb_list_per_rank(num_sparse_features, world_size)` shards embedding tables round-robin
across ranks (each rank only instantiates its tables). MLPs are wrapped in DDP. `Config` dataclasses
in `dlrm_distributed.py` hold per-rank sparse lists, stream handles, and **dynamic batch-size state**
updated per-batch in `input_data_slice_and_to_device()` (handles variable last batch).
Checkpointing (`dlrm_utils.save_model`/`load_model`) saves per-module `.pt` under
`{save_path}/{embedding_type}/`; DP modules on rank 0 only, MP embeddings on all ranks. Don't rename
ModuleDict keys (`emb_{i}`, `bottom_mlp`, `top_mlp`).

## Gotchas

- **Meta dataloader I/O is the bottleneck**, not compute: it lazily `torch.load`s 788 `.pt` files
  per batch. Default `--num-workers 4` → ~28 s/iter; `--num-workers 32` → sub-second (host has 80
  cores). Pre-caching the meta indices into one npz removes it entirely.
- `--iters` controls the number of meta batches; **`--iters -1` (negative) breaks the DataLoader**
  (`__len__() should return >= 0`) because the wrapper passes the raw value to `MetaDataset`. To get
  the full meta dataset use the exact batch count instead (full = 2,097,152 samples ÷ batch size,
  e.g. `--iters 256` at bs 8192).
- FlowTT at `tt-rank=64` with `dim=32` exceeds SM shared-memory ("invalid configuration argument");
  it runs at ranks ≤ 32. Baselines run at rank 64.
- TT cores need a **smaller LR than dense** (e.g. 0.01 vs 0.05); all TT methods diverge at a
  dense-tuned 0.05.
- Adding an embedding type: implement in `embedding_kernels/{name}/`, add a branch in
  `EmbeddingBagLayer.create_embedding_bag()` (`dlrm_models.py`), expose it in `--embedding-type`
  choices, and match the `(indices, offsets) -> (batch, dim)` interface. ecorec/elrec need
  contiguous `long` indices; flowtt/fbtt take `int32`.

## Conventions

- Many docstrings/comments are in Korean; keep the bilingual style when editing those functions.
- Wrap new GPU ops in `nvtx_push()`/`nvtx_pop()` (gated by `--nvtx`) for Nsight profiling.
- `rebuttal_*.py` and `slogs/rebuttal/`, `*REBUTTAL*.md` are paper-rebuttal experiment scaffolding
  (accuracy, prefix-sharing stats, end-to-end timing), not part of the core model.
