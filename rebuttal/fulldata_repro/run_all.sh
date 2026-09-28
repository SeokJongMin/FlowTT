#!/usr/bin/env bash
# Reproduce the A6000 FULL-dataset experiments (ALL users, real bags, no cap) on any box.
# On the 4090 box: export DATA_ROOT=/data1/sjm   (raw data + caches live there)
# Usage:  bash run_all.sh            # builds caches if missing, then runs everything on GPU 0
set -euo pipefail

source /home/sjm/anaconda3/etc/profile.d/conda.sh && conda activate ttrec
export MKL_THREADING_LAYER=GNU
export DATA_ROOT="${DATA_ROOT:-/data/sjm}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"   # use a dedicated GPU

cd "$(dirname "$0")/scripts"
mkdir -p ../results
echo "DATA_ROOT=$DATA_ROOT  GPU=$CUDA_VISIBLE_DEVICES"

# 1. Build FULL caches (all users, real bags, no cap). Skips if present.
for ds in movielens cds vg; do
  python build_full_users.py --dataset $ds
done

# 2. Tab.R2 — prefix-sharing statistics (no GPU)
python prefix_stats.py --log-file ../results/prefix_stats.txt

# 3. Tab.R5 — full-dataset embedding latency
: > ../results/full_latency.txt
for ds in cds vg movielens; do
  for et in flowtt ecorec elrec; do
    python run_full_latency.py --dataset $ds --embedding-type $et \
      --log-file ../results/full_latency.txt || echo "  (skipped $ds/$et)"
  done
done

# 4. Tab.R3b — end-to-end full-DLRM step (single real item table, F=1)
: > ../results/full_e2e.txt
for ds in cds vg movielens; do
  for et in flowtt ecorec elrec; do
    python run_full_e2e.py --dataset $ds --embedding-type $et --n-features 1 \
      --log-file ../results/full_e2e.txt || echo "  (skipped $ds/$et)"
  done
done

# 5. Fig.R3 — batch-size scaling (all users), CDs + VG, flowtt vs ecorec
: > ../results/batch_sweep.txt
for ds in cds vg; do
  for et in flowtt ecorec; do
    python run_batch_sweep.py --dataset $ds --embedding-type $et \
      --minbag 1 --maxbag 100000000 --batches 8192,16384,32768 \
      --log-file ../results/batch_sweep.txt || echo "  (skipped $ds/$et)"
  done
done

echo "=== DONE. Results in rebuttal_fulldata_repro/results/ ==="
ls -la ../results/
