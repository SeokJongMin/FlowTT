#!/bin/bash
source /home/sjm/anaconda3/etc/profile.d/conda.sh && conda activate ttrec
cd /home/sjm/ttrec/custom_dlrm
sp_dir="/data/sjm/ecorec/dlrm_pt/2022/splits"
mkdir -p slogs/rebuttal/prof
RES=slogs/rebuttal/realmeta_e2e_results.txt; : > "$RES"
for m in flowtt ecorec elrec fbttrec; do
  t0=$(date +%s)
  CUDA_VISIBLE_DEVICES=0 nsys profile --trace=cuda,nvtx --capture-range=cudaProfilerApi \
    --capture-range-end=stop --force-overwrite true -o slogs/rebuttal/prof/realmeta_$m \
    torchrun --nnodes=1 --nproc-per-node=1 --master-port=29670 dlrm_pytorch.py \
    --feature-interaction-op=cat --epochs=1 --threshold=0.5 \
    --dataset-type meta --data-path "$sp_dir" --num-sparse-features=788 \
    --num-dense-features=13 --bottom-mlp-sizes=256,512,256 --top-mlp-sizes=512,256,128,1 \
    --embedding-dim=32 --tt-rank=32,32 --local-mini-batch-size=8192 \
    --embedding-type=$m --pipeline-type=wo --nvtx --iters=24 --warmup-iter=15 --num-workers=32 \
    --log-file=slogs/rebuttal/prof/realmeta_$m.txt > slogs/rebuttal/prof/realmeta_$m.log 2>&1
  st=$?; wall=$(($(date +%s)-t0))
  echo "$m exit=$st wall=${wall}s :: $(grep -oE 'Time per Iteration: [0-9.]+ms' slogs/rebuttal/prof/realmeta_$m.txt 2>/dev/null)" | tee -a "$RES"
done
echo "REALMETA E2E COMPLETE"
