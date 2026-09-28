#!/bin/bash
source /home/sjm/anaconda3/etc/profile.d/conda.sh && conda activate ttrec
cd /home/sjm/ttrec/custom_dlrm
sp_dir="/data/sjm/ecorec/dlrm_pt/2022/splits"
RES=slogs/rebuttal/exp1_results.txt; : > "$RES"
for m in flowtt ecorec elrec fbttrec; do
  echo "=== $m (single-GPU, full meta-788) ===" >> "$RES"
  t0=$(date +%s)
  CUDA_VISIBLE_DEVICES=0 torchrun --nnodes=1 --nproc-per-node=1 --master-port=29610 dlrm_pytorch.py \
    --feature-interaction-op='cat' --epochs=1 --threshold=0.5 --dataset-type meta --data-path "${sp_dir}" \
    --num-sparse-features=788 --save-path="/home/sjm/custom_dlrm/model_pt" --num-dense-features=13 \
    --bottom-mlp-sizes="256,512,256" --embedding-dim=32 --top-mlp-sizes="512,256,128,1" \
    --local-mini-batch-size=8192 --embedding-type="$m" --pipeline-type='wo' --tt-rank="32,32" \
    --iters=256 --warmup-iter=20 --num-workers=32 --log-file="slogs/rebuttal/exp1_${m}.txt" \
    > "slogs/rebuttal/exp1_${m}.log" 2>&1
  st=$?; wall=$(($(date +%s)-t0))
  echo "exit=$st wall=${wall}s :: $(cat slogs/rebuttal/exp1_${m}.txt 2>/dev/null)" >> "$RES"
  echo "$m done exit=$st wall=${wall}s"
done
echo "EXP1 COMPLETE"
