#!/bin/bash
source /home/sjm/anaconda3/etc/profile.d/conda.sh && conda activate ttrec
cd /home/sjm/ttrec/custom_dlrm
RES=slogs/rebuttal/exp1inf_results.txt; : > "$RES"
for m in flowtt ecorec elrec fbttrec; do
  t0=$(date +%s)
  CUDA_VISIBLE_DEVICES=0 torchrun --nnodes=1 --nproc-per-node=1 --master-port=29650 dlrm_pytorch.py \
    --feature-interaction-op='cat' --epochs=1 --threshold=0.5 --inference-only \
    --dataset-type avazu --data-path /data/sjm --processed-data-file meta788_full.npz --num-sparse-features=788 \
    --save-path="/home/sjm/custom_dlrm/model_pt" --num-dense-features=13 \
    --bottom-mlp-sizes="256,512,256" --embedding-dim=32 --top-mlp-sizes="512,256,128,1" \
    --local-mini-batch-size=8192 --embedding-type="$m" --pipeline-type='wo' --tt-rank="32,32" \
    --warmup-iter=20 --test-num-workers=8 --log-file="slogs/rebuttal/exp1inf_${m}.txt" \
    > "slogs/rebuttal/exp1inf_${m}.log" 2>&1
  st=$?; echo "$m exit=$st wall=$(($(date +%s)-t0))s :: $(grep -oE 'Time per Iteration: [0-9.]+ms' slogs/rebuttal/exp1inf_${m}.txt 2>/dev/null)" | tee -a "$RES"
done
echo "EXP1INF COMPLETE"
