#!/bin/bash
source /home/sjm/anaconda3/etc/profile.d/conda.sh && conda activate ttrec
export MKL_THREADING_LAYER=GNU
cd /home/sjm/ttrec/custom_dlrm
sp_dir="/data/sjm/ecorec/dlrm_pt/2022/splits"; D=slogs/rebuttal/remeasure
RES=slogs/rebuttal/REMEASURE_R4_retry.txt; : > "$RES"
port=29700
for m in ecorec fbttrec; do
  CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --nnodes=1 --nproc-per-node=4 --master-port=$port dlrm_pytorch.py \
    --feature-interaction-op=cat --epochs=1 --threshold=0.5 \
    --dataset-type meta --data-path "$sp_dir" --num-sparse-features=788 \
    --num-dense-features=13 --bottom-mlp-sizes=256,512,256 --top-mlp-sizes=512,256,128,1 \
    --embedding-dim=32 --tt-rank=32,32 --local-mini-batch-size=8192 \
    --embedding-type=$m --pipeline-type=tw --num-micro-batches=4 --nvtx --iters=8 --warmup-iter=5 \
    --num-workers=16 --log-file=$D/r4retry_${m}.txt > $D/r4retry_${m}.log 2>&1
  echo "$m/tw exit=$? :: $(grep -oE 'Time per Iteration: [0-9.]+ms' $D/r4retry_${m}.txt 2>/dev/null | tail -1)" | tee -a "$RES"
  port=$((port+5)); sleep 10
done
echo "R4 RETRY COMPLETE"
