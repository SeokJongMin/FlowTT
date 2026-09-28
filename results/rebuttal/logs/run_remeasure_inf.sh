#!/bin/bash
# Inference end-to-end latency (Table 3 single-GPU, Table 4 4-GPU tw), Meta-788, no nsys.
# test-num-workers raised so the meta test loader is not I/O-bound (compute-bound timing).
source /home/sjm/anaconda3/etc/profile.d/conda.sh && conda activate ttrec
export MKL_THREADING_LAYER=GNU
cd /home/sjm/ttrec/custom_dlrm
sp_dir="/data/sjm/ecorec/dlrm_pt/2022/splits"; D=slogs/rebuttal/remeasure; mkdir -p "$D"
R3=slogs/rebuttal/REMEASURE_R3_inf.txt; : > "$R3"
R4=slogs/rebuttal/REMEASURE_R4_inf.txt; : > "$R4"

echo "=== Table 3 inference: single-GPU Meta-788 (inference-only, test-workers 32) ==="
for m in flowtt ecorec elrec fbttrec; do
  CUDA_VISIBLE_DEVICES=0 torchrun --nnodes=1 --nproc-per-node=1 --master-port=29674 dlrm_pytorch.py \
    --feature-interaction-op=cat --epochs=1 --threshold=0.5 \
    --dataset-type meta --data-path "$sp_dir" --num-sparse-features=788 \
    --num-dense-features=13 --bottom-mlp-sizes=256,512,256 --top-mlp-sizes=512,256,128,1 \
    --embedding-dim=32 --tt-rank=32,32 --local-mini-batch-size=8192 --test-local-mini-batch-size=8192 \
    --embedding-type=$m --pipeline-type=wo --inference-only --nvtx --iters=24 --warmup-iter=15 \
    --num-workers=32 --test-num-workers=32 --log-file=$D/r3inf_$m.txt > $D/r3inf_$m.log 2>&1
  echo "$m :: $(grep -oE 'Time per Iteration: [0-9.]+ms' $D/r3inf_$m.txt | tail -1)" | tee -a "$R3"
done

echo "=== Table 4 inference: 4-GPU tw Meta-788 (inference-only, test-workers 16) ==="
for m in flowtt ecorec elrec fbttrec; do
  CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --nnodes=1 --nproc-per-node=4 --master-port=29684 dlrm_pytorch.py \
    --feature-interaction-op=cat --epochs=1 --threshold=0.5 \
    --dataset-type meta --data-path "$sp_dir" --num-sparse-features=788 \
    --num-dense-features=13 --bottom-mlp-sizes=256,512,256 --top-mlp-sizes=512,256,128,1 \
    --embedding-dim=32 --tt-rank=32,32 --local-mini-batch-size=8192 --test-local-mini-batch-size=8192 \
    --embedding-type=$m --pipeline-type=tw --num-micro-batches=4 --inference-only --nvtx --iters=8 --warmup-iter=5 \
    --num-workers=16 --test-num-workers=16 --log-file=$D/r4inf_${m}.txt > $D/r4inf_${m}.log 2>&1
  echo "$m/tw :: $(grep -oE 'Time per Iteration: [0-9.]+ms' $D/r4inf_${m}.txt | tail -1)" | tee -a "$R4"
done
echo "INF REMEASURE COMPLETE"
