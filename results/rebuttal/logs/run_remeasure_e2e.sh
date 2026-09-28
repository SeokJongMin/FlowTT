#!/bin/bash
# Re-measure Tab.R3 (single-GPU) and Tab.R4 (4-GPU tw) Meta-788 end-to-end, A6000.
# Same flags as run_realmeta_e2e.sh / run_tw_e2e.sh but WITHOUT nsys (cleaner Time per Iteration).
source /home/sjm/anaconda3/etc/profile.d/conda.sh && conda activate ttrec
export MKL_THREADING_LAYER=GNU
cd /home/sjm/ttrec/custom_dlrm
sp_dir="/data/sjm/ecorec/dlrm_pt/2022/splits"
D=slogs/rebuttal/remeasure; mkdir -p "$D"
R3=slogs/rebuttal/REMEASURE_R3.txt; : > "$R3"
R4=slogs/rebuttal/REMEASURE_R4.txt; : > "$R4"

echo "=== Tab.R3: single-GPU Meta-788 e2e (num-workers=32, iters=24, warmup=15) ==="
for m in flowtt ecorec elrec fbttrec; do
  CUDA_VISIBLE_DEVICES=0 torchrun --nnodes=1 --nproc-per-node=1 --master-port=29671 dlrm_pytorch.py \
    --feature-interaction-op=cat --epochs=1 --threshold=0.5 \
    --dataset-type meta --data-path "$sp_dir" --num-sparse-features=788 \
    --num-dense-features=13 --bottom-mlp-sizes=256,512,256 --top-mlp-sizes=512,256,128,1 \
    --embedding-dim=32 --tt-rank=32,32 --local-mini-batch-size=8192 \
    --embedding-type=$m --pipeline-type=wo --nvtx --iters=24 --warmup-iter=15 --num-workers=32 \
    --log-file=$D/r3_$m.txt > $D/r3_$m.log 2>&1
  echo "$m :: $(grep -oE 'Time per Iteration: [0-9.]+ms' $D/r3_$m.txt | tail -1)" | tee -a "$R3"
done

echo "=== Tab.R4: 4-GPU tw pipeline Meta-788 (num-workers=16, iters=8, warmup=5, micro=4) ==="
for m in flowtt ecorec elrec fbttrec; do
  CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --nnodes=1 --nproc-per-node=4 --master-port=29681 dlrm_pytorch.py \
    --feature-interaction-op=cat --epochs=1 --threshold=0.5 \
    --dataset-type meta --data-path "$sp_dir" --num-sparse-features=788 \
    --num-dense-features=13 --bottom-mlp-sizes=256,512,256 --top-mlp-sizes=512,256,128,1 \
    --embedding-dim=32 --tt-rank=32,32 --local-mini-batch-size=8192 \
    --embedding-type=$m --pipeline-type=tw --num-micro-batches=4 --nvtx --iters=8 --warmup-iter=5 \
    --num-workers=16 --log-file=$D/r4_${m}.txt > $D/r4_${m}.log 2>&1
  echo "$m/tw :: $(grep -oE 'Time per Iteration: [0-9.]+ms' $D/r4_${m}.txt | tail -1)" | tee -a "$R4"
done
echo "REMEASURE COMPLETE"
