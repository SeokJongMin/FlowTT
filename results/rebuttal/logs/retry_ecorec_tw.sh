#!/bin/bash
source /home/sjm/anaconda3/etc/profile.d/conda.sh && conda activate ttrec
export MKL_THREADING_LAYER=GNU
cd /home/sjm/ttrec/custom_dlrm
sp_dir="/data/sjm/ecorec/dlrm_pt/2022/splits"; D=slogs/rebuttal/remeasure
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --nnodes=1 --nproc-per-node=4 --master-port=29720 dlrm_pytorch.py \
  --feature-interaction-op=cat --epochs=1 --threshold=0.5 \
  --dataset-type meta --data-path "$sp_dir" --num-sparse-features=788 \
  --num-dense-features=13 --bottom-mlp-sizes=256,512,256 --top-mlp-sizes=512,256,128,1 \
  --embedding-dim=32 --tt-rank=32,32 --local-mini-batch-size=8192 \
  --embedding-type=ecorec --pipeline-type=tw --num-micro-batches=4 --nvtx --iters=8 --warmup-iter=5 \
  --num-workers=16 --log-file=$D/r4retry2_ecorec.txt > $D/r4retry2_ecorec.log 2>&1
echo "ecorec/tw exit=$? :: $(grep -oE 'Time per Iteration: [0-9.]+ms' $D/r4retry2_ecorec.txt 2>/dev/null | tail -1)" > slogs/rebuttal/REMEASURE_R4_ecorec2.txt
echo "ECOREC RETRY2 DONE"
