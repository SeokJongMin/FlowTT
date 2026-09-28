#!/bin/bash
source /home/sjm/anaconda3/etc/profile.d/conda.sh && conda activate ttrec
cd /home/sjm/ttrec/custom_dlrm
sp_dir="/data/sjm/ecorec/dlrm_pt/2022/splits"; mkdir -p slogs/rebuttal/prof
RES=slogs/rebuttal/mgpu_comm_results.txt; : > "$RES"
run() { # method pipeline
  local m=$1 p=$2 t0=$(date +%s)
  CUDA_VISIBLE_DEVICES=0,1,2,3 nsys profile --trace=cuda,nvtx --capture-range=cudaProfilerApi \
    --capture-range-end=stop --force-overwrite true -o slogs/rebuttal/prof/mgpu_${m}_${p} \
    torchrun --nnodes=1 --nproc-per-node=4 --master-port=29680 dlrm_pytorch.py \
    --feature-interaction-op=cat --epochs=1 --threshold=0.5 \
    --dataset-type meta --data-path "$sp_dir" --num-sparse-features=788 \
    --num-dense-features=13 --bottom-mlp-sizes=256,512,256 --top-mlp-sizes=512,256,128,1 \
    --embedding-dim=32 --tt-rank=32,32 --local-mini-batch-size=8192 \
    --embedding-type=$m --pipeline-type=$p --num-micro-batches=4 --nvtx --iters=8 --warmup-iter=5 \
    --num-workers=16 --log-file=slogs/rebuttal/prof/mgpu_${m}_${p}.txt \
    > slogs/rebuttal/prof/mgpu_${m}_${p}.log 2>&1
  local st=$? wall=$(($(date +%s)-t0))
  echo "${m}/${p} exit=$st wall=${wall}s :: $(grep -oE 'Time per Iteration: [0-9.]+ms' slogs/rebuttal/prof/mgpu_${m}_${p}.txt 2>/dev/null)" | tee -a "$RES"
}
for m in flowtt ecorec elrec fbttrec; do run $m wo; done
run flowtt bw
run flowtt tw
echo "MGPU COMM COMPLETE"
