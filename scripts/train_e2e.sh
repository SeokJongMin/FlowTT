#!/bin/bash

# Configuration
local_batch_size=8192
nnodes=1
nprocs=4
cuda_visible_devices="0,1,2,3"

profile=""

echo "Running Avazu Training End-to-End with FlowTT"

CUDA_VISIBLE_DEVICES=$cuda_visible_devices torchrun --nnodes=${nnodes} --nproc-per-node=${nprocs} \
    /home/sjm/ttrec/custom_dlrm/dlrm_pytorch.py --feature-interaction-op='cat' \
    --epochs=1 --threshold=0.5 \
    --dataset-type avazu --data-path="/data/sjm" --processed-data-file="avazu_processed.npz" --num-sparse-features=22 \
    --save-path="/home/sjm/custom_dlrm/model_pt" \
    --num-dense-features=13 --bottom-mlp-sizes="256,512,256" --embedding-dim=32 --top-mlp-sizes="512,256,128,1" \
    --local-mini-batch-size=${local_batch_size} \
    --embedding-type="flowtt" --pipeline-type='wo' --tt-rank="8,8" \
    2>&1 | tee /home/sjm/ttrec/slogs/train_avazu_flowtt.log

echo "Done"
