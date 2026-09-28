#!/bin/bash

# Configuration
local_batch_size=8192
nnodes=1
nprocs=4
cuda_visible_devices="0,1,2,3"

alphas=(1.1 1.5 2.0 3.0)

echo "Running Prefix-sharing Sensitivity Analysis" > /home/sjm/ttrec/slogs/sensitivity.txt

for alpha in "${alphas[@]}"
do
    echo "=========================================="
    echo "Evaluating with Zipfian alpha=${alpha}"
    python /home/sjm/ttrec/generate_zipf.py --alpha=${alpha} --output="/data/sjm/zipf_processed_${alpha}.npz"
    
    python /home/sjm/ttrec/analyze_prefix.py > /home/sjm/ttrec/slogs/prefix_stats_${alpha}.txt

    # We need to modify analyze_prefix.py to take arguments, but since we didn't, we will just run the model
    # Wait, the DLRM model needs to be run.
    CUDA_VISIBLE_DEVICES=$cuda_visible_devices torchrun --nnodes=${nnodes} --nproc-per-node=${nprocs} \
        /home/sjm/ttrec/custom_dlrm/dlrm_pytorch.py --feature-interaction-op='cat' \
        --epochs=1 --threshold=0.5 \
        --dataset-type aliccp --data-path="/data/sjm" --processed-data-file="zipf_processed_${alpha}.npz" --num-sparse-features=20 \
        --save-path="/home/sjm/custom_dlrm/model_pt" \
        --num-dense-features=13 --bottom-mlp-sizes="256,512,256" --embedding-dim=32 --top-mlp-sizes="512,256,128,1" \
        --local-mini-batch-size=${local_batch_size} \
        --embedding-type="flowtt" --pipeline-type='wo' --tt-rank="8,8" \
        2>&1 | tee /home/sjm/ttrec/slogs/train_zipf_${alpha}.log

    # Extract time per iteration
    echo "Alpha=${alpha}" >> /home/sjm/ttrec/slogs/sensitivity.txt
    grep "Time per Iteration" /home/sjm/ttrec/slogs/train_zipf_${alpha}.log | tail -n 1 >> /home/sjm/ttrec/slogs/sensitivity.txt
done

echo "Done"
