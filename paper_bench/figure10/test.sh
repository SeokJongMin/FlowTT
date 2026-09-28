# !/bin/bash

root_dir=$(dirname $(realpath $0))
cuda_visible_devices=${1:-"0,1,2,3"}
local_batch_size=${2:-"8192"}
nnodes=${3:-1}
nprocs=${4:-4}
run_script_dir=${5:-"${root_dir}/e2e.py"}
results_file=${6:-"${root_dir}/slogs/results.txt"}

run_script="${run_script_dir}"
profile="nsys profile --trace=cuda,nvtx --force-overwrite true "
#profile="ncu --target-processes all --nvtx --nvtx-include "embedding_fwd/" --profile-from-start off --set full --section ComputeWorkloadAnalysis --section MemoryWorkloadAnalysis --section MemoryWorkloadAnalysis_Chart --section SpeedOfLight_RooflineChart " # "\nsys profile --trace=cuda,nvtx "
sp_dir="/data/sjm/ecorec/datasets/dlrm_pt/2022/splits"
nprocs=$(echo $(echo $cuda_visible_devices | tr ',' ' ') | wc -w)
echo=$nproc

echo ${run_script}

if [ ! -d "${root_dir}/slogs" ]; then
    mkdir -p "${root_dir}/slogs"
fi
echo "=======================================================" > ${results_file}
# Batch-wise pipeline + Reordering
for num_global_keys in 788 480 240
do
    for local_batch_size in 8192 4096 2048 #1024
    do
        
        echo "Dataset: Model-FlashTT Meta-${num_global_keys} Local Batch Size: ${local_batch_size}" >> ${results_file}
        profile_export_name="--output=FlashTT_meta${num_global_keys}_local_bs${local_batch_size} " 
        #profile_export_name="--export=FlashTT_meta${num_global_keys}_local_bs${local_batch_size} "
        # export NCCL_DEBUG=INFO
        # export CUDA_LAUNCH_BLOCKING=1
        # export TORCH_USE_CUDA_DSA=1
        # export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
        # export NCCL_ASYNC_ERROR_HANDLING=1
        # export TORCH_DISTRIBUTED_TIMEOUT=3600
        export PYTHONPATH="/home/sjm/TTRec:$PYTHONPATH"
        export LD_LIBRARY_PATH="/home/sjm/anaconda3/envs/sjm/lib/python3.11/site-packages/torch/lib:${LD_LIBRARY_PATH}" 
        CUDA_VISIBLE_DEVICES=$cuda_visible_devices ${profile}${profile_export_name}torchrun --nnodes=${nnodes} --nproc-per-node=${nprocs} ${run_script} --launch=torch \
            --local_batch_size=${local_batch_size} --skew_degree=1 \
            --parallel=mp --model=FlashTT --num_micro_uidx=4 --reordering \
            --sp_dir=${sp_dir} --num_micro_batches=4 --sharding_method=greed \
            --num_global_keys=${num_global_keys} --log_file="${root_dir}/slogs/test_temp.txt"
        cat ${root_dir}/slogs/test_temp.txt >> ${results_file}
        echo "Dataset: Model-EcoRec Meta-${num_global_keys} Local Batch Size: ${local_batch_size}" >> ${results_file}
        profile_export_name="--output=EcoRec_meta${num_global_keys}_local_bs${local_batch_size} " 
        #profile_export_name="--export=EcoRec_meta${num_global_keys}_local_bs${local_batch_size} "
        #export NCCL_DEBUG=INFO
        CUDA_VISIBLE_DEVICES=$cuda_visible_devices ${profile}${profile_export_name}torchrun --nnodes=${nnodes} --nproc-per-node=${nprocs} ${run_script} --launch=torch \
            --local_batch_size=${local_batch_size} --skew_degree=1 \
            --parallel=mp --model=EcoRec --num_micro_uidx=4 --reordering \
            --sp_dir=${sp_dir} --num_micro_batches=4 --sharding_method=greed \
            --num_global_keys=${num_global_keys} --log_file="${root_dir}/slogs/test_temp.txt"
        cat ${root_dir}/slogs/test_temp.txt >> ${results_file}
        
        
        echo "Dataset: Model-ELRec Meta-${num_global_keys} Local Batch Size: ${local_batch_size}" >> ${results_file}
        profile_export_name="--output=ELRec_meta${num_global_keys}_local_bs${local_batch_size} " 
        #profile_export_name="--export=ELRec_meta${num_global_keys}_local_bs${local_batch_size} "
        CUDA_VISIBLE_DEVICES=$cuda_visible_devices ${profile}${profile_export_name}torchrun --nnodes=${nnodes} --nproc-per-node=${nprocs} ${run_script} --launch=torch \
            --local_batch_size=${local_batch_size} --skew_degree=1 \
            --parallel=mp --model=ELRec --num_micro_uidx=4 --reordering \
            --sp_dir=${sp_dir} --num_micro_batches=4 --sharding_method=greed \
            --num_global_keys=${num_global_keys} --log_file="${root_dir}/slogs/test_temp.txt"
        cat ${root_dir}/slogs/test_temp.txt >> ${results_file}
        
        echo "Dataset: Model-FBTT Meta-${num_global_keys} Local Batch Size: ${local_batch_size}" >> ${results_file}
        #export NCCL_DEBUG=INFO
        profile_export_name="--output=FBTT_meta${num_global_keys}_local_bs${local_batch_size} " 
        #profile_export_name="--export=FBTT_meta${num_global_keys}_local_bs${local_batch_size} "
        CUDA_VISIBLE_DEVICES=$cuda_visible_devices ${profile}${profile_export_name}torchrun --nnodes=${nnodes} --nproc-per-node=${nprocs} ${run_script} --launch=torch \
            --local_batch_size=${local_batch_size} --skew_degree=1 \
            --parallel=mp --model=FBTT --num_micro_uidx=4 --reordering \
            --sp_dir=${sp_dir} --num_micro_batches=4 --sharding_method=greed \
            --num_global_keys=${num_global_keys} --log_file="${root_dir}/slogs/test_temp.txt"
        cat ${root_dir}/slogs/test_temp.txt >> ${results_file}
        echo "=======================================================" >> ${results_file}
    done
done
