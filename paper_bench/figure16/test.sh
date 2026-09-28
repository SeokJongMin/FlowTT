# !/bin/bash

root_dir=$(dirname $(realpath $0))
cuda_visible_devices=${1:-"0,1,2,3"}
local_batch_size=${2:-"8192"}
nnodes=${3:-1}
nprocs=${4:-4}
run_script_dir=${5:-"${root_dir}/e2e.py"}
results_file=${6:-"${root_dir}/slogs/test_results.txt"}

run_script="${run_script_dir}"
profile="ncu --target-processes all --nvtx --nvtx-include "fwd(key:1)" --set full --section ComputeWorkloadAnalysis --section MemoryWorkloadAnalysis --section MemoryWorkloadAnalysis_Chart --section SpeedOfLight_RooflineChart --launch-skip 5 --launch-count 1 " # "\nsys profile --trace=cuda,nvtx "

sp_dir="/data/sjm/ecorec/datasets/dlrm_pt/2022/splits"
nprocs=$(echo $(echo $cuda_visible_devices | tr ',' ' ') | wc -w)
echo=$nproc

echo ${run_script}

if [ ! -d "${root_dir}/slogs" ]; then
    mkdir -p "${root_dir}/slogs"
fi
# Batch-wise pipeline + Reordering
echo "=======================================" > ${results_file}
for num_global_keys in 480 240
do
    for local_batch_size in 8192 4096 2048 1024
    do
        echo "Dataset: Model-FBTT Meta-${num_global_keys}: " >> ${results_file}
        #export NCCL_DEBUG=INFO
        profile_export_name="--export=FBTT_meta${num_global_keys}_local_bs${local_batch_size} "
        CUDA_VISIBLE_DEVICES=$cuda_visible_devices ${profile}${profile_export_name}torchrun --nnodes=${nnodes} --nproc-per-node=${nprocs} ${run_script} --launch=torch \
            --local_batch_size=${local_batch_size} --skew_degree=1 \
            --parallel=mp --model=FBTT --num_micro_uidx=4 --reordering \
            --sp_dir=${sp_dir} --num_micro_batches=4 --sharding_method=greed \
            --num_global_keys=${num_global_keys} --log_file="${root_dir}/slogs/test_temp.txt"
        cat ${root_dir}/slogs/test_temp.txt >> ${results_file}
        echo "Dataset: Model-ELRec Meta-${num_global_keys}: " >> ${results_file}
        profile_export_name="--export=ELRec_meta${num_global_keys}_local_bs${local_batch_size} "
        CUDA_VISIBLE_DEVICES=$cuda_visible_devices ${profile}${profile_export_name}torchrun --nnodes=${nnodes} --nproc-per-node=${nprocs} ${run_script} --launch=torch \
            --local_batch_size=${local_batch_size} --skew_degree=1 \
            --parallel=mp --model=ELRec --num_micro_uidx=4 --reordering \
            --sp_dir=${sp_dir} --num_micro_batches=4 --sharding_method=greed \
            --num_global_keys=${num_global_keys} --log_file="${root_dir}/slogs/test_temp.txt"
        cat ${root_dir}/slogs/test_temp.txt >> ${results_file}
        echo "Dataset: Model-EcoRec Meta-${num_global_keys}: " >> ${results_file}
        profile_export_name="--export=EcoRec_meta${num_global_keys}_local_bs${local_batch_size} "
        #export NCCL_DEBUG=INFO
        CUDA_VISIBLE_DEVICES=$cuda_visible_devices ${profile}${profile_export_name}torchrun --nnodes=${nnodes} --nproc-per-node=${nprocs} ${run_script} --launch=torch \
            --local_batch_size=${local_batch_size} --skew_degree=1 \
            --parallel=mp --model=EcoRec --num_micro_uidx=4 --reordering \
            --sp_dir=${sp_dir} --num_micro_batches=4 --sharding_method=greed \
            --num_global_keys=${num_global_keys} --log_file="${root_dir}/slogs/test_temp.txt"
        cat ${root_dir}/slogs/test_temp.txt >> ${results_file}
        echo "Dataset: Model-FlashTT Meta-${num_global_keys}: " >> ${results_file}
        profile_export_name="--export=FlashTT_meta${num_global_keys}_local_bs${local_batch_size} "
        CUDA_VISIBLE_DEVICES=$cuda_visible_devices ${profile}${profile_export_name}torchrun --nnodes=${nnodes} --nproc-per-node=${nprocs} ${run_script} --launch=torch \
            --local_batch_size=${local_batch_size} --skew_degree=1 \
            --parallel=mp --model=FlashTT --num_micro_uidx=4 --reordering \
            --sp_dir=${sp_dir} --num_micro_batches=4 --sharding_method=greed \
            --num_global_keys=${num_global_keys} --log_file="${root_dir}/slogs/test_temp.txt"
        cat ${root_dir}/slogs/test_temp.txt >> ${results_file}
    done
done
