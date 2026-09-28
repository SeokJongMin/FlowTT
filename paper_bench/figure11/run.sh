root_dir=$(dirname $(realpath $0))
run_script=${1:-"$root_dir/tt_emb_perf.py"}
results_file=${2:-"$root_dir/slogs/results.txt"}
nnodes=${3:-1}
nprocs=${4:-1}
cuda_visible_devices=${5:-"0"}
memory_scope=${6:-"end2end"}
memory_debug=${7:-0}

memory_args="--memory-scope=${memory_scope}"
if [ "${memory_debug}" = "1" ]; then
    memory_args="${memory_args} --memory-debug"
fi

# profile="ncu --target-processes all --nvtx --nvtx-include "embedding_fwd/" --profile-from-start off --set full --section ComputeWorkloadAnalysis --section MemoryWorkloadAnalysis --section MemoryWorkloadAnalysis_Chart --section SpeedOfLight_RooflineChart " 
profile="nsys profile --trace=cuda,nvtx --capture-range=cudaProfilerApi --capture-range-end=stop --force-overwrite true"
export PYTHONPATH="$root_dir:$PYTHONPATH"
echo "============Starting Profiling============" > ${results_file}
for num_global_keys in 240 480 788
do
    for batch_size in 32768 16384 8192 #4096 2048 1024
    do
        echo "============ Feature num: ${num_global_keys}, Batch size: ${batch_size} ================" >> ${results_file}
        profile_export_name="--output=${root_dir}/nsys_report/FlashTT_Kernel_Only_meta${num_global_keys}_local_bs${batch_size}"
        profile_total="${profile} ${profile_export_name} " 
        CUDA_VISIBLE_DEVICES=${cuda_visible_devices} ${profile_total}torchrun --nnodes=${nnodes} --nproc-per-node=${nprocs} ${run_script} \
        --feature-num=${num_global_keys} --batch-size=${batch_size} --log-file=${results_file} --model="FlashTT" ${memory_args}
        profile_export_name="--output=${root_dir}/nsys_report/EcoRec_Kernel_Only_meta${num_global_keys}_local_bs${batch_size} " 
        profile_total="${profile} ${profile_export_name} " 
        CUDA_VISIBLE_DEVICES=${cuda_visible_devices} ${profile_total}torchrun --nnodes=${nnodes} --nproc-per-node=${nprocs} ${run_script} \
        --feature-num=${num_global_keys} --batch-size=${batch_size} --log-file=${results_file} --model="EcoRec" ${memory_args}
        profile_export_name="--output=${root_dir}/nsys_report/ELRec_Kernel_Only_meta${num_global_keys}_local_bs${batch_size} " 
        profile_total="${profile} ${profile_export_name} " 
        CUDA_VISIBLE_DEVICES=${cuda_visible_devices} ${profile_total}torchrun --nnodes=${nnodes} --nproc-per-node=${nprocs} ${run_script} \
        --feature-num=${num_global_keys} --batch-size=${batch_size} --log-file=${results_file} --model="ELRec" ${memory_args}
        profile_export_name="--output=${root_dir}/nsys_report/FBTT_Kernel_Only_meta${num_global_keys}_local_bs${batch_size} " 
        profile_total="${profile} ${profile_export_name} " 
        CUDA_VISIBLE_DEVICES=${cuda_visible_devices} ${profile_total}torchrun --nnodes=${nnodes} --nproc-per-node=${nprocs} ${run_script} \
        --feature-num=${num_global_keys} --batch-size=${batch_size} --log-file=${results_file} --model="FBTT" ${memory_args}
    done
done


