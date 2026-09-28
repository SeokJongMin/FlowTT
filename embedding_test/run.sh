root_dir=$(dirname $(realpath $0))
run_script=${1:-"$root_dir/tt_emb_perf.py"}
results_file=${2:-"$root_dir/slogs/results.txt"}
nnodes=${3:-1}
nprocs=${4:-1}
cuda_visible_devices=${5:-"0"}
# profile="ncu --target-processes all --nvtx --nvtx-include "embedding_fwd/" --profile-from-start off --set full --section ComputeWorkloadAnalysis --section MemoryWorkloadAnalysis --section MemoryWorkloadAnalysis_Chart --section SpeedOfLight_RooflineChart " 
profile="nsys profile --trace=cuda,nvtx --capture-range=cudaProfilerApi --capture-range-end=stop --force-overwrite true"
export PYTHONPATH="$root_dir:$PYTHONPATH"
echo "============Starting Profiling============" > ${results_file}
# for num_global_keys in 788 #240 480 
# do
#     for batch_size in 32768 16384 8192 #4096 2048 1024
#     do
#         echo "============ Feature num: ${num_global_keys}, Batch size: ${batch_size} ================" >> ${results_file}
#         # profile_export_name="--output=${root_dir}/nsys_report/FlowTT_no_optim_Kernel_Only_meta${num_global_keys}_local_bs${batch_size}"
#         # profile_total="${profile} ${profile_export_name} " 
#         # CUDA_VISIBLE_DEVICES=${cuda_visible_devices} ${profile_total}torchrun --nnodes=${nnodes} --nproc-per-node=${nprocs} ${run_script} \
#         # --dataset-type meta --num-sparse-features=${num_global_keys} --local-mini-batch-size=${batch_size} --log-file=${results_file} --embedding-type="flowtt_no_optim" --inference-only --nvtx --tt-rank="32,32"

#         # profile_export_name="--output=${root_dir}/nsys_report/FlowTT_ws_pt_Kernel_Only_meta${num_global_keys}_local_bs${batch_size}" 
#         # profile_total="${profile} ${profile_export_name} " 
#         # CUDA_VISIBLE_DEVICES=${cuda_visible_devices} ${profile_total}torchrun --nnodes=${nnodes} --nproc-per-node=${nprocs} ${run_script} \
#         # --dataset-type meta --num-sparse-features=${num_global_keys} --local-mini-batch-size=${batch_size} --log-file=${results_file} --embedding-type="flowtt_pt_ws" --inference-only --nvtx --tt-rank="32,32"

#         # profile_export_name="--output=${root_dir}/nsys_report/FlowTT_no_dedup_Kernel_Only_meta${num_global_keys}_local_bs${batch_size}"
#         # profile_total="${profile} ${profile_export_name} " 
#         # CUDA_VISIBLE_DEVICES=${cuda_visible_devices} ${profile_total}torchrun --nnodes=${nnodes} --nproc-per-node=${nprocs} ${run_script} \
#         # --dataset-type meta --num-sparse-features=${num_global_keys} --local-mini-batch-size=${batch_size} --log-file=${results_file} --embedding-type="flowtt_no_dedup" --nvtx --tt-rank="32,32" --inference-only 

#         profile_export_name="--output=${root_dir}/nsys_report/FlowTT_unique_only_Kernel_Only_meta${num_global_keys}_local_bs${batch_size}"
#         profile_total="${profile} ${profile_export_name} " 
#         CUDA_VISIBLE_DEVICES=${cuda_visible_devices} ${profile_total}torchrun --nnodes=${nnodes} --nproc-per-node=${nprocs} ${run_script} \
#         --dataset-type meta --num-sparse-features=${num_global_keys} --local-mini-batch-size=${batch_size} --log-file=${results_file} --embedding-type="flowtt_unique_only" --nvtx --tt-rank="32,32" --inference-only         

#         profile_export_name="--output=${root_dir}/nsys_report/FlowTT_Kernel_Only_meta${num_global_keys}_local_bs${batch_size}"
#         profile_total="${profile} ${profile_export_name} " 
#         CUDA_VISIBLE_DEVICES=${cuda_visible_devices} ${profile_total}torchrun --nnodes=${nnodes} --nproc-per-node=${nprocs} ${run_script} \
#         --dataset-type meta --num-sparse-features=${num_global_keys} --local-mini-batch-size=${batch_size} --log-file=${results_file} --embedding-type="flowtt" --nvtx --tt-rank="32,32" --inference-only 

#         # profile_export_name="--output=${root_dir}/nsys_report/EcoRec_Kernel_Only_meta${num_global_keys}_local_bs${batch_size} " 
#         # profile_total="${profile} ${profile_export_name} " 
#         # CUDA_VISIBLE_DEVICES=${cuda_visible_devices} ${profile_total}torchrun --nnodes=${nnodes} --nproc-per-node=${nprocs} ${run_script} \
#         # --dataset-type meta --num-sparse-features=${num_global_keys} --local-mini-batch-size=${batch_size} --log-file=${results_file} --embedding-type="ecorec" --inference-only --nvtx --tt-rank="32,32"

#         # profile_export_name="--output=${root_dir}/nsys_report/ELRec_Kernel_Only_meta${num_global_keys}_local_bs${batch_size} " 
#         # profile_total="${profile} ${profile_export_name} " 
#         # CUDA_VISIBLE_DEVICES=${cuda_visible_devices} ${profile_total}torchrun --nnodes=${nnodes} --nproc-per-node=${nprocs} ${run_script} \
#         # --dataset-type meta --num-sparse-features=${num_global_keys} --local-mini-batch-size=${batch_size} --log-file=${results_file} --embedding-type="elrec" --inference-only --nvtx --tt-rank="32,32"

#         # profile_export_name="--output=${root_dir}/nsys_report/FBTT_Kernel_Only_meta${num_global_keys}_local_bs${batch_size} " 
#         # profile_total="${profile} ${profile_export_name} " 
#         # CUDA_VISIBLE_DEVICES=${cuda_visible_devices} ${profile_total}torchrun --nnodes=${nnodes} --nproc-per-node=${nprocs} ${run_script} \
#         # --dataset-type meta --num-sparse-features=${num_global_keys} --local-mini-batch-size=${batch_size} --log-file=${results_file} --embedding-type="fbttrec" --inference-only --nvtx --tt-rank="32,32"
#     done
# done


for num_global_keys in 788 240 480 
do
    for batch_size in 32768 16384 8192 #4096 2048 1024
    do
        echo "============ Feature num: ${num_global_keys}, Batch size: ${batch_size} ================" >> ${results_file}
        profile_export_name="--output=${root_dir}/nsys_report/FlowTT_no_dedup_Kernel_Only_meta${num_global_keys}_local_bs${batch_size}"
        profile_total="${profile} ${profile_export_name} " 
        CUDA_VISIBLE_DEVICES=${cuda_visible_devices} ${profile_total}torchrun --nnodes=${nnodes} --nproc-per-node=${nprocs} ${run_script} \
        --dataset-type meta --num-sparse-features=${num_global_keys} --local-mini-batch-size=${batch_size} --log-file=${results_file} --embedding-type="flowtt_no_dedup" --nvtx --tt-rank="32,32" --inference-only
        
        profile_export_name="--output=${root_dir}/nsys_report/FlowTT_unique_only_Kernel_Only_meta${num_global_keys}_local_bs${batch_size}"
        profile_total="${profile} ${profile_export_name} " 
        CUDA_VISIBLE_DEVICES=${cuda_visible_devices} ${profile_total}torchrun --nnodes=${nnodes} --nproc-per-node=${nprocs} ${run_script} \
        --dataset-type meta --num-sparse-features=${num_global_keys} --local-mini-batch-size=${batch_size} --log-file=${results_file} --embedding-type="flowtt_unique_only" --nvtx --tt-rank="32,32" --inference-only 

        profile_export_name="--output=${root_dir}/nsys_report/FlowTT_Kernel_Only_meta${num_global_keys}_local_bs${batch_size}"
        profile_total="${profile} ${profile_export_name} " 
        CUDA_VISIBLE_DEVICES=${cuda_visible_devices} ${profile_total}torchrun --nnodes=${nnodes} --nproc-per-node=${nprocs} ${run_script} \
        --dataset-type meta --num-sparse-features=${num_global_keys} --local-mini-batch-size=${batch_size} --log-file=${results_file} --embedding-type="flowtt" --nvtx --tt-rank="32,32" --inference-only 
    done
done
# ['pytorch', 'elrec', 'ecorec', "fbttrec", "flowtt", "flowtt_no_optim", "flowtt_pt_ws"]
