# profile="nsys profile --trace=cuda,nvtx "
# #profile=""


# CUDA_VISIBLE_DEVICES="0" ${profile}torchrun --nproc-per-node=1 --log_dir=/home/sjm/custom_dlrm/torchrun_log dlrm_pytorch.py --feature-interaction-op='dot' --epochs=1 --threshold=0.5 --data-path="/data/sjm/ecorec/datasets/kaggle" --save-path="/home/sjm/custom_dlrm/model_pt" --bottom-mlp-sizes="13,512,256,64,16" --embedding-dim=16 --local-mini-batch-size=16384 --embedding-type='flashtt' --pipeline-type='wo' --inference-only --nvtx --tt-rank="32,32" #--num-micro-batches=4 --save-model-bool #--load-model-bool
# CUDA_VISIBLE_DEVICES="0" ${profile}torchrun --nproc-per-node=1 --log_dir=/home/sjm/custom_dlrm/torchrun_log dlrm_pytorch.py --feature-interaction-op='dot' --epochs=1 --threshold=0.5 --data-path="/data/sjm/ecorec/datasets/kaggle" --save-path="/home/sjm/custom_dlrm/model_pt" --bottom-mlp-sizes="13,512,256,64,16" --embedding-dim=16 --local-mini-batch-size=16384 --embedding-type='ecorec' --pipeline-type='wo' --inference-only --nvtx --tt-rank="32,32" #--num-micro-batches=4 --save-model-bool #--load-model-bool
# CUDA_VISIBLE_DEVICES="0" ${profile}torchrun --nproc-per-node=1 --log_dir=/home/sjm/custom_dlrm/torchrun_log dlrm_pytorch.py --feature-interaction-op='dot' --epochs=1 --threshold=0.5 --data-path="/data/sjm/ecorec/datasets/kaggle" --save-path="/home/sjm/custom_dlrm/model_pt" --bottom-mlp-sizes="13,512,256,64,16" --embedding-dim=16 --local-mini-batch-size=16384 --embedding-type='elrec' --pipeline-type='wo' --inference-only --nvtx --tt-rank="32,32" #--num-micro-batches=4 --save-model-bool #--load-model-bool
# CUDA_VISIBLE_DEVICES="0" ${profile}torchrun --nproc-per-node=1 --log_dir=/home/sjm/custom_dlrm/torchrun_log dlrm_pytorch.py --feature-interaction-op='dot' --epochs=1 --threshold=0.5 --data-path="/data/sjm/ecorec/datasets/kaggle" --save-path="/home/sjm/custom_dlrm/model_pt" --bottom-mlp-sizes="13,512,256,64,16" --embedding-dim=16 --local-mini-batch-size=16384 --embedding-type='fbttrec' --pipeline-type='wo' --inference-only --nvtx --tt-rank="32,32" #--num-micro-batches=4 --save-model-bool #--load-model-bool

# CUDA_VISIBLE_DEVICES="0" ${profile}torchrun --nproc-per-node=1 --log_dir=/home/sjm/custom_dlrm/torchrun_log dlrm_pytorch.py --feature-interaction-op='dot' --epochs=1 --threshold=0.5 --data-path="/data/sjm/ecorec/datasets/kaggle" --save-path="/home/sjm/custom_dlrm/model_pt" --bottom-mlp-sizes="13,512,256,64,32" --embedding-dim=32 --local-mini-batch-size=16384 --embedding-type='flashtt' --pipeline-type='wo' --inference-only --nvtx --tt-rank="32,32" #--num-micro-batches=4 --save-model-bool #--load-model-bool
# CUDA_VISIBLE_DEVICES="0" ${profile}torchrun --nproc-per-node=1 --log_dir=/home/sjm/custom_dlrm/torchrun_log dlrm_pytorch.py --feature-interaction-op='dot' --epochs=1 --threshold=0.5 --data-path="/data/sjm/ecorec/datasets/kaggle" --save-path="/home/sjm/custom_dlrm/model_pt" --bottom-mlp-sizes="13,512,256,64,32" --embedding-dim=32 --local-mini-batch-size=16384 --embedding-type='ecorec' --pipeline-type='wo' --inference-only --nvtx --tt-rank="32,32" #--num-micro-batches=4 --save-model-bool #--load-model-bool
# CUDA_VISIBLE_DEVICES="0" ${profile}torchrun --nproc-per-node=1 --log_dir=/home/sjm/custom_dlrm/torchrun_log dlrm_pytorch.py --feature-interaction-op='dot' --epochs=1 --threshold=0.5 --data-path="/data/sjm/ecorec/datasets/kaggle" --save-path="/home/sjm/custom_dlrm/model_pt" --bottom-mlp-sizes="13,512,256,64,32" --embedding-dim=32 --local-mini-batch-size=16384 --embedding-type='elrec' --pipeline-type='wo' --inference-only --nvtx --tt-rank="32,32" #--num-micro-batches=4 --save-model-bool #--load-model-bool
# CUDA_VISIBLE_DEVICES="0" ${profile}torchrun --nproc-per-node=1 --log_dir=/home/sjm/custom_dlrm/torchrun_log dlrm_pytorch.py --feature-interaction-op='dot' --epochs=1 --threshold=0.5 --data-path="/data/sjm/ecorec/datasets/kaggle" --save-path="/home/sjm/custom_dlrm/model_pt" --bottom-mlp-sizes="13,512,256,64,32" --embedding-dim=32 --local-mini-batch-size=16384 --embedding-type='fbttrec' --pipeline-type='wo' --inference-only --nvtx --tt-rank="32,32" #--num-micro-batches=4 --save-model-bool #--load-model-bool

# CUDA_VISIBLE_DEVICES="0" ${profile}torchrun --nproc-per-node=1 --log_dir=/home/sjm/custom_dlrm/torchrun_log dlrm_pytorch.py --feature-interaction-op='dot' --epochs=1 --threshold=0.5 --data-path="/data/sjm/ecorec/datasets/kaggle" --save-path="/home/sjm/custom_dlrm/model_pt" --bottom-mlp-sizes="13,512,256,64" --embedding-dim=64 --local-mini-batch-size=16384 --embedding-type='flashtt' --pipeline-type='wo' --inference-only --nvtx --tt-rank="32,32" #--num-micro-batches=4 --save-model-bool #--load-model-bool
# CUDA_VISIBLE_DEVICES="0" ${profile}torchrun --nproc-per-node=1 --log_dir=/home/sjm/custom_dlrm/torchrun_log dlrm_pytorch.py --feature-interaction-op='dot' --epochs=1 --threshold=0.5 --data-path="/data/sjm/ecorec/datasets/kaggle" --save-path="/home/sjm/custom_dlrm/model_pt" --bottom-mlp-sizes="13,512,256,64" --embedding-dim=64 --local-mini-batch-size=16384 --embedding-type='ecorec' --pipeline-type='wo' --inference-only --nvtx --tt-rank="32,32" #--num-micro-batches=4 --save-model-bool #--load-model-bool
# CUDA_VISIBLE_DEVICES="0" ${profile}torchrun --nproc-per-node=1 --log_dir=/home/sjm/custom_dlrm/torchrun_log dlrm_pytorch.py --feature-interaction-op='dot' --epochs=1 --threshold=0.5 --data-path="/data/sjm/ecorec/datasets/kaggle" --save-path="/home/sjm/custom_dlrm/model_pt" --bottom-mlp-sizes="13,512,256,64" --embedding-dim=64 --local-mini-batch-size=16384 --embedding-type='elrec' --pipeline-type='wo' --inference-only --nvtx --tt-rank="32,32" #--num-micro-batches=4 --save-model-bool #--load-model-bool
# CUDA_VISIBLE_DEVICES="0" ${profile}torchrun --nproc-per-node=1 --log_dir=/home/sjm/custom_dlrm/torchrun_log dlrm_pytorch.py --feature-interaction-op='dot' --epochs=1 --threshold=0.5 --data-path="/data/sjm/ecorec/datasets/kaggle" --save-path="/home/sjm/custom_dlrm/model_pt" --bottom-mlp-sizes="13,512,256,64" --embedding-dim=64 --local-mini-batch-size=16384 --embedding-type='fbttrec' --pipeline-type='wo' --inference-only --nvtx --tt-rank="32,32" #--num-micro-batches=4 --save-model-bool #--load-model-bool

# CUDA_VISIBLE_DEVICES='' python dlrm_pytorch.py --dataset-type ttrec --sp_dir /data/sjm/ecorec/datasets/dlrm_pt/2022/splits --num_batches 1 --num-sparse-features 2 --embedding-dim 4 --bottom-mlp-sizes 8,4 --top-mlp-sizes 8,4,1 --test-local-mini-batch-size 256 --num-workers 0 --test-num-workers 0 --inference-only

root_dir=$(dirname $(realpath $0))
cuda_visible_devices=${1:-"0,1,2,3"}
local_batch_size=${2:-"8192"}
nnodes=${3:-1}
nprocs=${4:-4}
run_script_dir=${5:-"${root_dir}/dlrm_pytorch.py"}
results_file=${6:-"${root_dir}/slogs/results"}

run_script="${run_script_dir}"
profile="nsys profile --trace=cuda,nvtx --capture-range=cudaProfilerApi --capture-range-end=stop --force-overwrite true "
#profile="ncu --target-processes all --nvtx --nvtx-include "embedding_fwd/" --profile-from-start off --set full --section ComputeWorkloadAnalysis --section MemoryWorkloadAnalysis --section MemoryWorkloadAnalysis_Chart --section SpeedOfLight_RooflineChart " # "\nsys profile --trace=cuda,nvtx "
sp_dir="/data/sjm/ecorec/dlrm_pt/2022/splits"
terabyte_dir="/data/sjm/criteo_terabyte"
nprocs=$(echo $(echo $cuda_visible_devices | tr ',' ' ') | wc -w)
echo=$nproc

echo ${run_script}

if [ ! -d "${root_dir}/slogs" ]; then
    mkdir -p "${root_dir}/slogs"
fi
run_test_kaggle() {
    local model_name="$1"
    local embedding_type="$2"
    local local_batch_size="$3"
    local case_base="${model_name}_kaggle_local_bs${local_batch_size}"
    local case_name="${root_dir}/nsys_report/${case_base}"
    local temp_log="${root_dir}/slogs/test_kaggle.txt"
    local run_log="${root_dir}/slogs/${case_base}.log"

    echo "Dataset: Model-${model_name} Kaggle-26 Local Batch Size: ${local_batch_size}" >> "${results_file}_test_kaggle.txt"
    rm -f "${temp_log}" "${run_log}"

    set -o pipefail
    CUDA_VISIBLE_DEVICES=$cuda_visible_devices $profile "--output=${case_name}" torchrun --nnodes=${nnodes} --nproc-per-node=${nprocs} ${run_script} --feature-interaction-op='cat' \
    --epochs=1 --threshold=0.5 \
    --dataset-type kaggle --num-sparse-features=26 \
    --data-path="/data/sjm/ecorec/datasets/kaggle" \
    --save-path="/home/sjm/custom_dlrm/model_pt" \
    --num-dense-features=13 --bottom-mlp-sizes="256,512,256" --embedding-dim=32 --top-mlp-sizes="512,256,128,1" \
    --local-mini-batch-size=${local_batch_size} \
    --embedding-type="${embedding_type}" --pipeline-type='wo' --inference-only --nvtx --tt-rank="32,32" \
    --log-file="${temp_log}" 2>&1 | tee "${run_log}"
    local status=${PIPESTATUS[0]}
    set +o pipefail

    if [ -f "${temp_log}" ]; then
        cat "${temp_log}" >> "${results_file}_test_kaggle.txt"
    else
        echo "log missing because run failed (exit_code=${status}); see ${run_log}" >> "${results_file}_test_kaggle.txt"
    fi

    if [ ${status} -ne 0 ]; then
        echo "exit code: ${status}" >> "${results_file}_test_kaggle.txt"
        tail -n 40 "${run_log}" >> "${results_file}_test_kaggle.txt"
    fi
}

run_test_meta() {
    local model_name="$1"
    local embedding_type="$2"
    local num_global_keys="$3"
    local local_batch_size="$4"
    local embedding_dim="$5"
    local tt_rank="$6"
    local case_base="${model_name}_meta${num_global_keys}_local_bs${local_batch_size}_emb${embedding_dim}_tr${tt_rank}"
    local case_name="${root_dir}/nsys_report/${case_base}"
    local temp_log="${root_dir}/slogs/test_meta.txt"
    local run_log="${root_dir}/slogs/${case_base}.log"

    echo "Dataset: Model-${model_name} Meta-${num_global_keys} Local Batch Size: ${local_batch_size}" >> "${results_file}_test_meta.txt"
    rm -f "${temp_log}" "${run_log}"

    set -o pipefail
    CUDA_VISIBLE_DEVICES=$cuda_visible_devices $profile "--output=${case_name}" torchrun --nnodes=${nnodes} --nproc-per-node=${nprocs} ${run_script} --feature-interaction-op='cat' \
    --epochs=1 --threshold=0.5 \
    --dataset-type meta --data-path "${sp_dir}" --num-sparse-features=${num_global_keys} \
    --save-path="/home/sjm/custom_dlrm/model_pt" \
    --num-dense-features=13 --bottom-mlp-sizes="256,512,256" --embedding-dim=${embedding_dim} --top-mlp-sizes="512,256,128,1" \
    --local-mini-batch-size=${local_batch_size} \
    --embedding-type="${embedding_type}" --pipeline-type='wo' --nvtx --tt-rank="${tt_rank}" \
    --log-file="${temp_log}" 2>&1 | tee "${run_log}"
    local status=${PIPESTATUS[0]}
    set +o pipefail

    if [ -f "${temp_log}" ]; then
        cat "${temp_log}" >> "${results_file}_test_meta.txt"
    else
        echo "log missing because run failed (exit_code=${status}); see ${run_log}" >> "${results_file}_test_meta.txt"
    fi

    if [ ${status} -ne 0 ]; then
        echo "exit code: ${status}" >> "${results_file}_test_meta.txt"
        tail -n 40 "${run_log}" >> "${results_file}_test_meta.txt"
    fi
}

run_test_terabyte() {
    local model_name="$1"
    local embedding_type="$2"
    local local_batch_size="$3"
    local case_base="${model_name}_terabyte_local_bs${local_batch_size}"
    local case_name="${root_dir}/nsys_report/${case_base}"
    local temp_log="${root_dir}/slogs/test_terabyte.txt"
    local run_log="${root_dir}/slogs/${case_base}.log"

    echo "Dataset: Model-${model_name} Terabyte-26 Local Batch Size: ${local_batch_size}" >> "${results_file}_test_terabyte.txt"
    rm -f "${temp_log}" "${run_log}"

    set -o pipefail
    CUDA_VISIBLE_DEVICES=$cuda_visible_devices $profile "--output=${case_name}" torchrun --nnodes=${nnodes} --nproc-per-node=${nprocs} ${run_script} --feature-interaction-op='cat' \
    --epochs=1 --threshold=0.5 \
    --dataset-type terabyte --num-sparse-features=26 \
    --data-path="${terabyte_dir}" \
    --fea-count-file="train_fea_count.npz" \
    --save-path="/home/sjm/custom_dlrm/model_pt" \
    --num-dense-features=13 --bottom-mlp-sizes="256,512,256" --embedding-dim=32 --top-mlp-sizes="512,256,128,1" \
    --local-mini-batch-size=${local_batch_size} \
    --embedding-type="${embedding_type}" --pipeline-type='wo' --nvtx --tt-rank="32,32" \
    --log-file="${temp_log}" 2>&1 | tee "${run_log}"
    local status=${PIPESTATUS[0]}
    set +o pipefail

    if [ -f "${temp_log}" ]; then
        cat "${temp_log}" >> "${results_file}_test_terabyte.txt"
    else
        echo "log missing because run failed (exit_code=${status}); see ${run_log}" >> "${results_file}_test_terabyte.txt"
    fi

    if [ ${status} -ne 0 ]; then
        echo "exit code: ${status}" >> "${results_file}_test_terabyte.txt"
        tail -n 40 "${run_log}" >> "${results_file}_test_terabyte.txt"
    fi
}

run_test_avazu() {
    local model_name="$1"
    local embedding_type="$2"
    local local_batch_size="$3"
    local embedding_dim="$4"
    local tt_rank="$5"
    local case_base="${model_name}_avazu_local_bs${local_batch_size}_emb${embedding_dim}_tr${tt_rank}"
    local case_name="${root_dir}/nsys_report/${case_base}"
    local temp_log="${root_dir}/slogs/test_avazu.txt"
    local run_log="${root_dir}/slogs/${case_base}.log"

    echo "Dataset: Model-${model_name} Avazu-22 Local Batch Size: ${local_batch_size}" >> "${results_file}_test_avazu.txt"
    rm -f "${temp_log}" "${run_log}"

    set -o pipefail
    CUDA_VISIBLE_DEVICES=$cuda_visible_devices $profile "--output=${case_name}" torchrun --nnodes=${nnodes} --nproc-per-node=${nprocs} ${run_script} --feature-interaction-op='cat' \
    --epochs=1 --threshold=0.5 \
    --dataset-type avazu --data-path="/data/sjm" --processed-data-file="avazu_processed.npz" --num-sparse-features=22 \
    --save-path="/home/sjm/custom_dlrm/model_pt" \
    --num-dense-features=13 --bottom-mlp-sizes="256,512,256" --embedding-dim=${embedding_dim} --top-mlp-sizes="512,256,128,1" \
    --local-mini-batch-size=${local_batch_size} \
    --embedding-type="${embedding_type}" --pipeline-type='wo' --nvtx --tt-rank="${tt_rank}" \
    --log-file="${temp_log}" 2>&1 | tee "${run_log}"
    local status=${PIPESTATUS[0]}
    set +o pipefail

    if [ -f "${temp_log}" ]; then
        cat "${temp_log}" >> "${results_file}_test_avazu.txt"
    else
        echo "log missing because run failed (exit_code=${status}); see ${run_log}" >> "${results_file}_test_avazu.txt"
    fi

    if [ ${status} -ne 0 ]; then
        echo "exit code: ${status}" >> "${results_file}_test_avazu.txt"
        tail -n 40 "${run_log}" >> "${results_file}_test_avazu.txt"
    fi
}

run_test_aliccp() {
    local model_name="$1"
    local embedding_type="$2"
    local local_batch_size="$3"
    local embedding_dim="$4"
    local tt_rank="$5"
    local case_base="${model_name}_aliccp_local_bs${local_batch_size}_emb${embedding_dim}_tr${tt_rank}"
    local case_name="${root_dir}/nsys_report/${case_base}"
    local temp_log="${root_dir}/slogs/test_aliccp.txt"
    local run_log="${root_dir}/slogs/${case_base}.log"

    echo "Dataset: Model-${model_name} AliCCP-20 Local Batch Size: ${local_batch_size}" >> "${results_file}_test_aliccp.txt"
    rm -f "${temp_log}" "${run_log}"

    set -o pipefail
    CUDA_VISIBLE_DEVICES=$cuda_visible_devices $profile "--output=${case_name}" torchrun --nnodes=${nnodes} --nproc-per-node=${nprocs} ${run_script} --feature-interaction-op='cat' \
    --epochs=1 --threshold=0.5 \
    --dataset-type aliccp --data-path="/data/sjm" --processed-data-file="aliccp_processed.npz" --num-sparse-features=20 \
    --save-path="/home/sjm/custom_dlrm/model_pt" \
    --num-dense-features=13 --bottom-mlp-sizes="256,512,256" --embedding-dim=${embedding_dim} --top-mlp-sizes="512,256,128,1" \
    --local-mini-batch-size=${local_batch_size} \
    --embedding-type="${embedding_type}" --pipeline-type='wo' --nvtx --tt-rank="${tt_rank}" \
    --log-file="${temp_log}" 2>&1 | tee "${run_log}"
    local status=${PIPESTATUS[0]}
    set +o pipefail

    if [ -f "${temp_log}" ]; then
        cat "${temp_log}" >> "${results_file}_test_aliccp.txt"
    else
        echo "log missing because run failed (exit_code=${status}); see ${run_log}" >> "${results_file}_test_aliccp.txt"
    fi

    if [ ${status} -ne 0 ]; then
        echo "exit code: ${status}" >> "${results_file}_test_aliccp.txt"
        tail -n 40 "${run_log}" >> "${results_file}_test_aliccp.txt"
    fi
}

echo "=======================================================" > "${results_file}_test_meta.txt" 
for num_global_keys in 788 #480 240
do
    for local_batch_size in 8192 #4096 2048 1024
    do
        # # run_test_meta "FlowTT_NO_OPTIM" "flowtt_no_optim" "${num_global_keys}" "${local_batch_size}"
        # # run_test_meta "FlowTT_PT_WS" "flowtt_pt_ws" "${num_global_keys}" "${local_batch_size}"
        # run_test_meta "FlowTT" "flowtt" "${num_global_keys}" "${local_batch_size}" "32" "32,32"
        # run_test_meta "FlowTT" "flowtt" "${num_global_keys}" "${local_batch_size}" "64" "32,32"
        # run_test_meta "FlowTT" "flowtt" "${num_global_keys}" "${local_batch_size}" "16" "32,32"
        # run_test_meta "FlowTT" "flowtt" "${num_global_keys}" "${local_batch_size}" "32" "16,16"
        # run_test_meta "FlowTT" "flowtt" "${num_global_keys}" "${local_batch_size}" "32" "8,8"

        # run_test_meta "EcoRec" "ecorec" "${num_global_keys}" "${local_batch_size}" "32" "32,32"
        # run_test_meta "EcoRec" "ecorec" "${num_global_keys}" "${local_batch_size}" "64" "32,32"
        # run_test_meta "EcoRec" "ecorec" "${num_global_keys}" "${local_batch_size}" "16" "32,32"
        # run_test_meta "EcoRec" "ecorec" "${num_global_keys}" "${local_batch_size}" "32" "16,16"
        # run_test_meta "EcoRec" "ecorec" "${num_global_keys}" "${local_batch_size}" "32" "8,8"

        # run_test_meta "ELRec" "elrec" "${num_global_keys}" "${local_batch_size}" "32" "32,32"
        # run_test_meta "ELRec" "elrec" "${num_global_keys}" "${local_batch_size}" "64" "32,32"
        # run_test_meta "ELRec" "elrec" "${num_global_keys}" "${local_batch_size}" "16" "32,32"
        # run_test_meta "ELRec" "elrec" "${num_global_keys}" "${local_batch_size}" "32" "16,16"
        # run_test_meta "ELRec" "elrec" "${num_global_keys}" "${local_batch_size}" "32" "8,8"

        # export LD_LIBRARY_PATH="/home/sjm/anaconda3/envs/sjm/lib/python3.11/site-packages/torch/lib:${LD_LIBRARY_PATH}" 
        run_test_meta "FBTT" "fbttrec" "${num_global_keys}" "${local_batch_size}" "32" "32,32"
        run_test_meta "FBTT" "fbttrec" "${num_global_keys}" "${local_batch_size}" "64" "32,32"        
        run_test_meta "FBTT" "fbttrec" "${num_global_keys}" "${local_batch_size}" "16" "32,32"
        run_test_meta "FBTT" "fbttrec" "${num_global_keys}" "${local_batch_size}" "32" "16,16"
        run_test_meta "FBTT" "fbttrec" "${num_global_keys}" "${local_batch_size}" "32" "8,8"
        echo "=======================================================" >> "${results_file}_test_meta.txt"
    done
done

echo "=======================================================" > "${results_file}_test_avazu.txt" 
for local_batch_size in 8192 #4096 2048 1024
do
    # run_test_avazu "FlowTT" "flowtt" "${local_batch_size}" "32" "32,32"
    # run_test_avazu "FlowTT" "flowtt" "${local_batch_size}" "64" "32,32"
    # run_test_avazu "FlowTT" "flowtt" "${local_batch_size}" "16" "32,32"
    # run_test_avazu "FlowTT" "flowtt" "${local_batch_size}" "32" "16,16"
    # run_test_avazu "FlowTT" "flowtt" "${local_batch_size}" "32" "8,8"
    
    # run_test_avazu "EcoRec" "ecorec" "${local_batch_size}" "32" "32,32"
    # run_test_avazu "EcoRec" "ecorec" "${local_batch_size}" "64" "32,32"
    # run_test_avazu "EcoRec" "ecorec" "${local_batch_size}" "16" "32,32"
    # run_test_avazu "EcoRec" "ecorec" "${local_batch_size}" "32" "16,16"
    # run_test_avazu "EcoRec" "ecorec" "${local_batch_size}" "32" "8,8"

    # run_test_avazu "ELRec" "elrec" "${local_batch_size}" "32" "32,32"
    # run_test_avazu "ELRec" "elrec" "${local_batch_size}" "64" "32,32"
    # run_test_avazu "ELRec" "elrec" "${local_batch_size}" "16" "32,32"
    # run_test_avazu "ELRec" "elrec" "${local_batch_size}" "32" "16,16"
    # run_test_avazu "ELRec" "elrec" "${local_batch_size}" "32" "8,8"
    
    # export LD_LIBRARY_PATH="/home/sjm/anaconda3/envs/sjm/lib/python3.11/site-packages/torch/lib:${LD_LIBRARY_PATH}" 
    run_test_avazu "FBTT" "fbttrec" "${local_batch_size}" "32" "32,32"
    run_test_avazu "FBTT" "fbttrec" "${local_batch_size}" "64" "32,32"
    run_test_avazu "FBTT" "fbttrec" "${local_batch_size}" "16" "32,32"
    run_test_avazu "FBTT" "fbttrec" "${local_batch_size}" "32" "16,16"
    run_test_avazu "FBTT" "fbttrec" "${local_batch_size}" "32" "8,8"
    echo "=======================================================" >> "${results_file}_test_avazu.txt"
done

echo "=======================================================" > "${results_file}_test_aliccp.txt" 
for local_batch_size in 8192 #4096 2048 1024
do
    
    # run_test_aliccp "FlowTT" "flowtt" "${local_batch_size}" "32" "32,32"
    # run_test_aliccp "FlowTT" "flowtt" "${local_batch_size}" "64" "32,32"
    # run_test_aliccp "FlowTT" "flowtt" "${local_batch_size}" "16" "32,32"
    # run_test_aliccp "FlowTT" "flowtt" "${local_batch_size}" "32" "16,16"
    # run_test_aliccp "FlowTT" "flowtt" "${local_batch_size}" "32" "8,8"
    
    # run_test_aliccp "EcoRec" "ecorec" "${local_batch_size}" "32" "32,32"
    # run_test_aliccp "EcoRec" "ecorec" "${local_batch_size}" "64" "32,32"
    # run_test_aliccp "EcoRec" "ecorec" "${local_batch_size}" "16" "32,32"
    # run_test_aliccp "EcoRec" "ecorec" "${local_batch_size}" "32" "16,16"
    # run_test_aliccp "EcoRec" "ecorec" "${local_batch_size}" "32" "8,8"

    # run_test_aliccp "ELRec" "elrec" "${local_batch_size}" "32" "32,32"
    # run_test_aliccp "ELRec" "elrec" "${local_batch_size}" "64" "32,32"
    # run_test_aliccp "ELRec" "elrec" "${local_batch_size}" "16" "32,32"
    # run_test_aliccp "ELRec" "elrec" "${local_batch_size}" "32" "16,16"
    # run_test_aliccp "ELRec" "elrec" "${local_batch_size}" "32" "8,8"
    
    # export LD_LIBRARY_PATH="/home/sjm/anaconda3/envs/sjm/lib/python3.11/site-packages/torch/lib:${LD_LIBRARY_PATH}" 
    run_test_aliccp "FBTT" "fbttrec" "${local_batch_size}" "32" "32,32"
    run_test_aliccp "FBTT" "fbttrec" "${local_batch_size}" "64" "32,32"
    run_test_aliccp "FBTT" "fbttrec" "${local_batch_size}" "16" "32,32"
    run_test_aliccp "FBTT" "fbttrec" "${local_batch_size}" "32" "16,16"
    run_test_aliccp "FBTT" "fbttrec" "${local_batch_size}" "32" "8,8"
    echo "=======================================================" >> "${results_file}_test_aliccp.txt"
done

# echo "=======================================================" > "${results_file}_test_kaggle.txt"
# for local_batch_size in 8192 4096 2048 1024
# do
#     run_test_kaggle "FlowTT" "flowtt" "${local_batch_size}"
#     run_test_kaggle "EcoRec" "ecorec" "${local_batch_size}"
#     run_test_kaggle "ELRec" "elrec" "${local_batch_size}"
#     run_test_kaggle "FBTT" "fbttrec" "${local_batch_size}"
#     echo "=======================================================" >> "${results_file}_test_kaggle.txt"
# done

# echo "=======================================================" > "${results_file}_test_terabyte.txt"
# for local_batch_size in 8192 #4096 2048 1024
# do
#     run_test_terabyte "FlowTT" "flowtt" "${local_batch_size}"
#     run_test_terabyte "EcoRec" "ecorec" "${local_batch_size}"
#     run_test_terabyte "ELRec" "elrec" "${local_batch_size}"
#     run_test_terabyte "FBTT" "fbttrec" "${local_batch_size}"
#     echo "=======================================================" >> "${results_file}_test_terabyte.txt"
# done
