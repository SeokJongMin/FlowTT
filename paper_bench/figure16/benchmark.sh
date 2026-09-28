# !/bin/bash

root_dir=$(dirname $(realpath $0))
cuda_visible_devices=${1:-"0,1,2,3"}
local_batch_size=${2:-"8192"}
nnodes=${3:-1}
nprocs=${4:-4}
run_script_dir=${5:-"${root_dir}/e2e.py"}
results_file=${6:-"${root_dir}/slogs/test_results.txt"}

run_script="${run_script_dir}"
profile="nsys profile --trace=cuda,nvtx "
#profile=""
sp_dir="/data/sjm/ecorec/datasets/dlrm_pt/2022/splits"
nprocs=$(echo $(echo $cuda_visible_devices | tr ',' ' ') | wc -w)

if [ ! -d "${root_dir}/slogs" ]; then
    mkdir -p "${root_dir}/slogs"
fi

# Batch-wise pipeline
echo "==================================" > ${results_file}
echo "P2P Batch-wise Pipeline benchmark" >> ${results_file}
for num_global_keys in $num_global_keyss
do
    echo "Dataset: Meta-${num_global_keys}: " >> ${results_file}

    CUDA_VISIBLE_DEVICES=$cuda_visible_devices ${profile}torchrun --nnodes=${nnodes} --nproc-per-node=${nprocs} ${run_script} --launch=torch \
        --local_batch_size=${local_batch_size} --skew_degree=1 \
        --parallel=pbwp --model=EcoRec --num_micro_uidx=4 --reordering \
        --sp_dir=${sp_dir} --num_micro_batches=4 --sharding_method=greed \
        --num_global_keys=${num_global_keys} --log_file="temp.txt"
    cat temp.txt >> ${results_file}
done

# Merged P2P Batch-wise Pipeline benchmark
echo "==================================" >> ${results_file}
echo "Merged P2P Batch-wise Pipeline benchmark" >> ${results_file}
for num_global_keys in $num_global_keyss
do
    echo "Dataset: Meta-${num_global_keys}: " >> ${results_file}
    CUDA_VISIBLE_DEVICES=$cuda_visible_devices ${profile}torchrun --nnodes=${nnodes} --nproc-per-node=${nprocs} ${run_script} --launch=torch \
        --local_batch_size=${local_batch_size} --skew_degree=1 \
        --parallel=mpbwp --model=EcoRec --num_micro_uidx=4 --reordering \
        --sp_dir=${sp_dir} --num_micro_batches=4 --sharding_method=greed \
        --num_global_keys=${num_global_keys} --log_file="temp.txt"
    cat temp.txt >> ${results_file}
done

# Batch-wise pipeline + Reordering
echo "==================================" >> ${results_file}
echo "Batch-wise Pipeline benchmark" >> ${results_file}
for num_global_keys in $num_global_keyss
do
    echo "Dataset: Meta-${num_global_keys}: " >> ${results_file}
    CUDA_VISIBLE_DEVICES=$cuda_visible_devices ${profile}torchrun --nnodes=${nnodes} --nproc-per-node=${nprocs} ${run_script} --launch=torch \
        --local_batch_size=${local_batch_size} --skew_degree=1 \
        --parallel=bwp --model=EcoRec --num_micro_uidx=4 --reordering \
        --sp_dir=${sp_dir} --num_micro_batches=4 --sharding_method=greed \
        --num_global_keys=${num_global_keys} --log_file="temp.txt"
    cat temp.txt >> ${results_file}
done
# Table-wise pipeline
echo "==================================" >> ${results_file}
echo "Table-wise pipeline benchmark" >> ${results_file}
for num_global_keys in $num_global_keyss
do
    echo "Dataset: Meta-${num_global_keys}: " >> ${results_file}
    CUDA_VISIBLE_DEVICES=$cuda_visible_devices ${profile}torchrun --nnodes=${nnodes} --nproc-per-node=${nprocs} ${run_script} --launch=torch \
        --local_batch_size=${local_batch_size} \
        --parallel=twp --model=EcoRec --num_micro_uidx=4 \
        --sp_dir=${sp_dir} --num_micro_batches=4 --sharding_method=greed \
        --num_global_keys=${num_global_keys} --log_file="temp.txt"
    cat temp.txt >> ${results_file}
done

# Table-wise pipeline + Reordering
echo "==================================" >> ${results_file}
echo "Table-wise pipeline + Reordering benchmark" >> ${results_file}
for num_global_keys in $num_global_keyss
do
    echo "Dataset: Meta-${num_global_keys}: " >> ${results_file}
    CUDA_VISIBLE_DEVICES=$cuda_visible_devices ${profile}torchrun --nnodes=${nnodes} --nproc-per-node=${nprocs} ${run_script} --launch=torch \
        --local_batch_size=${local_batch_size} \
        --parallel=twp --model=EcoRec --num_micro_uidx=4 --reordering \
        --sp_dir=${sp_dir} --num_micro_batches=4 --sharding_method=greed \
        --num_global_keys=${num_global_keys} --log_file="temp.txt"
    cat temp.txt >> ${results_file}
done


# Table-wise pipeline + Reordering + Slope features
echo "==================================" >> ${results_file}
echo "Table-wise pipeline + Reordering + Slope features benchmark" >> ${results_file}
for num_global_keys in $num_global_keyss
do
    echo "Dataset: Meta-${num_global_keys}: " >> ${results_file}
    CUDA_VISIBLE_DEVICES=$cuda_visible_devices ${profile}torchrun --nnodes=${nnodes} --nproc-per-node=${nprocs} ${run_script} --launch=torch \
        --local_batch_size=${local_batch_size} --skew_degree=1 \
        --parallel=twp --model=EcoRec --num_micro_uidx=4 --reordering \
        --sp_dir=${sp_dir} --num_micro_batches=4 --sharding_method=greed \
        --num_global_keys=${num_global_keys} --log_file="temp.txt"
    cat temp.txt >> ${results_file}
done
