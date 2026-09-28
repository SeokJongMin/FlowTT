#!/bin/bash
# Rebuttal experiment orchestrator: embedding-only latency micro-benchmark (tt_emb_perf.py)
# Runs a job matrix across 4 GPUs with a simple slot queue.
# Each job line: method|dataset|datafile|nfeat|dim|rank|mode|tag   (mode = inf|train)
#   meta: datafile ignored. real: datafile = npz name under /data/sjm
set -u
root_dir=$(dirname $(realpath $0))
cd "$root_dir"
source /home/sjm/anaconda3/etc/profile.d/conda.sh && conda activate ttrec
export PYTHONPATH="/home/sjm/ttrec/custom_dlrm:${PYTHONPATH:-}"
META="/data/sjm/ecorec/dlrm_pt/2022/splits"
REAL="/data/sjm"
OUTDIR="${root_dir}/rebuttal_results"
mkdir -p "$OUTDIR"

JOBFILE="$1"            # file with job lines
WARMUP="${2:-20}"

run_one() { # gpu jobline
  local gpu="$1"; local line="$2"
  IFS='|' read -r method dataset datafile nfeat dim rank mode tag <<< "$line"
  local inf=""; [ "$mode" = "inf" ] && inf="--inference-only"
  local base="${tag}_${method}_${dataset}${nfeat}_d${dim}_r${rank//,/_}_${mode}"
  local logf="${OUTDIR}/${base}.txt"
  local runlog="${OUTDIR}/${base}.run"
  rm -f "$logf"
  local ds_args
  if [ "$dataset" = "meta" ]; then
    ds_args="--dataset-type meta --data-path ${META} --num-sparse-features=${nfeat}"
  else
    ds_args="--dataset-type ${dataset} --data-path ${REAL} --processed-data-file ${datafile} --num-sparse-features=${nfeat}"
  fi
  CUDA_VISIBLE_DEVICES="$gpu" torchrun --nnodes=1 --nproc-per-node=1 --master-port=$((29510+gpu)) \
    tt_emb_perf.py $ds_args --num-workers=16 --local-mini-batch-size=32768 \
    --embedding-dim=${dim} --tt-rank="${rank}" --embedding-type="${method}" ${inf} \
    --warmup-iter=${WARMUP} --log-file="${logf}" > "${runlog}" 2>&1
  local st=$?
  echo "[gpu${gpu}] ${base} exit=${st} :: $(cat ${logf} 2>/dev/null | tr -d '\n')"
}

# slot-based scheduler: 4 GPUs
declare -A SLOT_PID
free_gpu() {
  while true; do
    for g in 0 1 2 3; do
      local p="${SLOT_PID[$g]:-}"
      if [ -z "$p" ] || ! kill -0 "$p" 2>/dev/null; then echo "$g"; return; fi
    done
    sleep 3
  done
}

mapfile -t JOBS < <(grep -vE '^\s*#|^\s*$' "$JOBFILE")
echo "Total jobs: ${#JOBS[@]}  warmup=${WARMUP}"
for line in "${JOBS[@]}"; do
  g=$(free_gpu)
  run_one "$g" "$line" &
  SLOT_PID[$g]=$!
done
wait
echo "ALL DONE"
