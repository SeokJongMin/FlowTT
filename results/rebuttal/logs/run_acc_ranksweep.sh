#!/bin/bash
source /home/sjm/anaconda3/etc/profile.d/conda.sh && conda activate ttrec
cd /home/sjm/ttrec/custom_dlrm
export PYTHONPATH="/home/sjm/ttrec/custom_dlrm:${PYTHONPATH:-}"
K=/data/sjm/criteo_kaggle/kaggleAdDisplayChallenge_processed.npz
RES=rebuttal_results/acc_ranksweep.txt; : > "$RES"
run() { # gpu etype rank lr tag
  CUDA_VISIBLE_DEVICES=$1 python rebuttal_accuracy.py --npz $K --max-rows 0 \
    --embedding-type $2 --tt-rank "$3" --epochs 10 --lr $4 --batch-size 8192 --patience 3 \
    --log-file "$RES" > slogs/rebuttal/acc_rs_$5.run 2>&1
  echo "$5 exit=$?"
}
# wave 1: dense + flowtt r8,r16,r32 (4 GPUs)
run 0 pytorch "32,32" 0.05 dense & run 1 flowtt "8,8" 0.01 ft_r8 & run 2 flowtt "16,16" 0.01 ft_r16 & run 3 flowtt "32,32" 0.01 ft_r32 &
wait
# wave 2: flowtt r64
run 0 flowtt "64,64" 0.01 ft_r64 &
wait
echo "ACC RANKSWEEP COMPLETE"
