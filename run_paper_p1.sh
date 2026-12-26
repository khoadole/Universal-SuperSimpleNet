#!/bin/bash
# Paper pilots P-1 (category ladder, fixed 16k-image budget) and P-2 (readout),
# on this machine's GPU. Protocol: docs/research/SSN_DINOv3_PROTOCOL_REVIEW_2026-11-13.md,
# section 6; subsets from tools/make_p1_subsets.py. Trains 12 runs, then scores each on
# the official test list of the 40 Variety categories none of them trained on
# (old val-20 + TEST-20). Never scores T-var or R-test categories.
cd "$(dirname "$0")"
PY=${PYTHON:-python}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
S=results/paper_pilot/p1/subsets; OUT=results/paper_pilot/p1
COMMON="--set augment=true --set augment_color=true --set mask_downsample=any --set num_workers=8"
CATS=$($PY -c "import json;s=json.load(open('splits/split_120_20_20.json'));print(' '.join(s['val']+s['test']))")
[ -f $S/rep0_n15.txt ] || tar -xzf $OUT/subsets.tar.gz -C $OUT
RUNS=()
for r in 0 1 2; do
  RUNS+=("p1_r${r}_n15 configs/variety_e7_val.yaml $r rep${r}_n15.txt")
  RUNS+=("p1_r${r}_n60 configs/variety_e7_val.yaml $r rep${r}_n60.txt")
  RUNS+=("p1_r${r}_n120 configs/variety_e7_val.yaml $r rep${r}_n120.txt")
  RUNS+=("p2_r${r}_cal2 configs/variety_e7_cal2_val.yaml $r rep${r}_n120.txt")
done
for spec in "${RUNS[@]}"; do
  set -- $spec; name=$1 cfg=$2 seed=$3 sub=$4
  w=results/$name/checkpoints/realiad_residual/1/weights.pt
  [ -f $w ] && { echo "[P1] skip train $name (exists)"; continue; }
  echo "########## [P1 train $name] start $(date '+%F %T') ##########"
  $PY -u train.py realiad_residual --config $cfg --set setup_name=$name \
     --set seed=$seed --set train_subset_file=$S/$sub $COMMON > logs/paper_$name.log 2>&1 \
     && echo "########## [P1 train $name] done $(date '+%F %T') ##########" \
     || echo "!!!!!!!!!! [P1 train $name] FAILED $(date '+%F %T')"
done
for spec in "${RUNS[@]}"; do
  set -- $spec; name=$1 cfg=$2
  w=results/$name/checkpoints/realiad_residual/1/weights.pt
  [ -f $w ] || { echo "!!!!!!!!!! [P1 eval $name] no weights"; continue; }
  [ -f $OUT/scores_$name.csv ] && { echo "[P1] skip eval $name (exists)"; continue; }
  echo "########## [P1 eval $name] start $(date '+%F %T') ##########"
  $PY -u tools/eval_fewshot.py --checkpoint $w --config $cfg $COMMON \
     --categories $CATS --k 0 --official-test --metric-res 256 --fp16 --workers 12 \
     --dump-csv $OUT/scores_$name.csv > logs/paper_eval_$name.log 2>&1 \
     && echo "########## [P1 eval $name] done $(date '+%F %T') ##########" \
     || echo "!!!!!!!!!! [P1 eval $name] FAILED $(date '+%F %T')"
done
echo "########## P1 ALL DONE $(date '+%F %T') ##########"
