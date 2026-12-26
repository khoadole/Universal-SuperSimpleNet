#!/bin/bash
# EXP-B: readout x calibration-loss ablation and category folds, 3 replicates, 16k images.
. "$(dirname "$0")/env.sh"
for s in 0 1 2; do
  [ -f $USSN_RUNS/EXP-B-s$s/heads.pt ] || $PY -m ussn.train --run EXP-B-s$s --subset $SUB/rep${s}_n120.txt \
    --heads configs/ussn/ablation.yaml --seed $s --max-hours 1 || exit 1
done
$PY -m ussn.score --manifest dev40 --out $USSN_RUNS/scores/EXP-B_dev40.npz --ckpt EXP-B-s0 EXP-B-s1 EXP-B-s2 \
  --pixel B0_abs B1_con_cal B2_con B3_abs_cal B4_hyb B0g_abs B1g_con_cal
$PY -m ussn.score --manifest src120 --out $USSN_RUNS/scores/EXP-B_src120.npz --ckpt EXP-B-s0 EXP-B-s1 EXP-B-s2 \
  --names B0_abs B0g_abs B1g_con_cal B2g_con B3g_abs_cal F0 F1 F2 F3
