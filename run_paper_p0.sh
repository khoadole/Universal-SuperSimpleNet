#!/bin/bash
# Paper pilot P-0 (protocol docs/research/SSN_DINOv3_PROTOCOL_REVIEW_2026-11-13.md, section 6).
# Re-scores existing clean checkpoints on the official test list of the 40 Variety
# categories never trained by those models (old val-20 + TEST-20). No training.
# Never score T-var or R-test categories here.
cd "$(dirname "$0")"
PY=${PYTHON:-python}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
OUT=results/paper_pilot/p0
CATS=$($PY -c "import json;s=json.load(open('splits/split_120_20_20.json'));print(' '.join(s['val']+s['test']))")
VAR="--set realiad_root=realiad_variety --set realiad_resolution=realiad_variety_512 --set realiad_json_dir=realiad_variety_jsons"
run() {  # name checkpoint config [extra]
  echo "########## [P0 $1] start $(date '+%F %T') ##########"
  $PY -u tools/eval_fewshot.py --checkpoint "$2" --config "$3" $4 \
     --categories $CATS --k 0 --official-test --metric-res 256 --fp16 --workers 12 \
     --dump-csv $OUT/scores_$1.csv > logs/paper_p0_$1.log 2>&1 \
     && echo "########## [P0 $1] done $(date '+%F %T') ##########" \
     || echo "!!!!!!!!!! [P0 $1] FAILED $(date '+%F %T')"
}
R=checkpoints/realiad_residual/1
run variety_e7       results/variety_e7_val/$R/epoch4/weights.pt        configs/variety_e7_val.yaml
run variety_cal2_s42 results/variety_e7_cal2_val/$R/epoch4/weights.pt   configs/variety_e7_cal2_val.yaml
run riad25_e7        results/ssn_e7_vits_l610/$R/weights.pt             configs/realiad_e7_vits_l610.yaml "$VAR"
run variety_cal2_s7  results/variety_e7_cal2_seed7/$R/epoch4/weights.pt configs/variety_e7_cal2_seed7.yaml
echo "########## P0 ALL DONE $(date '+%F %T') ##########"
