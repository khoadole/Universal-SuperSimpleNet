#!/bin/bash
# Final study: scripts/final.sh train <S|B> <seed>   |   scripts/final.sh score <S|B>
. "$(dirname "$0")/env.sh"
export USSN_PACKS=$USSN_PACKS:datasets/pack/realiad_rdev:datasets/pack/realiad_rtest
bb=dinov3_$(echo "$2" | tr SB sb)
if [ "$1" = train ]; then
  $PY -m ussn.train --run FINAL-$2-s$3 --backbone $bb --split splits/final_v2.json:source \
    --heads configs/ussn/final.yaml --seed $3 --workers 16 --max-hours 5
else
  R="FINAL-$2-s0 FINAL-$2-s1 FINAL-$2-s2"
  for m in src92 cal20 tvar tvar_shots rtest rtest_shots visa_test visa_train btad_test btad_train mvtec_test mvtec_train; do
    out=$USSN_RUNS/scores/FINAL-$2_$m.npz
    [ -f $out ] || $PY -m ussn.score --manifest $m --out $out --ckpt $R \
      $(case $m in tvar|*test) echo --pixel abs cal --pixel-mean U;; esac) || exit 1
  done
fi
