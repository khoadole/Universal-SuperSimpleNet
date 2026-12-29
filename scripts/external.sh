#!/bin/bash
# Released zero-shot detectors on the final lists: scripts/external.sh <anomalyvfm|anomalyclip>
# Needs EXT (folder with the official clones) and VARIETY_RAW (original Real-IAD Variety images).
. "$(dirname "$0")/env.sh"
case $1 in anomalyvfm) repo=$EXT/AnomalyVFM; tag=VFM;; anomalyclip) repo=$EXT/AnomalyCLIP; tag=CLIP;; esac
export HF_HOME=${HF_HOME_EXT:-$HF_HOME}
for m in src92_normal60 cal20_normal60 tvar tvar_shots rtest rtest_shots visa_test visa_train btad_test btad_train mvtec_test mvtec_train; do
  out=$USSN_RUNS/scores/${tag}_$m.npz
  [ -f $out ] || $PY tools/score_external.py --model $1 --manifest $m --raw $VARIETY_RAW --repo $repo --out $out || exit 1
done
if [ "$1" = anomalyclip ]; then   # MVTec AD uses other weights, so its thresholds need source scores of those weights
  for m in src92_normal60 cal20_normal60; do
    out=$USSN_RUNS/scores/CLIPM_$m.npz
    [ -f $out ] || $PY tools/score_external.py --model $1 --manifest $m --target mvtec --raw $VARIETY_RAW --repo $repo --out $out || exit 1
  done
fi
