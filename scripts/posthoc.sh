#!/bin/bash
# Analyses added after the final scores were seen (tag final-scores-v1); protocol V2, "Post-hoc".
#   H: ViT-B heads trained without 20 % of the normal specimens, to set the seen-product threshold on
#      images that were not used for training.
#   C: control with the same K = 4 heads and losses, but folds of specimens instead of products.
#   M: our heads and AnomalyCLIP trained on the same 16,000 source images.
#   W: SuperSimpleNet's own WideResNet-50 backbone.
. "$(dirname "$0")/env.sh"
run() { # <run> <backbone> <seed> <extra args>
  [ -f $USSN_RUNS/$1/heads.pt ] || $PY -m ussn.train --run $1 --backbone $2 --seed $3 --split splits/final_v2.json:source \
    --heads configs/ussn/final.yaml --workers 16 --max-hours 4 "${@:4}"
}
score() { # <prefix> <manifest> <extra args>
  [ -f $USSN_RUNS/scores/$1_$2.npz ] || $PY -m ussn.score --manifest $2 --out $USSN_RUNS/scores/$1_$2.npz --ckpt $1-s0 $1-s1 $1-s2 "${@:3}"
}
export USSN_PACKS=$USSN_PACKS:datasets/pack/realiad_rtest
case $1 in
H) for s in 0 1 2; do run FINAL-BH-s$s dinov3_b $s --hold-out --only abs U0 U1 U2 U3 || exit 1; done
   for m in src92_held src92 cal20 tvar; do score FINAL-BH $m || exit 1; done ;;
C) for s in 0 1 2; do run FINAL-BC-s$s dinov3_b $s --fold-by specimen --only U0 U1 U2 U3 || exit 1; done
   for m in src92 cal20 tvar tvar_shots; do score FINAL-BC $m || exit 1; done ;;
M) L=$USSN_RUNS/lists/source92_16k.txt
   [ -f $L ] || $PY -m ussn.manifests $L || exit 1
   for s in 0 1 2; do
     [ -f $USSN_RUNS/MATCH-B-s$s/heads.pt ] || $PY -m ussn.train --run MATCH-B-s$s --backbone dinov3_b --seed $s --subset $L \
       --heads configs/ussn/final.yaml --only abs U0 U1 U2 U3 --workers 16 --max-hours 1 || exit 1
   done
   for m in src92 cal20; do score MATCH-B $m || exit 1; done
   score MATCH-B tvar --pixel abs --pixel-mean U || exit 1
   [ -f $USSN_RUNS/CLIPJ-s2/epoch_5.pth ] || $PY tools/train_anomalyclip.py --repo $EXT/AnomalyCLIP --raw $VARIETY_RAW \
     --cache $USSN_RUNS/cache_clip16k --list $L --epochs 5 --seeds 0 1 2 --max-hours 4.5 --prefix CLIPJ || exit 1
   for m in cal20_normal60 tvar src92_normal60; do
     need=$(case $m in tvar) echo 2.0;; src*) echo 0.8;; *) echo 0.3;; esac)
     $PY -c "from ussn.gpu import check_budget; check_budget($need)" || exit 1      # hard cap of 72 h
     [ -f $USSN_RUNS/scores/CLIPT_$m.npz ] || $PY tools/score_external.py --model anomalyclip --manifest $m --raw $VARIETY_RAW \
       --repo $EXT/AnomalyCLIP --out $USSN_RUNS/scores/CLIPT_$m.npz --weights $USSN_RUNS/CLIPJ-s{0,1,2}/epoch_5.pth $([ $m = tvar ] && echo --per-category 150) || exit 1
   done ;;
W) for s in 0 1 2; do run FINAL-W-s$s wrn50 $s --only abs || exit 1; done
   for m in src92 cal20; do score FINAL-W $m || exit 1; done
   for m in tvar rtest visa_test btad_test mvtec_test; do score FINAL-W $m --pixel abs || exit 1; done ;;
esac
