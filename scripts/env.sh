# shellcheck shell=bash
# Shared settings of the experiment scripts. Override through the environment or scripts/env.local.sh
# (git-ignored), e.g. to put runs and packed images on another disk.
cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1
[ -f scripts/env.local.sh ] && . scripts/env.local.sh
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
export USSN_RUNS=${USSN_RUNS:-runs} USSN_PACKS=${USSN_PACKS:-}
PY=${PYTHON:-.venv/bin/python}
SUB=results/paper_pilot/p1/subsets
[ -f $SUB/rep0_n120.txt ] || tar -xzf results/paper_pilot/p1/subsets.tar.gz -C results/paper_pilot/p1
