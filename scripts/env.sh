# shellcheck shell=bash
# Local environment for the experiment scripts; override USSN_RUNS / USSN_PACKS as needed.
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
export USSN_RUNS=${USSN_RUNS:-runs}
export USSN_PACKS=${USSN_PACKS:-}
PY=${PYTHON:-.venv/bin/python}
