#!/bin/bash
# Build the ICIP paper: docs/paper/build.sh   (TECTONIC=/path/to/tectonic)
cd "$(dirname "$0")/icip2027" && "${TECTONIC:-tectonic}" -X compile main.tex
