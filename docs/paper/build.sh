#!/bin/bash
# Build the paper: docs/paper/build.sh [unified|icip2027]   (TECTONIC=/path/to/tectonic)
cd "$(dirname "$0")/${1:-unified}" && "${TECTONIC:-tectonic}" -X compile main.tex
