#!/usr/bin/env bash
# Fetches the OptiX 9.0 headers (github.com/NVIDIA/optix-dev, tag v9.0.0) into
# optix/third_party/optix_9_0_0/, where the Makefile expects them (OPTIX_INC).
# They are not shipped here because NVIDIA's license limits redistribution of the headers.
# The OptiX runtime itself comes with the NVIDIA Linux driver; nothing else is needed.
# usage (from the repository root): bash scripts/fetch_optix_headers.sh
set -euo pipefail
cd "$(dirname "$0")/.."
D=optix/third_party/optix_9_0_0
if [ -f "$D/include/optix.h" ]; then echo "$D already present"; exit 0; fi
mkdir -p optix/third_party
git clone --quiet --depth 1 --branch v9.0.0 https://github.com/NVIDIA/optix-dev.git "$D"
echo "OptiX headers in $D/include; build with: make optix CUDA_ARCH=<sm_xx>"
