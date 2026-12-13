#!/usr/bin/env bash
# Creates allen_port/: Roger Allen's CUDA port of Ray Tracing in One Weekend at the commit used in
# this project, plus our changes for the comparison (third_party/allen_port.patch: our timer,
# command-line arguments, event counters and operation model, marked [comparison]).
# His repository has no license file, so his code is fetched from GitHub, not shipped here.
# usage (from the repository root): bash scripts/fetch_allen_port.sh
set -euo pipefail
cd "$(dirname "$0")/.."
if [ -d allen_port ]; then echo "allen_port/ already exists; remove it to fetch again"; exit 0; fi
git clone --quiet --branch ch12_where_next_cuda \
    https://github.com/rogerallen/raytracinginoneweekendincuda.git allen_port
git -C allen_port checkout --quiet ab140b12d4923b75270831baabab5e4d4209f305
(cd allen_port && patch --quiet -p1 < ../third_party/allen_port.patch)
echo "allen_port/ ready; build with: make allen CUDA_ARCH=<sm_xx>"
