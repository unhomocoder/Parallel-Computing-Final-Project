#!/usr/bin/env bash
# Compares Roger Allen's CUDA port (allen_port/, float) with our three best float cases, rendered
# through the same camera (RT_CAMERA=allen: 1200 x 800, vfov 30, lens radius 0.05), 10 samples,
# max depth 50 (Allen's values). The scenes still differ (Allen: 488 spheres placed with curand on
# the GPU; ours: the 487 spheres of the serial code), so besides time the table gives work-normalised
# rates: sphere tests per second, ray segments per second, and modelled GFLOP/s (each program's own
# operation model: cuda/rt_host.h and allen_port/allen_count.h).
#
#   Allen:  blocks 8x8 (his default), 16x16, 32x16  -> 64, 256, 512 threads per block
#   ours:   float, scene in shared memory at 512 and 256, in global memory at 64
#
# usage (from the repository root):
#   bash scripts/run_allen_compare.sh            # 3 repeats
#   bash scripts/run_allen_compare.sh 5          # 5 repeats
#   WIDTH=400 bash scripts/run_allen_compare.sh 1   # quick smoke test
#   CUDA_ARCH=sm_75 bash scripts/run_allen_compare.sh   # class server (run inside srun)
# Results: results/allen_compare_<date>_<time>/ (runs.csv, operation_counts.txt, summary.txt, images).
set -uo pipefail
cd "$(dirname "$0")/.."

REPEATS=${1:-3}
WIDTH=${WIDTH:-1200}
HEIGHT=$(( WIDTH * 2 / 3 ))
SPP=${SPP:-10}
DEPTH=${DEPTH:-50}
ALLEN_BLOCKS=${ALLEN_BLOCKS:-"8x8 16x16 32x16"}
OUR_CASES=${OUR_CASES:-"shared:512 shared:256 global:64"}

OUT="results/allen_compare_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$OUT"
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

echo "building"
if [ -n "${CUDA_ARCH:-}" ]; then make -s cuda allen CUDA_ARCH="$CUDA_ARCH"; else make -s cuda allen; fi \
    || { echo "build failed"; exit 1; }

{
    echo "date: $(date -Iseconds)"
    echo "cpu: $(lscpu | sed -n 's/^Model name:[[:space:]]*//p')"
    echo "gpu: $(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader 2>/dev/null || echo unknown)"
    echo "nvcc: $("${NVCC:-$(command -v nvcc || echo /usr/local/cuda/bin/nvcc)}" --version 2>/dev/null | tail -1)"
    echo "image: ${WIDTH}x${HEIGHT}, ${SPP} samples per pixel, max depth ${DEPTH}; camera: Allen's; repeats: ${REPEATS}"
} > "$OUT/environment.txt"
cat "$OUT/environment.txt"

field() { sed -n "s/.* $1=\([^ ]*\).*/\1/p"; }
CSV="$OUT/runs.csv"
echo "program,case,threads_per_block,repeat,kernel_seconds,render_init_seconds,world_seconds" > "$CSV"

# ---- Allen's port --------------------------------------------------------------------------------
for b in $ALLEN_BLOCKS; do
    tx=${b%x*}; ty=${b#*x}
    for r in $(seq 1 "$REPEATS"); do
        if ./bin/allen_port "$WIDTH" "$HEIGHT" "$SPP" "$DEPTH" "$tx" "$ty" > "$TMP/allen_$b.ppm" 2> "$TMP/err"; then
            line=" $(grep 'kernel_seconds=' "$TMP/err" | tail -1)"
            echo "allen,block $b,$((tx * ty)),$r,$(echo "$line" | field kernel_seconds),$(echo "$line" | field render_init_seconds),$(echo "$line" | field world_seconds)" >> "$CSV"
            printf '  allen  block %-6s repeat %s  kernel %ss  (render_init %ss)\n' "$b" "$r" \
                "$(echo "$line" | field kernel_seconds)" "$(echo "$line" | field render_init_seconds)"
        else
            echo "  allen block $b: not run: $(tail -1 "$TMP/err")"; break
        fi
    done
done

# ---- ours, through Allen's camera ----------------------------------------------------------------
for c in $OUR_CASES; do
    scene=${c%%:*}; block=${c#*:}
    for r in $(seq 1 "$REPEATS"); do
        if RT_CAMERA=allen "./bin/rt_cuda_${scene}_f32" "$WIDTH" "$SPP" "$DEPTH" 0 "$block" > "$TMP/ours_${scene}_${block}.ppm" 2> "$TMP/err"; then
            line=" $(grep 'kernel_seconds=' "$TMP/err" | tail -1)"
            echo "ours,float $scene,$block,$r,$(echo "$line" | field kernel_seconds),," >> "$CSV"
            printf '  ours   %-6s block %-4s repeat %s  kernel %ss\n' "$scene" "$block" "$r" "$(echo "$line" | field kernel_seconds)"
        else
            echo "  ours $scene block $block: not run: $(tail -1 "$TMP/err")"; break
        fi
    done
done

# ---- operation counts (separate counting builds; their times are not used) -----------------------
{
    echo "[allen]"
    ./bin/allen_port_count "$WIDTH" "$HEIGHT" "$SPP" "$DEPTH" 8 8 > /dev/null 2> "$TMP/count_allen" \
        && grep -E '^(counts|flops_model)' "$TMP/count_allen" || echo "count run failed: $(tail -1 "$TMP/count_allen")"
    echo "[ours]"
    RT_CAMERA=allen ./bin/rt_cuda_global_f32 "$WIDTH" "$SPP" "$DEPTH" 0 256 count > /dev/null 2> "$TMP/count_ours" \
        && grep -E '^(counts|flops_model)' "$TMP/count_ours" || echo "count run failed: $(tail -1 "$TMP/count_ours")"
} > "$OUT/operation_counts.txt"

# ---- images (to look at: same view, different scenes) --------------------------------------------
first_allen=${ALLEN_BLOCKS%% *}; first_ours=${OUR_CASES%% *}
[ -s "$TMP/allen_${first_allen}.ppm" ] && cp "$TMP/allen_${first_allen}.ppm" "$OUT/allen.ppm"
[ -s "$TMP/ours_${first_ours%%:*}_${first_ours#*:}.ppm" ] && cp "$TMP/ours_${first_ours%%:*}_${first_ours#*:}.ppm" "$OUT/ours_allen_camera.ppm"

# ---- table ---------------------------------------------------------------------------------------
python3 -I - "$CSV" "$OUT/operation_counts.txt" "$WIDTH" "$HEIGHT" "$SPP" "$DEPTH" <<'PY' | tee "$OUT/summary.txt"
import csv, statistics, sys
rows = list(csv.DictReader(open(sys.argv[1])))
w, h, spp, depth = (int(x) for x in sys.argv[3:7])
counts, flops, section = {}, {}, None
for line in open(sys.argv[2]):
    line = line.strip()
    if line.startswith("["): section = line.strip("[]"); continue
    kv = dict(t.split("=", 1) for t in line.split() if "=" in t)
    if line.startswith("counts"): counts[section] = {k: int(v) for k, v in kv.items()}
    if line.startswith("flops_model"): flops[section] = float(kv["flops_model"])
def work(prog):
    c = counts.get(prog)
    if not c: return None, None, None
    return c["sphere_tests"], c["hits"] + c["sky"], c["samples"]
groups = {}
for r in rows:
    groups.setdefault((r["program"], r["case"], r["threads_per_block"]), []).append(r)
print(f"Kernel time = median over repeats of the render kernel alone (our timer, launch + synchronize).")
print(f"Image {w}x{h}, {spp} samples per pixel, max depth {depth}, Allen's camera for both programs.")
print("Scenes differ (Allen 488 spheres, ours 487), so compare the per-second rates, not the times alone.\n")
hdr = f"{'program':6} {'case':16} {'thr/blk':>7} {'kernel s':>9} {'GFLOP/s':>9} {'Gtests/s':>9} {'Mseg/s':>8} {'init s':>8}"
print(hdr); print("-" * len(hdr))
for (prog, case, tpb), rs in groups.items():
    k = statistics.median(float(r["kernel_seconds"]) for r in rs)
    tests, segs, samples = work(prog)
    gf = flops[prog] / k / 1e9 if prog in flops else float("nan")
    gt = tests / k / 1e9 if tests else float("nan")
    ms = segs / k / 1e6 if segs else float("nan")
    ri = [float(r["render_init_seconds"]) for r in rs if r["render_init_seconds"]]
    init = f"{statistics.median(ri):8.4f}" if ri else f"{'-':>8}"
    print(f"{prog:6} {case:16} {tpb:>7} {k:9.4f} {gf:9.1f} {gt:9.2f} {ms:8.1f} {init}")
print()
for prog in ("allen", "ours"):
    tests, segs, samples = work(prog)
    if tests:
        print(f"{prog}: modelled FLOP {flops.get(prog, float('nan')):.4e}; sphere tests {tests:,}; ray segments {segs:,}; "
              f"segments per sample {segs / samples:.4f}; tests per segment {tests / segs:.1f}")
print("\n'init s' (Allen only): render_init, the curand_init kernel, timed separately and not in 'kernel s'.")
PY
echo "saved in $OUT"
