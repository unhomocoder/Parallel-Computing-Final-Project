#!/usr/bin/env bash
# RT core experiment: the OptiX version (bin/rt_optix) against the best CUDA case (float, scene in
# shared memory, block 512) on the same GPU, over many random worlds (RT_WORLD = 1 .. WORLDS;
# world 1 is the original 487-sphere scene). For every world: REPEATS timed runs of each program,
# one counting run of each, and an image check (OptiX against CUDA, same world, same seed).
# The table gives, across worlds, min / max / mean / median of kernel time, ray segments per
# second, sphere tests per segment, and the OptiX speed-up over CUDA.
#
# usage, on a GPU node (class server: inside srun; see the instructions), from the repository root:
#   CUDA_ARCH=sm_75 bash scripts/run_optix.sh                    # 50 worlds, 3 repeats
#   WORLDS=1 WIDTH=400 CUDA_ARCH=sm_75 bash scripts/run_optix.sh 1   # smoke test
#   CUDA_CASE=global:64 ... bash scripts/run_optix.sh            # another CUDA case to compare with
# Results: results/optix_<date>_<time>/ (runs.csv, counts.csv, image_checks.csv, summary.txt).
set -uo pipefail
cd "$(dirname "$0")/.."

REPEATS=${1:-3}
WORLDS=${WORLDS:-50}
WIDTH=${WIDTH:-1200}
SPP=${SPP:-10}
DEPTH=${DEPTH:-20}
CUDA_CASE=${CUDA_CASE:-shared:512}
cscene=${CUDA_CASE%%:*}; cblock=${CUDA_CASE#*:}

OUT="results/optix_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$OUT"
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

echo "building"
ARCH_ARG=""; [ -n "${CUDA_ARCH:-}" ] && ARCH_ARG="CUDA_ARCH=$CUDA_ARCH"
make -s bin/ppm_compare && make -s cuda optix $ARCH_ARG || { echo "build failed"; exit 1; }

{
    echo "date: $(date -Iseconds)   host: $(hostname)"
    echo "cpu: $(lscpu | sed -n 's/^Model name:[[:space:]]*//p')"
    echo "gpu: $(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader 2>/dev/null || echo unknown)"
    echo "nvcc: $("${NVCC:-$(command -v nvcc || echo /usr/local/cuda/bin/nvcc)}" --version 2>/dev/null | tail -1)"
    echo "image: width ${WIDTH}, ${SPP} samples per pixel, max depth ${DEPTH}; worlds 1..${WORLDS}; repeats ${REPEATS}"
    echo "CUDA comparison case: float, scene in ${cscene} memory, block ${cblock}"
    echo "--- optix_check"
    ./bin/optix_check 2>&1
} > "$OUT/environment.txt"
cat "$OUT/environment.txt"

field() { sed -n "s/.* $1=\([^ ]*\).*/\1/p"; }
CSV="$OUT/runs.csv"; CNT="$OUT/counts.csv"; IMG="$OUT/image_checks.csv"
echo "world,program,repeat,objects,kernel_seconds,first_launch_seconds,bvh_seconds,setup_seconds" > "$CSV"
echo "world,program,sphere_tests,segments,samples,flops_model" > "$CNT"
echo "world,identical,rmse,max_abs_diff" > "$IMG"

counts_line() {   # $1 = file with the count run's stderr -> sphere_tests,segments,samples,flops_model
    local c f
    c=" $(grep '^counts' "$1")"; f=" $(grep '^flops_model' "$1")"
    local hits sky
    hits=$(echo "$c" | field hits); sky=$(echo "$c" | field sky)
    echo "$(echo "$c" | field sphere_tests),$((hits + sky)),$(echo "$c" | field samples),$(echo "$f" | sed -n 's/.*flops_model=\([^ ]*\).*/\1/p')"
}

fail=0
for w in $(seq 1 "$WORLDS"); do
    export RT_WORLD=$w
    for r in $(seq 1 "$REPEATS"); do
        img=/dev/null; [ "$r" = 1 ] && img="$TMP/optix.ppm"
        if ./bin/rt_optix "$WIDTH" "$SPP" "$DEPTH" 0 > "$img" 2> "$TMP/err"; then
            line=" $(grep 'kernel_seconds=' "$TMP/err" | tail -1)"
            echo "$w,optix,$r,$(echo "$line" | field objects),$(echo "$line" | field kernel_seconds),$(echo "$line" | field first_launch_seconds),$(echo "$line" | field bvh_seconds),$(echo "$line" | field setup_seconds)" >> "$CSV"
        else
            echo "world $w: optix failed: $(tail -3 "$TMP/err")"; fail=1; break 2
        fi
        img=/dev/null; [ "$r" = 1 ] && img="$TMP/cuda.ppm"
        if "./bin/rt_cuda_${cscene}_f32" "$WIDTH" "$SPP" "$DEPTH" 0 "$cblock" > "$img" 2> "$TMP/err"; then
            line=" $(grep 'kernel_seconds=' "$TMP/err" | tail -1)"
            echo "$w,cuda,$r,$(echo "$line" | field objects),$(echo "$line" | field kernel_seconds),,," >> "$CSV"
        else
            echo "world $w: cuda failed: $(tail -1 "$TMP/err")"; fail=1; break 2
        fi
    done
    ./bin/rt_optix "$WIDTH" "$SPP" "$DEPTH" 0 count > /dev/null 2> "$TMP/c_optix" && echo "$w,optix,$(counts_line "$TMP/c_optix")" >> "$CNT"
    "./bin/rt_cuda_${cscene}_f32" "$WIDTH" "$SPP" "$DEPTH" 0 "$cblock" count > /dev/null 2> "$TMP/c_cuda" && echo "$w,cuda,$(counts_line "$TMP/c_cuda")" >> "$CNT"
    cmp_out=" $(./bin/ppm_compare "$TMP/cuda.ppm" "$TMP/optix.ppm")"
    echo "$w,$(echo "$cmp_out" | field identical),$(echo "$cmp_out" | field rmse),$(echo "$cmp_out" | field max_abs_diff)" >> "$IMG"
    [ "$w" = 1 ] && cp "$TMP/optix.ppm" "$OUT/optix_world1.ppm" && cp "$TMP/cuda.ppm" "$OUT/cuda_world1.ppm"
    printf '  world %3s  objects %s  optix %ss  cuda %ss  image: %s\n' "$w" \
        "$(tail -1 "$CSV" | cut -d, -f4)" "$(grep "^$w,optix," "$CSV" | tail -1 | cut -d, -f5)" \
        "$(grep "^$w,cuda," "$CSV" | tail -1 | cut -d, -f5)" "$(echo "$cmp_out" | sed 's/^ *//' | cut -c1-60)"
done
unset RT_WORLD
[ "$fail" = 1 ] && echo "stopped early; partial results in $OUT"

python3 -I - "$CSV" "$CNT" "$IMG" <<'PY' | tee "$OUT/summary.txt"
import csv, statistics, sys
runs = list(csv.DictReader(open(sys.argv[1])))
cnts = {(r["world"], r["program"]): r for r in csv.DictReader(open(sys.argv[2]))}
imgs = list(csv.DictReader(open(sys.argv[3])))
def med(xs): return statistics.median(xs) if xs else float("nan")
per = {}   # (world, program) -> median kernel seconds etc.
for (w, p) in {(r["world"], r["program"]) for r in runs}:
    rs = [r for r in runs if r["world"] == w and r["program"] == p]
    per[(w, p)] = {
        "k": med([float(r["kernel_seconds"]) for r in rs]),
        "first": med([float(r["first_launch_seconds"]) for r in rs if r["first_launch_seconds"]]),
        "bvh": med([float(r["bvh_seconds"]) for r in rs if r["bvh_seconds"]]),
        "objects": int(rs[0]["objects"] or 0)}
worlds = sorted({w for (w, p) in per}, key=int)
def stats(xs):
    xs = [x for x in xs if x == x]
    if not xs: return "n/a"
    return f"{min(xs):10.4g} {max(xs):10.4g} {statistics.mean(xs):10.4g} {statistics.median(xs):10.4g}"
rows = []
def add(name, f):
    rows.append((name, stats([f(w) for w in worlds])))
def seg(w, p):
    c = cnts.get((w, p)); return int(c["segments"]) if c else float("nan")
def tests(w, p):
    c = cnts.get((w, p)); return int(c["sphere_tests"]) if c else float("nan")
add("spheres in the world", lambda w: per[(w, "optix")]["objects"])
for p, label in (("optix", "OptiX (RT core)"), ("cuda", "CUDA")):
    add(f"{label}: kernel seconds", lambda w, p=p: per[(w, p)]["k"])
    add(f"{label}: M ray segments/s", lambda w, p=p: seg(w, p) / per[(w, p)]["k"] / 1e6)
    add(f"{label}: sphere tests per segment", lambda w, p=p: tests(w, p) / seg(w, p))
add("OptiX: first (cold) launch seconds", lambda w: per[(w, "optix")]["first"])
add("OptiX: BVH build seconds", lambda w: per[(w, "optix")]["bvh"])
add("speed-up, CUDA time / OptiX time", lambda w: per[(w, "cuda")]["k"] / per[(w, "optix")]["k"])
print(f"{len(worlds)} worlds; per world the median of the repeats, then across worlds:\n")
print(f"{'':40} {'min':>10} {'max':>10} {'mean':>10} {'median':>10}")
for name, s in rows: print(f"{name:40} {s}")
same = sum(1 for r in imgs if r["identical"] == "yes")
rm = [float(r["rmse"]) for r in imgs if r["rmse"]]
print(f"\nimages, OptiX vs CUDA (same world, same seed): {same} of {len(imgs)} byte-identical; "
      f"rmse max {max(rm) if rm else float('nan'):.4f}, mean {statistics.mean(rm) if rm else float('nan'):.4f}")
if "1" in worlds:
    o, c = per[("1", "optix")], per[("1", "cuda")]
    print(f"\nworld 1 (the original scene): OptiX {o['k']:.4f} s, CUDA {c['k']:.4f} s, "
          f"speed-up {c['k'] / o['k']:.2f}x; sphere tests per segment OptiX {tests('1','optix') / seg('1','optix'):.1f}, "
          f"CUDA {tests('1','cuda') / seg('1','cuda'):.1f}")
print("\nOptiX 'sphere tests' = calls of the intersection program (the SM's work after the RT core's box tests).")
print("OptiX kernel seconds = second (warm) launch; the CUDA program launches once.")
PY
echo "saved in $OUT"
