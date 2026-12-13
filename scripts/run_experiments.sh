#!/usr/bin/env bash
# Runs everything in one go and prints one table:
#   - the serial reference (once),
#   - the OpenMP version,
#   - the kernel's own calculation on the CPU (cuda/rt_core.h), in double and in float, on 1 thread
#     and on all threads: the like-for-like CPU baseline for each precision,
#   - the CUDA version in double and in float, each with the scene in {global, constant, shared}
#     memory x block size {32 ... 1024}; 2048 is attempted too and reported as not possible
#     (a thread block holds at most 1024 threads),
#   - the image checks and the operation counts.
#
# usage (from the repository root):
#   bash scripts/run_experiments.sh              # 3 repeats per CUDA and OpenMP measurement
#   bash scripts/run_experiments.sh 5            # 5 repeats
#   WIDTH=400 bash scripts/run_experiments.sh 1  # quick smoke test
#   PRECISIONS=double bash scripts/run_experiments.sh    # only the double builds
#   CUDA_ARCH=sm_75 bash scripts/run_experiments.sh      # class server (TITAN RTX)
#
# Results are also saved in results/experiments_<date>_<time>/ (runs.csv, summary.txt, images).
set -uo pipefail
cd "$(dirname "$0")/.."

REPEATS=${1:-3}
WIDTH=${WIDTH:-1200}
SPP=${SPP:-10}
DEPTH=${DEPTH:-20}
BLOCKS=${BLOCKS:-"32 64 128 256 512 1024 2048"}
SCENES=${SCENES:-"global constant shared"}
PRECISIONS=${PRECISIONS:-"double float"}
OMP_THREADS=${OMP_THREADS:-$(nproc)}
SKIP_SERIAL=${SKIP_SERIAL:-0}        # 1 = do not rerun the 20-second serial reference

OUT="results/experiments_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$OUT"
TMP=$(mktemp -d)                     # images are written here first: the D: drive is slow from WSL
trap 'rm -rf "$TMP"' EXIT

echo "building"
make -s all || { echo "CPU build failed"; exit 1; }
if [ -n "${CUDA_ARCH:-}" ]; then make -s cuda CUDA_ARCH="$CUDA_ARCH"; else make -s cuda; fi \
    || { echo "CUDA build failed (see the compiler messages above)"; exit 1; }

{
    echo "date: $(date -Iseconds)"
    echo "cpu: $(lscpu | sed -n 's/^Model name:[[:space:]]*//p')  logical_cpus: $(nproc)"
    echo "gpu: $(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader 2>/dev/null || echo unknown)"
    echo "nvcc: $("${NVCC:-$(command -v nvcc || echo /usr/local/cuda/bin/nvcc)}" --version 2>/dev/null | tail -1)"
    echo "g++: $(g++ --version | head -1)"
    echo "image: ${WIDTH} wide, ${SPP} samples per pixel, max depth ${DEPTH}; repeats: ${REPEATS}; OpenMP threads: ${OMP_THREADS}"
} | tee "$OUT/environment.txt"

CSV="$OUT/runs.csv"
echo "version,real,scene,block,repeat,compute_seconds,upload_seconds,download_seconds,write_seconds,init_seconds" > "$CSV"
field() { sed -n "s/.* $1=\([^ ]*\).*/\1/p" | tail -1; }
suffix() { if [ "$1" = float ]; then echo "_f32"; else echo ""; fi; }

# ---- serial reference ------------------------------------------------------------------------
if [ "$SKIP_SERIAL" != 1 ]; then
    echo "serial reference (about 20 s at the default size)"
    ./bin/rt_serial "$WIDTH" "$SPP" "$DEPTH" > "$TMP/serial.ppm" 2> "$TMP/err"
    line=" $(grep 'render_seconds=' "$TMP/err" | tail -1)"
    echo "serial,double,,,1,$(echo "$line" | field render_seconds),,,," >> "$CSV"
fi

# ---- OpenMP ----------------------------------------------------------------------------------
echo "OpenMP, $OMP_THREADS threads, schedule dynamic,1"
for r in $(seq 1 "$REPEATS"); do
    OMP_NUM_THREADS=$OMP_THREADS OMP_SCHEDULE=dynamic,1 ./bin/rt_omp "$WIDTH" "$SPP" "$DEPTH" 0 > "$TMP/openmp.ppm" 2> "$TMP/err"
    line=" $(grep 'render_seconds=' "$TMP/err" | tail -1)"
    echo "openmp,double,,,$r,$(echo "$line" | field render_seconds),,,$(echo "$line" | field write_seconds)," >> "$CSV"
done

# ---- the kernel's calculation on the CPU: like-for-like baseline in each precision -----------
# The original serial and OpenMP programs are written in double throughout, so the CPU side of
# the float comparison is this: the same source the kernel runs (cuda/rt_core.h), on CPU threads.
for prec in $PRECISIONS; do
    echo "kernel calculation on the CPU, $prec: 1 thread (once), then $OMP_THREADS threads"
    OMP_NUM_THREADS=1 "./bin/rt_core_cpu$(suffix "$prec")" "$WIDTH" "$SPP" "$DEPTH" 0 > /dev/null 2> "$TMP/err"
    line=" $(grep 'render_seconds=' "$TMP/err" | tail -1)"
    echo "core_cpu,$prec,1 thread,,1,$(echo "$line" | field render_seconds),,,," >> "$CSV"
    for r in $(seq 1 "$REPEATS"); do
        OMP_NUM_THREADS=$OMP_THREADS "./bin/rt_core_cpu$(suffix "$prec")" "$WIDTH" "$SPP" "$DEPTH" 0 > "$TMP/core_cpu_$prec.ppm" 2> "$TMP/err"
        line=" $(grep 'render_seconds=' "$TMP/err" | tail -1)"
        echo "core_cpu,$prec,$OMP_THREADS threads,,$r,$(echo "$line" | field render_seconds),,,," >> "$CSV"
    done
done

# ---- CUDA: 15 cases per precision ------------------------------------------------------------
: > "$OUT/cuda_failures.txt"
for prec in $PRECISIONS; do
    for scene in $SCENES; do
        for block in $BLOCKS; do
            for r in $(seq 1 "$REPEATS"); do
                img="$TMP/cuda_${prec}_${scene}_${block}.ppm"
                if "./bin/rt_cuda_${scene}$(suffix "$prec")" "$WIDTH" "$SPP" "$DEPTH" 0 "$block" > "$img" 2> "$TMP/err"; then
                    line=" $(grep 'kernel_seconds=' "$TMP/err" | tail -1)"
                    echo "cuda,$prec,$scene,$block,$r,$(echo "$line" | field kernel_seconds),$(echo "$line" | field upload_seconds),$(echo "$line" | field download_seconds),$(echo "$line" | field write_seconds),$(echo "$line" | field init_seconds)" >> "$CSV"
                    printf '  cuda %-6s %-8s block=%-4s repeat=%s  kernel %ss\n' "$prec" "$scene" "$block" "$r" "$(echo "$line" | field kernel_seconds)"
                else
                    echo "cuda $prec $scene block=$block: not run: $(tail -1 "$TMP/err")" | tee -a "$OUT/cuda_failures.txt"
                    rm -f "$img"
                    break
                fi
            done
        done
    done
done

# ---- operation counts (separate runs; their times are not used) ------------------------------
first_scene=${SCENES%% *}
: > "$OUT/operation_counts.txt"
FLOPS_ARGS=""
for prec in $PRECISIONS; do
    "./bin/rt_cuda_${first_scene}$(suffix "$prec")" "$WIDTH" "$SPP" "$DEPTH" 0 256 count > /dev/null 2> "$TMP/count_err" \
        || "./bin/rt_core_cpu$(suffix "$prec")" "$WIDTH" "$SPP" "$DEPTH" 0 count > /dev/null 2> "$TMP/count_err"
    { echo "[$prec]"; grep -E '^(counts|flops_model)' "$TMP/count_err"; } >> "$OUT/operation_counts.txt"
    FLOPS_ARGS="$FLOPS_ARGS $prec=$(sed -n 's/^flops_model=\([^ ]*\).*/\1/p' "$TMP/count_err")"
done

# ---- image checks ----------------------------------------------------------------------------
{
    echo "Image checks"
    for prec in $PRECISIONS; do
        echo "[$prec]"
        if [ "$prec" = double ]; then
            echo "  kernel calculation on the CPU vs OpenMP (same seed; expect identical=yes):"
            echo "    $(./bin/ppm_compare "$TMP/openmp.ppm" "$TMP/core_cpu_double.ppm")"
        fi
        ref=""
        for scene in $SCENES; do for block in $BLOCKS; do
            f="$TMP/cuda_${prec}_${scene}_${block}.ppm"
            [ -s "$f" ] || continue
            if [ -z "$ref" ]; then
                ref="$f"; refname="cuda $prec $scene block=$block"
                if [ "$prec" = double ]; then
                    echo "  $refname vs OpenMP (expect identical or almost identical):"
                else
                    echo "  $refname vs OpenMP, which is double (the cost of single precision: compare rmse"
                    echo "  with the noise floor of about 12.8 and look at the two means):"
                fi
                echo "    $(./bin/ppm_compare "$TMP/openmp.ppm" "$f")"
                echo "  $refname vs the same calculation on the CPU (expect identical or almost identical):"
                echo "    $(./bin/ppm_compare "$TMP/core_cpu_$prec.ppm" "$f")"
                if [ -s "$TMP/serial.ppm" ]; then
                    echo "  $refname vs serial (different random numbers; expect rmse near 12.8, same mean):"
                    echo "    $(./bin/ppm_compare "$TMP/serial.ppm" "$f")"
                fi
                echo "  the other $prec CUDA cases vs $refname (expect byte-identical):"
                same=0; diff=0
            else
                if cmp -s "$ref" "$f"; then same=$((same + 1))
                else diff=$((diff + 1)); echo "    cuda $prec $scene block=$block: DIFFERENT  $(./bin/ppm_compare "$ref" "$f")"; fi
            fi
        done; done
        if [ -n "$ref" ]; then echo "    byte-identical: $same, different: $diff"; cp "$ref" "$OUT/cuda_$prec.ppm"
        else echo "  no CUDA image was produced"; fi
    done
} > "$OUT/image_checks.txt"
[ -s "$TMP/openmp.ppm" ] && cp "$TMP/openmp.ppm" "$OUT/openmp.ppm"

# ---- table -----------------------------------------------------------------------------------
python3 -I - "$CSV" $FLOPS_ARGS <<'PY' | tee "$OUT/summary.txt"
import csv, statistics, sys
rows = list(csv.DictReader(open(sys.argv[1])))
flops = {}
for a in sys.argv[2:]:
    k, _, v = a.partition("=")
    try: flops[k] = float(v)
    except ValueError: pass
def f(x):
    try: return float(x)
    except ValueError: return None
groups = {}
for r in rows:
    groups.setdefault((r["version"], r["real"], r["scene"], r["block"]), []).append(r)
def med(g, k):
    v = [f(r[k]) for r in g if f(r[k]) is not None]
    return statistics.median(v) if v else None
serial = med(groups.get(("serial", "double", "", ""), []), "compute_seconds")
openmp = med(groups.get(("openmp", "double", "", ""), []), "compute_seconds")
print()
print("Times are medians over the repeats, in seconds. 'compute' is the render loop (serial: includes")
print("writing the image, as the original code does) or the kernel alone (CUDA). 'total' adds the")
print("copies to and from the GPU. GFLOP/s = modelled operation count / compute time, in the")
print("precision of that row. 'serial' and 'openmp' are the original programs (double). 'core_cpu' is")
print("the kernel's own source run on CPU threads. 'vs CPU same' divides the all-thread core_cpu time")
print("of the same precision by this row: the like-for-like GPU-against-CPU figure.")
print()
cpu_same = {}
for key, g in groups.items():
    if key[0] == "core_cpu" and key[2] != "1 thread": cpu_same[key[1]] = med(g, "compute_seconds")
hdr = f"{'version':<9}{'real':<8}{'scene':<11}{'block':>6}{'compute':>10}{'total':>10}{'vs serial':>11}{'vs OpenMP':>11}{'vs CPU same':>13}{'GFLOP/s':>10}"
print(hdr); print("-" * len(hdr))
best = {}
for key, g in groups.items():
    c = med(g, "compute_seconds")
    if c is None: continue
    up, down = med(g, "upload_seconds") or 0.0, med(g, "download_seconds") or 0.0
    fl = flops.get(key[1], 0)
    s1 = f"{serial / c:>10.2f}x" if serial else f"{'-':>11}"
    s2 = f"{openmp / c:>10.2f}x" if openmp else f"{'-':>11}"
    gf = f"{fl / c / 1e9:>10.2f}" if fl else f"{'-':>10}"
    cs = cpu_same.get(key[1])
    s3 = f"{cs / c:>12.2f}x" if cs else f"{'-':>13}"
    print(f"{key[0]:<9}{key[1]:<8}{key[2] or '-':<11}{key[3] or '-':>6}{c:>10.4f}{c + up + down:>10.4f}{s1}{s2}{s3}{gf}")
    if key[0] == "cuda" and (key[1] not in best or c < best[key[1]][1]): best[key[1]] = (key, c)
print()
for k, v in flops.items(): print(f"modelled operation count, {k}: {v:.4e} floating-point operations for this image")
for k, (key, c) in best.items(): print(f"fastest CUDA case in {k}: scene in {key[2]} memory, block size {key[3]}, kernel {c:.4f} s")
if "double" in best and "float" in best: print(f"float over double, fastest against fastest: {best['double'][1] / best['float'][1]:.2f}x")
init = [f(r["init_seconds"]) for r in rows if r["version"] == "cuda" and f(r["init_seconds"]) is not None]
if init: print(f"GPU start-up (first CUDA call, not included above): median {statistics.median(init):.3f} s per run")
PY
echo
cat "$OUT/image_checks.txt"
[ -s "$OUT/operation_counts.txt" ] && { echo; echo "Event counts behind the operation model:"; cat "$OUT/operation_counts.txt"; }
[ -s "$OUT/cuda_failures.txt" ] && { echo; echo "CUDA cases that could not run:"; cat "$OUT/cuda_failures.txt"; }
echo
echo "Saved in $OUT/"
