#!/usr/bin/env bash
# Builds everything, checks the OpenMP images against the serial image, and times
#   - the serial reference,
#   - the OpenMP version from 1 to 32 threads (dynamic scheduling, one row per chunk),
#   - the OpenMP version at 32 threads under other schedules,
#   - the two comparison variants (naive, sharedptr) at 32 threads.
#
# usage (from the repository root):
#   bash scripts/run_benchmark.sh            # 3 repeats per measurement
#   bash scripts/run_benchmark.sh 5          # 5 repeats
#   WIDTH=400 SPP=10 DEPTH=20 bash scripts/run_benchmark.sh 1   # quick smoke test
#
# Results go to results/bench_<date>_<time>/ : environment.txt, runs.csv, summary.md,
# row_seconds_1thread.csv, and the images used for the checks.
set -euo pipefail
cd "$(dirname "$0")/.."

REPEATS=${1:-3}
WIDTH=${WIDTH:-1200}
SPP=${SPP:-10}
DEPTH=${DEPTH:-20}
THREAD_COUNTS=${THREAD_COUNTS:-"1 2 4 8 12 16 20 24 28 32"}
MAX_THREADS=${MAX_THREADS:-32}

OUT="results/bench_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$OUT"

make -s

# ---- environment -------------------------------------------------------------------------
{
    echo "date: $(date -Iseconds)"
    echo "kernel: $(uname -srm)"
    echo "cpu: $(lscpu | sed -n 's/^Model name:[[:space:]]*//p')"
    echo "logical_cpus (nproc): $(nproc)"
    echo "threads_per_core: $(lscpu | sed -n 's/^Thread(s) per core:[[:space:]]*//p')"
    echo "compiler: $(g++ --version | head -1)"
    echo "flags: see Makefile (-O3 -march=native -std=c++17, -fopenmp for the OpenMP builds)"
    echo "OMP_PROC_BIND=${OMP_PROC_BIND:-<unset>}  OMP_PLACES=${OMP_PLACES:-<unset>}"
    echo "image: ${WIDTH} wide, ${SPP} samples per pixel, max depth ${DEPTH}; repeats: ${REPEATS}"
} > "$OUT/environment.txt"
cat "$OUT/environment.txt"
if [ "$(nproc)" -lt "$MAX_THREADS" ]; then
    echo "WARNING: nproc is $(nproc), fewer than MAX_THREADS=$MAX_THREADS; timings above nproc oversubscribe."
fi

CSV="$OUT/runs.csv"
echo "variant,threads,schedule,repeat,render_seconds,write_seconds,imbalance_max_over_mean" > "$CSV"

# field <name> : reads one report line (with a leading space added) and prints the value of name=
field() { sed -n "s/.* $1=\([^ ]*\).*/\1/p" | tail -1; }

# run_one <variant-binary> <threads> <schedule> <repeat> <image-out or /dev/null> [seed]
run_one() {
    local bin=$1 threads=$2 sched=$3 rep=$4 img=$5 seed=${6:-0}
    local err; err=$(mktemp)
    OMP_NUM_THREADS=$threads OMP_SCHEDULE=$sched \
        "./bin/$bin" "$WIDTH" "$SPP" "$DEPTH" "$seed" > "$img" 2> "$err"
    local line; line=$(grep "render_seconds=" "$err" | tail -1)
    rm -f "$err"
    local variant render write imb
    variant=$(echo " $line" | field version)
    render=$(echo " $line" | field render_seconds)
    write=$(echo " $line" | field write_seconds); write=${write:-}
    imb=$(echo " $line" | field imbalance_max_over_mean); imb=${imb:-}
    echo "$variant,$threads,\"$sched\",$rep,$render,$write,$imb" >> "$CSV"
    printf '  %-17s threads=%-3s schedule=%-10s repeat=%s  render %ss\n' \
        "$variant" "$threads" "$sched" "$rep" "$render"
}

# Every timed run writes its image to /dev/null, so file-system speed (the D: drive seen from
# WSL is slow) never enters a timing. The images for the checks come from separate runs at the
# end, labelled "check" in runs.csv and left out of the summary.

# ---- serial reference --------------------------------------------------------------------
echo "serial reference"
for r in $(seq 1 "$REPEATS"); do
    # rt_serial takes three arguments; the fourth (seed) is ignored by it.
    run_one rt_serial 1 none "$r" /dev/null
done

# ---- OpenMP thread sweep -----------------------------------------------------------------
echo "OpenMP thread sweep (dynamic,1)"
for t in $THREAD_COUNTS; do
    for r in $(seq 1 "$REPEATS"); do
        if [ "$r" = 1 ] && [ "$t" = 1 ]; then
            RT_ROW_TIMES="$OUT/row_seconds_1thread.csv" run_one rt_omp "$t" dynamic,1 "$r" /dev/null
        else
            run_one rt_omp "$t" dynamic,1 "$r" /dev/null
        fi
    done
done

# ---- schedules at full thread count ------------------------------------------------------
echo "OpenMP schedules at $MAX_THREADS threads"
for s in static static,1 guided dynamic,4; do
    for r in $(seq 1 "$REPEATS"); do
        run_one rt_omp "$MAX_THREADS" "$s" "$r" /dev/null
    done
done

# ---- comparison variants at full thread count --------------------------------------------
echo "Comparison variants"
for r in $(seq 1 "$REPEATS"); do
    run_one rt_omp_sharedptr "$MAX_THREADS" dynamic,1 "$r" /dev/null
    run_one rt_omp_naive     "$MAX_THREADS" dynamic,1 "$r" /dev/null
    run_one rt_omp_naive     1                dynamic,1 "$r" /dev/null
done

# ---- image checks ------------------------------------------------------------------------
echo "Image checks"
run_one rt_serial 1                none      check "$OUT/serial.ppm"                     > /dev/null
run_one rt_omp    1                dynamic,1 check "$OUT/openmp_1thread.ppm"             > /dev/null
run_one rt_omp    "$MAX_THREADS"   dynamic,1 check "$OUT/openmp_${MAX_THREADS}threads.ppm" > /dev/null
run_one rt_omp    "$MAX_THREADS"   dynamic,1 check "$OUT/openmp_seed1.ppm" 1             > /dev/null
{
    echo "openmp 1 thread vs openmp $MAX_THREADS threads (expect byte-identical):"
    if cmp -s "$OUT/openmp_1thread.ppm" "$OUT/openmp_${MAX_THREADS}threads.ppm"; then
        echo "  byte-identical"
    else
        echo "  DIFFERENT"
    fi
    echo "serial vs openmp $MAX_THREADS threads (expect same mean, noise-level difference):"
    echo "  $(./bin/ppm_compare "$OUT/serial.ppm" "$OUT/openmp_${MAX_THREADS}threads.ppm")"
    echo "openmp seed 0 vs openmp seed 1 (the noise floor: two correct renders, different random numbers):"
    echo "  $(./bin/ppm_compare "$OUT/openmp_seed1.ppm" "$OUT/openmp_${MAX_THREADS}threads.ppm")"
} > "$OUT/image_checks.txt"
cat "$OUT/image_checks.txt"
rm -f "$OUT/openmp_1thread.ppm" "$OUT/openmp_seed1.ppm"   # keep serial.ppm and the 32-thread image

# ---- summary -----------------------------------------------------------------------------
python3 -I scripts/summarize.py "$CSV" > "$OUT/summary.md"
cat "$OUT/summary.md"
echo
echo "All results are in $OUT/"
