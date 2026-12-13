"""Turns results/bench_*/runs.csv into markdown tables (standard library only).

usage: python3 -I scripts/summarize.py results/bench_.../runs.csv > summary.md
"""
import csv
import statistics
import sys
from collections import defaultdict


def main(path):
    groups = defaultdict(list)
    imbalance = defaultdict(list)
    for row in csv.DictReader(open(path)):
        if row["repeat"] == "check" or not row["render_seconds"]:
            continue
        key = (row["variant"], int(row["threads"]), row["schedule"])
        groups[key].append(float(row["render_seconds"]))
        if row["imbalance_max_over_mean"]:
            imbalance[key].append(float(row["imbalance_max_over_mean"]))

    med = {k: statistics.median(v) for k, v in groups.items()}
    serial = med.get(("serial", 1, "none"))
    omp1 = med.get(("openmp", 1, "dynamic,1"))
    max_threads = max(t for (v, t, s) in med if v == "openmp")

    def cell(x, fmt="{:.3f}"):
        return fmt.format(x) if x is not None else "n/a"

    print("# Benchmark summary\n")
    print("Median of the repeats. Render time excludes scene construction and, for the OpenMP")
    print("builds, writing the image file (the serial timer includes writing, which the upstream")
    print("code interleaves with rendering).\n")
    print(f"- Serial reference, median render seconds: {cell(serial)}")
    print(f"- OpenMP version at 1 thread, median render seconds: {cell(omp1)}\n")

    print("## OpenMP version, thread sweep (schedule dynamic,1)\n")
    print("| Threads | Median render seconds | Fastest | Slowest | Speedup over serial reference "
          "| Speedup over OpenMP at 1 thread | Parallel efficiency | Load imbalance (max / mean thread busy time) |")
    print("|---|---|---|---|---|---|---|---|")
    for (v, t, s) in sorted(k for k in med if k[0] == "openmp" and k[2] == "dynamic,1"):
        m = med[(v, t, s)]
        sp_serial = serial / m if serial else None
        sp_omp1 = omp1 / m if omp1 else None
        eff = sp_omp1 / t if sp_omp1 else None
        imb = statistics.median(imbalance[(v, t, s)]) if imbalance[(v, t, s)] else None
        print(f"| {t} | {m:.3f} | {min(groups[(v,t,s)]):.3f} | {max(groups[(v,t,s)]):.3f} "
              f"| {cell(sp_serial, '{:.2f}')} | {cell(sp_omp1, '{:.2f}')} "
              f"| {cell(eff, '{:.1%}')} | {cell(imb)} |")

    print(f"\n## OpenMP version, schedules at {max_threads} threads\n")
    print("| Schedule | Median render seconds | Speedup over OpenMP at 1 thread | Load imbalance (max / mean) |")
    print("|---|---|---|---|")
    for (v, t, s) in sorted(k for k in med if k[0] == "openmp" and k[1] == max_threads):
        m = med[(v, t, s)]
        imb = statistics.median(imbalance[(v, t, s)]) if imbalance[(v, t, s)] else None
        print(f"| {s} | {m:.3f} | {cell(omp1 / m if omp1 else None, '{:.2f}')} | {cell(imb)} |")

    print("\n## Comparison variants (schedule dynamic,1)\n")
    print("| Build | Threads | Median render seconds | Speedup over serial reference |")
    print("|---|---|---|---|")
    for (v, t, s) in sorted(med):
        if v in ("openmp_naive", "openmp_sharedptr", "openmp_crand") or \
           (v == "openmp" and t in (1, max_threads) and s == "dynamic,1"):
            m = med[(v, t, s)]
            print(f"| {v} | {t} | {m:.3f} | {cell(serial / m if serial else None, '{:.2f}')} |")


if __name__ == "__main__":
    main(sys.argv[1])
