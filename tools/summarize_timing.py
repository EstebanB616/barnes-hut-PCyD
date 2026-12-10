"""Resume un CSV de tiempos (formato SPEC.md §8): mediana por fase, speedup y eficiencia.

Solo usa la biblioteca estándar (sirve en WSL sin numpy).

Uso:
    python3 tools/summarize_timing.py out/bench_omp/omp_uniform_20000_costzones.csv
"""

import argparse
import csv
import statistics
from collections import defaultdict


def main():
    parser = argparse.ArgumentParser(description="Mediana por fase y speedup de un CSV de tiempos.")
    parser.add_argument("csv", help="CSV con columnas version,variant,...,workers,rep,phase,seconds_total,steps")
    args = parser.parse_args()

    # (version, variant, N) -> workers -> phase -> [segundos de cada repetición]
    data = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    with open(args.csv, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            key = (row["version"], row["variant"], row["N"])
            data[key][int(row["workers"])][row["phase"]].append(float(row["seconds_total"]))

    for (version, variant, n), by_workers in data.items():
        phases = list(next(iter(by_workers.values())).keys())
        print(f"\n{version} / {variant} / N = {n}  (mediana de las repeticiones, segundos)")
        print(f"{'hilos':>6} " + " ".join(f"{p:>10}" for p in phases) + f" {'speedup':>8} {'eficiencia':>10}")

        # Speedup respecto a la misma versión con 1 hilo (D17); debe estar en el CSV.
        base = statistics.median(by_workers[1]["total"]) if 1 in by_workers else None
        for workers in sorted(by_workers):
            med = {p: statistics.median(v) for p, v in by_workers[workers].items()}
            speedup = base / med["total"] if base else float("nan")
            efficiency = speedup / workers
            print(f"{workers:>6} " + " ".join(f"{med[p]:10.3f}" for p in phases)
                  + f" {speedup:8.2f} {efficiency:10.2f}")


if __name__ == "__main__":
    main()
