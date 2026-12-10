"""Mide las tres estrategias de bh_mp para decidir cómo compartir el árbol (PY-1).

Para cada N, estrategia y número de workers:
  1. crea el Pool (no se mide: se crea una vez por simulación),
  2. hace 1 evaluación de calentamiento (no se mide; además fija los costos
     para el reparto por costo),
  3. hace --evals evaluaciones y toma la mediana de cada fase.

Las posiciones son las mismas en todas las evaluaciones: se mide el costo de
una evaluación de fuerzas, no una simulación.

Fases (ver ParallelForces.last_timing):
  build    construcción del árbol en el padre
  share    copia del árbol a memoria compartida
  map      tiempo de pared del reparto; incluye envío y recogida
  w_build  construcción (rebuild) o apertura del árbol en el worker más lento
  w_force  recorrido en el worker más lento
  total    build + share + map: lo que tarda una evaluación para el integrador
  overhead map − w_total (worker más lento): comunicación, pickle y espera

Uso:
    python -m python_mp.bench_strategies --n 5000 20000 --workers 1 2 4 8 --csv bench/results/py_strategies.csv
"""

import argparse
import statistics
import time

from python_mp.bh_mp import STRATEGIES, ParallelForces
from python_mp.bh_serial import accelerations
from python_mp.octree import build_octree
from tools.gen_uniform import generate_uniform

CSV_HEADER = "version,variant,machine,N,theta,eps,dt,workers,rep,phase,seconds_total,steps"


def measure(pos, mass, eps, theta, workers, strategy, evals):
    """Mediana por fase de `evals` evaluaciones, tras una de calentamiento."""
    samples = []
    with ParallelForces(mass, eps, theta, workers, strategy) as forces:
        forces(pos)  # calentamiento
        for _ in range(evals):
            t0 = time.perf_counter()
            forces(pos)
            t = dict(forces.last_timing)
            t["total"] = time.perf_counter() - t0
            t["overhead"] = t["map"] - t["w_total"]
            samples.append(t)
    return {k: statistics.median(s[k] for s in samples) for k in samples[0]}


def main():
    parser = argparse.ArgumentParser(description="Compara las estrategias shared, rebuild y pickle.")
    parser.add_argument("--n", type=int, nargs="+", default=[5000, 20000])
    parser.add_argument("--workers", type=int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--strategies", nargs="+", choices=STRATEGIES, default=list(STRATEGIES))
    parser.add_argument("--evals", type=int, default=3, help="evaluaciones medidas por caso")
    parser.add_argument("--theta", type=float, default=0.5)
    parser.add_argument("--eps", type=float, default=0.01)
    parser.add_argument("--csv", default=None, help="archivo CSV de salida (formato SPEC.md §8)")
    parser.add_argument("--machine", default="local", help="nombre de la maquina para el CSV")
    args = parser.parse_args()

    machine = args.machine
    rows = []
    cols = ("build", "share", "w_build", "w_force", "overhead", "total", "imbalance")

    for n in args.n:
        pos, _, mass = generate_uniform(n)

        # Referencia serial: construcción + recorrido, sin Pool.
        t0 = time.perf_counter()
        tree = build_octree(pos, mass)
        t1 = time.perf_counter()
        accelerations(pos, mass, args.eps, args.theta, tree=tree)
        t2 = time.perf_counter()
        serial = t2 - t0
        print(f"\nN = {n}: serial build {t1 - t0:.2f} s + force {t2 - t1:.2f} s = {serial:.2f} s")
        print(f"{'strategy':>8} {'w':>3} " + " ".join(f"{c:>9}" for c in cols) + f" {'speedup':>8}")

        for strategy in args.strategies:
            base = None
            for workers in args.workers:
                m = measure(pos, mass, args.eps, args.theta, workers, strategy, args.evals)
                if workers == 1:
                    base = m["total"]
                speedup = (base / m["total"]) if base else float("nan")
                print(f"{strategy:>8} {workers:>3} " + " ".join(f"{m[c]:9.3f}" for c in cols)
                      + f" {speedup:8.2f}")
                for phase in ("build", "share", "w_build", "w_force", "overhead", "total"):
                    rows.append(f"python_mp,{strategy},{machine},{n},{args.theta},{args.eps},,"
                                f"{workers},median{args.evals},{phase},{m[phase]:.6f},1")

    if args.csv:
        with open(args.csv, "w", encoding="utf-8", newline="\n") as f:
            f.write(CSV_HEADER + "\n")
            f.write("\n".join(rows) + "\n")
        print(f"\nCSV escrito en {args.csv}")


if __name__ == "__main__":
    main()
