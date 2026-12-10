"""Simulación con multiprocessing: Barnes–Hut en paralelo + leapfrog KDK.

Mismos parámetros, salidas e integrador que `sim_serial` (SPEC.md §1, §2 y §5).
Solo cambia quién calcula las fuerzas: un Pool de --workers procesos.

Parámetros adicionales (no están en la SPEC; son propios de la versión Python):
    --strategy {shared,rebuild,pickle}   cómo llega el árbol a los workers
                                         (ver bh_mp.py); por defecto "shared".
    --machine NOMBRE, --rep K            solo para el CSV de tiempos

Salidas: las de SPEC.md §1, incluido <out>_timing.csv (§8). Fases del CSV,
acumuladas en todos los pasos sin la evaluación inicial (D3):
    build      árbol en el padre + construcción o apertura del árbol en el
               worker más lento (en "rebuild" lo construye cada worker)
    comm       todo lo demás de la evaluación de fuerzas: copia a memoria
               compartida, envío y recogida del Pool, espera y reparto
               (= pared de la evaluación − build − force)
    force      recorrido del worker más lento
    integrate  kicks y drift
    total      suma de las anteriores
build + comm + force es el tiempo de pared de la evaluación de fuerzas.

Uso:
    python -m python_mp.sim_mp --input data/uniform_5000.txt --workers 4 --out out/mp_5000
"""

import argparse
import os
import time

from python_mp.bh_mp import STRATEGIES, ParallelForces
from python_mp.leapfrog import relative_energy_drift, run_leapfrog, write_energy_csv
from python_mp.timing import write_timing_csv
from tools.particles_io import read_particles, write_particles, write_vectors

PHASES = ("build", "share", "map", "w_build", "w_force")


def main():
    parser = argparse.ArgumentParser(description="Simulacion con multiprocessing: Barnes-Hut + leapfrog KDK.")
    parser.add_argument("--input", required=True, help="archivo de particulas (N x 7)")
    parser.add_argument("--steps", type=int, default=100, help="pasos de tiempo (por defecto 100)")
    parser.add_argument("--dt", type=float, default=1e-3, help="paso de tiempo (por defecto 1e-3)")
    parser.add_argument("--eps", type=float, default=0.01, help="suavizado eps (por defecto 0.01)")
    parser.add_argument("--theta", type=float, default=0.5, help="criterio de apertura (por defecto 0.5)")
    parser.add_argument("--workers", type=int, default=1, help="procesos del Pool (por defecto 1)")
    parser.add_argument("--energy-every", type=int, default=10,
                        help="registrar la energia cada k pasos (por defecto 10; 0 la desactiva)")
    parser.add_argument("--dump-acc", action="store_true", help="escribir las aceleraciones del paso 0")
    parser.add_argument("--out", default="out/run", help="prefijo de las salidas (por defecto out/run)")
    parser.add_argument("--strategy", choices=STRATEGIES, default="shared",
                        help="como llega el arbol a los workers (por defecto shared)")
    parser.add_argument("--machine", default="local", help="nombre de la maquina para el CSV de tiempos")
    parser.add_argument("--rep", type=int, default=0, help="numero de repeticion para el CSV de tiempos")
    args = parser.parse_args()

    pos, vel, mass = read_particles(args.input)

    totals = dict.fromkeys(PHASES, 0.0)
    csv_phases = dict.fromkeys(("build", "comm", "force"), 0.0)
    imbalances = []
    calls = [0]

    with ParallelForces(mass, args.eps, args.theta, args.workers, args.strategy) as forces:
        def accel(p):
            t0 = time.perf_counter()
            acc = forces(p)
            wall = time.perf_counter() - t0
            calls[0] += 1
            if calls[0] > 1:  # sin la evaluación inicial (D3)
                t = forces.last_timing
                for phase in PHASES:
                    totals[phase] += t[phase]
                build = t["build"] + t["w_slow_build"]
                force = t["w_slow_force"]
                csv_phases["build"] += build
                csv_phases["force"] += force
                csv_phases["comm"] += wall - build - force
                imbalances.append(t["imbalance"])
            return acc

        result = run_leapfrog(pos, vel, mass, accel, args.dt, args.steps, args.eps, args.energy_every)

    out_dir = os.path.dirname(args.out)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    write_particles(f"{args.out}_final.txt", result.pos, result.vel, mass)
    if result.energy:
        write_energy_csv(f"{args.out}_energy.csv", result.energy)
    if args.dump_acc:
        write_vectors(f"{args.out}_acc.txt", result.acc0)
    csv_phases["integrate"] = result.seconds_integrate
    write_timing_csv(f"{args.out}_timing.csv", "python_mp", args.strategy, args.machine, len(mass),
                     args.theta, args.eps, args.dt, args.workers, args.rep, args.steps, csv_phases)

    print(f"N = {len(mass)}, theta = {args.theta}, steps = {args.steps}, dt = {args.dt}, eps = {args.eps}")
    print(f"workers = {args.workers}, strategy = {args.strategy}, "
          f"evaluaciones de fuerza = {result.force_evaluations}")
    print("tiempo total por fase (sin la evaluacion inicial): "
          + ", ".join(f"{p} {totals[p]:.2f} s" for p in PHASES))
    print(f"fuerzas (pared) {result.seconds_force:.2f} s, integrate {result.seconds_integrate:.4f} s")
    print("fases del CSV: " + ", ".join(f"{p} {v:.3f} s" for p, v in csv_phases.items())
          + f", total {sum(csv_phases.values()):.3f} s")
    if imbalances:
        print(f"desbalance medio (max/medio de w_force) = {sum(imbalances) / len(imbalances):.3f}")
    if result.energy:
        print(f"max |E - E0| / |E0| = {relative_energy_drift(result.energy):.3e}")
    print(f"salidas con prefijo {args.out}")


if __name__ == "__main__":
    main()
