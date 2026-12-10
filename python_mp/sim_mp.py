"""Simulación con multiprocessing: Barnes–Hut en paralelo + leapfrog KDK.

Mismos parámetros, salidas e integrador que `sim_serial` (SPEC.md §1, §2 y §5).
Solo cambia quién calcula las fuerzas: un Pool de --workers procesos.

Parámetro adicional (no está en la SPEC; es propio de la versión Python):
    --strategy {shared,rebuild,pickle}   cómo llega el árbol a los workers
                                         (ver bh_mp.py); por defecto "shared".

Uso:
    python -m python_mp.sim_mp --input data/uniform_5000.txt --workers 4 --out out/mp_5000
"""

import argparse
import os

from python_mp.bh_mp import STRATEGIES, ParallelForces
from python_mp.leapfrog import relative_energy_drift, run_leapfrog, write_energy_csv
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
    args = parser.parse_args()

    pos, vel, mass = read_particles(args.input)

    totals = dict.fromkeys(PHASES, 0.0)
    calls = [0]

    with ParallelForces(mass, args.eps, args.theta, args.workers, args.strategy) as forces:
        def accel(p):
            acc = forces(p)
            calls[0] += 1
            if calls[0] > 1:  # sin la evaluación inicial (D3)
                for phase in PHASES:
                    totals[phase] += forces.last_timing[phase]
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

    print(f"N = {len(mass)}, theta = {args.theta}, steps = {args.steps}, dt = {args.dt}, eps = {args.eps}")
    print(f"workers = {args.workers}, strategy = {args.strategy}, "
          f"evaluaciones de fuerza = {result.force_evaluations}")
    print("tiempo total por fase (sin la evaluacion inicial): "
          + ", ".join(f"{p} {totals[p]:.2f} s" for p in PHASES))
    print(f"fuerzas (pared) {result.seconds_force:.2f} s, integrate {result.seconds_integrate:.4f} s")
    if result.energy:
        print(f"max |E - E0| / |E0| = {relative_energy_drift(result.energy):.3e}")
    print(f"salidas con prefijo {args.out}")


if __name__ == "__main__":
    main()
