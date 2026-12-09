"""Simulación serial completa: Barnes–Hut + leapfrog KDK (SPEC.md §2 y §5).

Parámetros con los nombres y valores por defecto de SPEC.md §2. Se añade
--direct (no está en la SPEC) para correr la misma simulación con la suma
directa O(N²) y tener una referencia con la que comparar.

Salidas (SPEC.md §1), con el prefijo --out:
    <out>_final.txt    estado final (x y z vx vy vz m), orden original
    <out>_energy.csv   step,t,K,U,E,px,py,pz
    <out>_acc.txt      aceleraciones del paso 0, solo con --dump-acc

Uso:
    python -m python_mp.sim_serial --input data/uniform_1000.txt --out out/bh_1000
    python -m python_mp.sim_serial --input data/uniform_1000.txt --direct --out out/direct_1000
"""

import argparse
import os

from python_mp.bh_serial import accelerations as bh_accelerations
from python_mp.leapfrog import relative_energy_drift, run_leapfrog, write_energy_csv
from tools.direct_sum import accelerations as direct_accelerations
from tools.particles_io import read_particles, write_particles, write_vectors


def make_accel(mass, eps, theta, direct=False):
    """Devuelve la función pos -> acc que usará el integrador."""
    if direct:
        return lambda pos: direct_accelerations(pos, mass, eps)
    # Barnes–Hut reconstruye el árbol en cada llamada, es decir, en cada paso.
    return lambda pos: bh_accelerations(pos, mass, eps, theta)[0]


def main():
    parser = argparse.ArgumentParser(description="Simulacion serial: Barnes-Hut + leapfrog KDK.")
    parser.add_argument("--input", required=True, help="archivo de particulas (N x 7)")
    parser.add_argument("--steps", type=int, default=100, help="pasos de tiempo (por defecto 100)")
    parser.add_argument("--dt", type=float, default=1e-3, help="paso de tiempo (por defecto 1e-3)")
    parser.add_argument("--eps", type=float, default=0.01, help="suavizado eps (por defecto 0.01)")
    parser.add_argument("--theta", type=float, default=0.5, help="criterio de apertura (por defecto 0.5)")
    parser.add_argument("--workers", type=int, default=1, help="sin efecto en la version serial")
    parser.add_argument("--energy-every", type=int, default=10,
                        help="registrar la energia cada k pasos (por defecto 10; 0 la desactiva)")
    parser.add_argument("--dump-acc", action="store_true", help="escribir las aceleraciones del paso 0")
    parser.add_argument("--out", default="out/run", help="prefijo de las salidas (por defecto out/run)")
    parser.add_argument("--direct", action="store_true",
                        help="usar la suma directa en lugar de Barnes-Hut (referencia)")
    args = parser.parse_args()

    pos, vel, mass = read_particles(args.input)
    accel = make_accel(mass, args.eps, args.theta, direct=args.direct)
    result = run_leapfrog(pos, vel, mass, accel, args.dt, args.steps, args.eps, args.energy_every)

    out_dir = os.path.dirname(args.out)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    write_particles(f"{args.out}_final.txt", result.pos, result.vel, mass)
    if result.energy:
        write_energy_csv(f"{args.out}_energy.csv", result.energy)
    if args.dump_acc:
        write_vectors(f"{args.out}_acc.txt", result.acc0)

    method = "directa" if args.direct else f"Barnes-Hut theta={args.theta}"
    print(f"N = {len(mass)}, {method}, steps = {args.steps}, dt = {args.dt}, eps = {args.eps}")
    print(f"evaluaciones de fuerza = {result.force_evaluations}")
    print(f"tiempo: force {result.seconds_force:.2f} s, integrate {result.seconds_integrate:.4f} s "
          f"(sin la evaluacion inicial)")
    if result.energy:
        first, last = result.energy[0], result.energy[-1]
        print(f"E0 = {first['E']:.10g}, E_final = {last['E']:.10g}, "
              f"max |E - E0| / |E0| = {relative_energy_drift(result.energy):.3e}")
    print(f"salidas con prefijo {args.out}")


if __name__ == "__main__":
    main()
