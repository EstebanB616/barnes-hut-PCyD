"""Barrido de θ: error de Barnes–Hut serial frente a la suma directa (SPEC.md §6, T4).

Calcula la referencia directa una vez y, para cada θ, las aceleraciones por
Barnes–Hut. Imprime una tabla con el error relativo y el costo.

Uso:
    python -m tools.theta_sweep --n 2000
    python -m tools.theta_sweep --input data/uniform_5000.txt --thetas 0 0.3 0.5 0.7 1.0
"""

import argparse
import time

from python_mp.bh_serial import accelerations as bh_accelerations
from python_mp.octree import build_octree
from tools.compare_forces import error_summary
from tools.direct_sum import accelerations as direct_accelerations
from tools.gen_uniform import generate_uniform
from tools.particles_io import read_particles


def main():
    parser = argparse.ArgumentParser(description="Error de Barnes–Hut frente a la suma directa según theta.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--n", type=int, help="generar N partículas uniformes (semilla = N)")
    source.add_argument("--input", help="archivo de partículas (N × 7)")
    parser.add_argument("--thetas", type=float, nargs="+", default=[0.0, 0.3, 0.5, 0.7, 1.0])
    parser.add_argument("--eps", type=float, default=0.01)
    args = parser.parse_args()

    if args.input:
        pos, _, mass = read_particles(args.input)
    else:
        pos, _, mass = generate_uniform(args.n)

    t0 = time.perf_counter()
    ref = direct_accelerations(pos, mass, args.eps)
    t_direct = time.perf_counter() - t0

    t0 = time.perf_counter()
    tree = build_octree(pos, mass)
    t_build = time.perf_counter() - t0

    print(f"N = {len(mass)}, eps = {args.eps}, nodos = {tree.n_nodes}, "
          f"build {t_build:.2f} s, directa {t_direct:.2f} s")
    print(f"{'theta':>6} {'mediana':>10} {'p99':>10} {'max':>10} {'inter/part':>11} {'force (s)':>10}")

    for theta in args.thetas:
        t0 = time.perf_counter()
        acc, interactions = bh_accelerations(pos, mass, args.eps, theta, tree=tree)
        elapsed = time.perf_counter() - t0
        s = error_summary(acc, ref)
        print(f"{theta:6.2f} {s['median']:10.2e} {s['p99']:10.2e} {s['max']:10.2e} "
              f"{interactions.mean():11.1f} {elapsed:10.2f}")


if __name__ == "__main__":
    main()
