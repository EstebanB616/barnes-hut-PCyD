"""Distribución concentrada, adversaria para el balance de carga (SPEC.md §7).

- Una fracción de las partículas (por defecto 95 %, y como las masas son
  iguales, 95 % de la masa) en un cubo de lado 0.1 (volumen 1e-3) centrado en
  (0.5, 0.5, 0.5) o en `center`; el resto, uniforme en el cubo unitario.
- Centrado, el cúmulo cae por igual en los 8 octantes del cubo raíz. Fuera del
  centro (por ejemplo `--center 0.8 0.8 0.8`) cae casi entero en uno: así
  se castiga un reparto por regiones iguales del espacio.
- Velocidades iguales a cero y masas iguales a 1/N.
- Semilla fija: por convenio, semilla = N si no se indica otra.

Con esta distribución, repartir el mismo número de partículas por proceso
deja mucho más trabajo a unos que a otros: sirve para medir el desbalance.

Uso:
    python -m tools.gen_concentrated --n 20000 --out data/concentrated_20000.txt
"""

import argparse

import numpy as np

from tools.particles_io import write_particles


def generate_concentrated(n, seed=None, fraction=0.95, side=0.1, center=(0.5, 0.5, 0.5)):
    """Devuelve (pos, vel, mass) con `fraction` de las partículas en un cubo de lado `side`."""
    if n < 1:
        raise ValueError(f"n debe ser >= 1 y es {n}")
    if not 0.0 <= fraction <= 1.0:
        raise ValueError(f"fraction debe estar entre 0 y 1 y es {fraction}")
    if seed is None:
        seed = n

    rng = np.random.default_rng(seed)
    n_dense = int(round(fraction * n))
    dense = np.asarray(center) + side * (rng.random((n_dense, 3)) - 0.5)
    spread = rng.random((n - n_dense, 3))
    pos = np.vstack([dense, spread])
    vel = np.zeros((n, 3))
    mass = np.full(n, 1.0 / n)
    return pos, vel, mass


def main():
    parser = argparse.ArgumentParser(description="Distribucion concentrada (adversaria para el balance).")
    parser.add_argument("--n", type=int, required=True, help="numero de particulas")
    parser.add_argument("--seed", type=int, default=None, help="semilla (por defecto, N)")
    parser.add_argument("--fraction", type=float, default=0.95, help="fraccion en el cumulo (0.95)")
    parser.add_argument("--side", type=float, default=0.1, help="lado del cubo del cumulo (0.1)")
    parser.add_argument("--center", type=float, nargs=3, default=[0.5, 0.5, 0.5],
                        help="centro del cumulo (0.5 0.5 0.5)")
    parser.add_argument("--out", required=True, help="archivo de salida")
    args = parser.parse_args()

    pos, vel, mass = generate_concentrated(args.n, args.seed, args.fraction, args.side, args.center)
    write_particles(args.out, pos, vel, mass)
    seed = args.n if args.seed is None else args.seed
    print(f"{args.n} particulas (semilla {seed}, {args.fraction:.0%} en un cubo de lado {args.side}) "
          f"centrado en {tuple(args.center)}, escritas en {args.out}")


if __name__ == "__main__":
    main()
