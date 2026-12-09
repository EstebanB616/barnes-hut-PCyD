"""Generador reproducible de la distribución uniforme del enunciado (SPEC.md §7).

- Posiciones al azar en el cubo unitario [0, 1)^3.
- Velocidades iguales a cero.
- Masas iguales a 1/N (masa total 1).
- Semilla fija: por convenio, semilla = N si no se indica otra.

Uso:
    python -m tools.gen_uniform --n 1000 --out data/uniform_1000.txt
    python -m tools.gen_uniform --n 1000 --seed 7 --out data/uniform_1000_s7.txt

Nota sobre reproducibilidad: la secuencia depende del generador PCG64 de numpy.
El archivo generado es lo que se comparte entre versiones (C, MPI y CUDA lo leen;
no lo regeneran), así que la reproducibilidad entre lenguajes la da el archivo.
"""

import argparse

import numpy as np

from tools.particles_io import write_particles


def generate_uniform(n, seed=None):
    """Devuelve (pos, vel, mass) para n partículas uniformes en el cubo unitario."""
    if n < 1:
        raise ValueError(f"n debe ser >= 1 y es {n}")
    if seed is None:
        seed = n

    rng = np.random.default_rng(seed)
    pos = rng.random((n, 3))
    vel = np.zeros((n, 3))
    mass = np.full(n, 1.0 / n)
    return pos, vel, mass


def main():
    parser = argparse.ArgumentParser(description="Distribución uniforme en el cubo unitario.")
    parser.add_argument("--n", type=int, required=True, help="número de partículas")
    parser.add_argument("--seed", type=int, default=None, help="semilla (por defecto, N)")
    parser.add_argument("--out", required=True, help="archivo de salida")
    args = parser.parse_args()

    pos, vel, mass = generate_uniform(args.n, args.seed)
    write_particles(args.out, pos, vel, mass)
    seed = args.n if args.seed is None else args.seed
    print(f"{args.n} partículas (semilla {seed}) escritas en {args.out}")


if __name__ == "__main__":
    main()
