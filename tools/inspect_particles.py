"""Describe un archivo de partículas antes de simularlo (para la demo).

Imprime N, la masa total, la caja envolvente (de ella sale el cubo raíz), el
centro de masa, la rapidez típica y qué tan concentrada está la distribución:
- radios desde el centro de masa (percentiles 10, 50 y 90);
- ocupación de una rejilla de 16³ celdas sobre el cubo raíz: fracción de las
  partículas en la celda más llena y celdas vacías. Con datos uniformes cada
  celda tiene ~N/4096; si la más llena tiene el 50 %, el árbol será muy
  profundo ahí y un reparto por regiones del espacio quedará desbalanceado;
- partículas en posiciones repetidas (comparten hoja a profundidad máxima, D8).

También sugiere un dt: el tiempo de caída libre de la región más densa,
t_ff = sqrt(3π / (32 G ρ)), dividido entre 50.

Uso:
    python -m tools.inspect_particles data/demo.txt
"""

import argparse
import math

import numpy as np

from tools.particles_io import read_particles


def describe(pos, vel, mass, grid=16):
    n = len(mass)
    lo, hi = pos.min(axis=0), pos.max(axis=0)
    side = float((hi - lo).max()) * (1 + 1e-6) or 1.0
    center = (lo + hi) / 2
    origin = center - side / 2
    com = (mass[:, None] * pos).sum(axis=0) / mass.sum()
    r = np.linalg.norm(pos - com, axis=1)

    cells = np.clip(((pos - origin) / side * grid).astype(int), 0, grid - 1)
    flat = (cells[:, 0] * grid + cells[:, 1]) * grid + cells[:, 2]
    counts = np.bincount(flat, minlength=grid ** 3)
    densest_mass = mass[flat == counts.argmax()].sum()
    cell_volume = (side / grid) ** 3
    rho = densest_mass / cell_volume
    t_ff = math.sqrt(3 * math.pi / (32 * rho)) if rho > 0 else math.inf

    unique = np.unique(pos, axis=0).shape[0]
    speed = np.linalg.norm(vel, axis=1)
    return {
        "N": n,
        "masa total": float(mass.sum()),
        "caja min": lo, "caja max": hi, "lado del cubo raiz": side,
        "centro de masa": com,
        "radio desde el c.m. p10/p50/p90": np.percentile(r, [10, 50, 90]),
        "rapidez rms": float(np.sqrt((speed ** 2).mean())),
        f"celda mas llena (rejilla {grid}^3)": counts.max() / n,
        "celdas vacias": float((counts == 0).mean()),
        "posiciones repetidas": n - unique,
        "t_ff de la celda mas densa": t_ff,
        "dt sugerido (t_ff / 50)": t_ff / 50,
    }


def main():
    parser = argparse.ArgumentParser(description="Describe una distribucion de particulas.")
    parser.add_argument("path", help="archivo de 7 columnas")
    args = parser.parse_args()
    pos, vel, mass = read_particles(args.path)
    with np.printoptions(precision=4, suppress=True):
        for key, value in describe(pos, vel, mass).items():
            if isinstance(value, float):
                value = f"{value:.4g}"
            print(f"{key:34s} {value}")


if __name__ == "__main__":
    main()
