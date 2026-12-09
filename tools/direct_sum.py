"""Suma directa O(N²) en float64: la referencia contra la que se valida Barnes–Hut.

Fórmulas (SPEC.md §3, suavizado Plummer, G = 1):

    a_i = G · Σ_{j≠i} m_j (x_j − x_i) / (|x_j − x_i|² + ε²)^{3/2}
    Φ_i = −G · Σ_{j≠i} m_j / sqrt(|x_j − x_i|² + ε²)
    U   = ½ Σ_i m_i Φ_i        K = ½ Σ_i m_i |v_i|²        E = K + U

El término j = i se excluye explícitamente en las dos sumas. En la aceleración
daría cero de todos modos si ε > 0, pero en el potencial aportaría −m_i/ε.

Está pensada para sistemas pequeños (verificación con N de unos miles). Para no
crear matrices N×N completas, recorre las partículas en bloques de filas; el
resultado no depende del tamaño de bloque salvo por redondeo.

Uso:
    python -m tools.direct_sum --input data/uniform_1000.txt --eps 0.01 --out data/uniform_1000_acc.txt
"""

import argparse

import numpy as np

from tools.particles_io import read_particles, write_vectors

G = 1.0

# Número máximo de pares (fila, columna) que se materializan a la vez.
# 4e6 pares ocupan ~100 MB en el arreglo de diferencias (pares × 3 × 8 bytes).
MAX_PAIRS_PER_BLOCK = 4_000_000


def _block_ranges(n, block_size):
    """Rangos [inicio, fin) de filas que se procesan juntas."""
    if block_size is None:
        block_size = max(1, MAX_PAIRS_PER_BLOCK // n)
    for start in range(0, n, block_size):
        yield start, min(start + block_size, n)


def accelerations(pos, mass, eps, block_size=None):
    """Aceleración de cada partícula por suma directa. Devuelve un arreglo (N, 3)."""
    pos = np.asarray(pos, dtype=np.float64)
    mass = np.asarray(mass, dtype=np.float64)
    if eps < 0:
        raise ValueError(f"eps debe ser >= 0 y es {eps}")

    n = len(mass)
    acc = np.zeros((n, 3))
    eps2 = eps * eps

    for start, stop in _block_ranges(n, block_size):
        rows = np.arange(start, stop)
        # dx[k, j] = x_j − x_i, con i = start + k
        dx = pos[np.newaxis, :, :] - pos[rows, np.newaxis, :]
        r2 = np.einsum("kjd,kjd->kj", dx, dx) + eps2

        with np.errstate(divide="ignore"):
            inv_r3 = r2 ** -1.5
        inv_r3[rows - start, rows] = 0.0  # excluir j = i

        weights = inv_r3 * mass[np.newaxis, :]
        acc[start:stop] = G * np.einsum("kj,kjd->kd", weights, dx)

    return acc


def potentials(pos, mass, eps, block_size=None):
    """Potencial Φ_i de cada partícula por suma directa. Devuelve un arreglo (N,)."""
    pos = np.asarray(pos, dtype=np.float64)
    mass = np.asarray(mass, dtype=np.float64)
    if eps < 0:
        raise ValueError(f"eps debe ser >= 0 y es {eps}")

    n = len(mass)
    phi = np.zeros(n)
    eps2 = eps * eps

    for start, stop in _block_ranges(n, block_size):
        rows = np.arange(start, stop)
        dx = pos[np.newaxis, :, :] - pos[rows, np.newaxis, :]
        r2 = np.einsum("kjd,kjd->kj", dx, dx) + eps2

        with np.errstate(divide="ignore"):
            inv_r = r2 ** -0.5
        inv_r[rows - start, rows] = 0.0  # excluir j = i

        phi[start:stop] = -G * (inv_r @ mass)

    return phi


def kinetic_energy(vel, mass):
    """K = ½ Σ m_i |v_i|²."""
    vel = np.asarray(vel, dtype=np.float64)
    return 0.5 * float(np.sum(mass * np.einsum("id,id->i", vel, vel)))


def potential_energy(pos, mass, eps, block_size=None):
    """U = ½ Σ m_i Φ_i (cada par se cuenta una vez)."""
    return 0.5 * float(np.dot(mass, potentials(pos, mass, eps, block_size)))


def total_momentum(vel, mass):
    """P = Σ m_i v_i. Devuelve un arreglo (3,)."""
    return np.sum(mass[:, np.newaxis] * np.asarray(vel, dtype=np.float64), axis=0)


def main():
    parser = argparse.ArgumentParser(description="Suma directa O(N²) de referencia.")
    parser.add_argument("--input", required=True, help="archivo de partículas (N × 7)")
    parser.add_argument("--eps", type=float, default=0.01, help="suavizado eps (por defecto 0.01)")
    parser.add_argument("--out", default=None, help="archivo para las aceleraciones (ax ay az)")
    args = parser.parse_args()

    pos, vel, mass = read_particles(args.input)
    acc = accelerations(pos, mass, args.eps)

    kin = kinetic_energy(vel, mass)
    pot = potential_energy(pos, mass, args.eps)
    net_force = np.sum(mass[:, np.newaxis] * acc, axis=0)
    scale = np.sum(mass * np.linalg.norm(acc, axis=1))

    print(f"N = {len(mass)}, eps = {args.eps}")
    print(f"K = {kin:.17g}")
    print(f"U = {pot:.17g}")
    print(f"E = {kin + pot:.17g}")
    if scale > 0:
        # Solo ASCII: la consola de Windows (cp1252) no puede imprimir 'Σ'.
        ratio = np.linalg.norm(net_force) / scale
        print(f"|sum m*a| / sum m*|a| = {ratio:.3e}  (tercera ley)")

    if args.out:
        write_vectors(args.out, acc)
        print(f"aceleraciones escritas en {args.out}")


if __name__ == "__main__":
    main()
