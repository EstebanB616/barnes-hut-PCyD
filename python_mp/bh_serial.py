"""Barnes–Hut serial: recorrido del octree para calcular aceleraciones (SPEC.md §3–§4).

Para cada partícula objetivo i se recorre el árbol desde la raíz con una pila
explícita (sin recursión, igual que harán las versiones en C y CUDA):

1. Hoja: se suma de forma directa cada partícula de la hoja, salvo la propia i.
2. Celda que contiene a i (celda propia): se abre siempre (D5). Si se aceptara,
   su centro de masa incluiría a la propia i y la trataría como fuente externa.
3. Otra celda: se acepta como una sola partícula en su centro de masa si
   s / d < θ, con s = lado de la celda y d = distancia de i a su centro de masa
   (D4). Se evalúa como s < θ·d para no dividir cuando d = 0.
   Si no se acepta, se apilan sus hijos.

Con θ = 0 nunca se acepta una celda y el resultado es la suma directa.

Uso:
    python -m python_mp.bh_serial --input data/uniform_2000.txt --theta 0.5 --out data/bh_acc.txt
"""

import argparse
import math
import time

import numpy as np

from python_mp.octree import build_octree
from tools.particles_io import read_particles, write_vectors

G = 1.0


def accelerations(pos, mass, eps, theta, tree=None, open_own_cell=True):
    """Aceleraciones por Barnes–Hut.

    Devuelve (acc, interactions):
        acc           arreglo (N, 3), en el orden original de las partículas
        interactions  arreglo (N,) con cuántas interacciones (partícula o celda)
                      sumó cada partícula; es el costo que usará el balanceo.

    open_own_cell=False desactiva la regla de la celda propia. Solo existe para
    mostrar en pruebas por qué hace falta; no se usa en simulaciones.
    """
    pos = np.asarray(pos, dtype=np.float64)
    mass = np.asarray(mass, dtype=np.float64)
    if theta < 0:
        raise ValueError(f"theta debe ser >= 0 y es {theta}")
    if tree is None:
        tree = build_octree(pos, mass)
    return accelerations_for(range(len(mass)), pos, mass, tree, eps, theta, open_own_cell)


def accelerations_for(targets, pos, mass, tree, eps, theta, open_own_cell=True):
    """Aceleraciones solo de las partículas `targets` (índices originales).

    Es el recorrido de Barnes–Hut sin la construcción del árbol. La versión
    serial lo llama con todas las partículas; la versión con multiprocessing,
    con el trozo que le toca a cada worker. El árbol debe contener a todas
    las partículas, no solo a las de `targets`.

    Devuelve (acc, interactions) con una fila por elemento de `targets`.
    """
    # Listas de Python: en un bucle escalar son mucho más rápidas que numpy.
    px, py, pz = pos[:, 0].tolist(), pos[:, 1].tolist(), pos[:, 2].tolist()
    pm = mass.tolist()
    cx, cy, cz = tree.com[:, 0].tolist(), tree.com[:, 1].tolist(), tree.com[:, 2].tolist()
    cmass = tree.mass.tolist()
    csize = tree.size.tolist()
    start, end = tree.start.tolist(), tree.end.tolist()
    first_child, n_children = tree.first_child.tolist(), tree.n_children.tolist()
    order, rank = tree.order.tolist(), tree.rank.tolist()

    eps2 = eps * eps
    targets = [int(i) for i in targets]
    acc = np.zeros((len(targets), 3))
    interactions = np.zeros(len(targets), dtype=np.int64)

    for k, i in enumerate(targets):
        xi, yi, zi = px[i], py[i], pz[i]
        ri = rank[i]
        ax = ay = az = 0.0
        count = 0
        stack = [0]  # raíz

        while stack:
            node = stack.pop()

            if n_children[node] == 0:
                # Hoja: suma directa con sus partículas, excepto la propia i.
                for p in range(start[node], end[node]):
                    j = order[p]
                    if j == i:
                        continue
                    dx, dy, dz = px[j] - xi, py[j] - yi, pz[j] - zi
                    r2 = dx * dx + dy * dy + dz * dz + eps2
                    f = G * pm[j] / (r2 * math.sqrt(r2))
                    ax += f * dx
                    ay += f * dy
                    az += f * dz
                    count += 1
                continue

            contains_i = start[node] <= ri < end[node]
            if not (contains_i and open_own_cell):
                dx, dy, dz = cx[node] - xi, cy[node] - yi, cz[node] - zi
                d2 = dx * dx + dy * dy + dz * dz
                if csize[node] < theta * math.sqrt(d2):
                    # Celda lejana: una sola partícula en su centro de masa.
                    r2 = d2 + eps2
                    f = G * cmass[node] / (r2 * math.sqrt(r2))
                    ax += f * dx
                    ay += f * dy
                    az += f * dz
                    count += 1
                    continue

            # Abrir la celda: examinar sus hijos.
            first = first_child[node]
            stack.extend(range(first, first + n_children[node]))

        acc[k] = (ax, ay, az)
        interactions[k] = count

    return acc, interactions


def main():
    parser = argparse.ArgumentParser(description="Barnes–Hut serial: aceleraciones de un archivo.")
    parser.add_argument("--input", required=True, help="archivo de partículas (N × 7)")
    parser.add_argument("--theta", type=float, default=0.5, help="criterio de apertura (por defecto 0.5)")
    parser.add_argument("--eps", type=float, default=0.01, help="suavizado eps (por defecto 0.01)")
    parser.add_argument("--out", default=None, help="archivo para las aceleraciones (ax ay az)")
    args = parser.parse_args()

    pos, _, mass = read_particles(args.input)

    t0 = time.perf_counter()
    tree = build_octree(pos, mass)
    t1 = time.perf_counter()
    acc, interactions = accelerations(pos, mass, args.eps, args.theta, tree=tree)
    t2 = time.perf_counter()

    print(f"N = {len(mass)}, theta = {args.theta}, eps = {args.eps}")
    print(f"nodos = {tree.n_nodes}, profundidad max = {tree.depth.max()}")
    print(f"interacciones por particula: media {interactions.mean():.1f}, max {interactions.max()}")
    print(f"tiempo: build {t1 - t0:.3f} s, force {t2 - t1:.3f} s")

    if args.out:
        write_vectors(args.out, acc)
        print(f"aceleraciones escritas en {args.out}")


if __name__ == "__main__":
    main()
