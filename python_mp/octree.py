"""Construcción del octree en arreglos planos (SPEC.md §4, DECISIONS.md CORE-1).

Cada nodo se identifica por un índice entero y sus datos viven en arreglos
paralelos (uno por campo), no en objetos enlazados. Así el árbol se puede
copiar a memoria compartida o a la GPU sin cambiar su forma.

Campos por nodo:
    center[k]       centro geométrico del cubo (3,)
    size[k]         lado del cubo
    mass[k]         masa total de las partículas del nodo
    com[k]          centro de masa (3,)
    start[k], end[k]  rango [start, end) dentro de `order`
    first_child[k]  índice del primer hijo (-1 si es hoja)
    n_children[k]   número de hijos no vacíos (0 si es hoja); son contiguos
    depth[k]        profundidad (la raíz tiene 0)

Permutación de partículas:
    order[p]  índice original de la partícula que ocupa la posición p.
              Las partículas de un nodo son order[start:end], y los hijos
              dividen ese rango en trozos contiguos.
    rank[i]   posición de la partícula i dentro de `order` (inversa de order).
              Sirve para saber en O(1) si un nodo contiene a la partícula i:
              start <= rank[i] < end.

Reglas (SPEC.md §4):
- Cubo raíz: centro = centro de la caja envolvente; lado = mayor extensión
  × (1 + ROOT_MARGIN).
- Octante: oct = (bx << 2) | (by << 1) | bz, con b = 1 si la coordenada es
  >= que la del centro de la celda.
- Una hoja tiene como máximo 1 partícula, salvo a profundidad MAX_DEPTH,
  donde se admiten varias (partículas coincidentes o casi coincidentes).
"""

from dataclasses import dataclass

import numpy as np

MAX_DEPTH = 21        # límite de Morton con 21 bits por eje (D7)
ROOT_MARGIN = 1e-6    # margen relativo del cubo raíz (D7)


@dataclass
class Octree:
    center: np.ndarray
    size: np.ndarray
    mass: np.ndarray
    com: np.ndarray
    start: np.ndarray
    end: np.ndarray
    first_child: np.ndarray
    n_children: np.ndarray
    depth: np.ndarray
    order: np.ndarray
    rank: np.ndarray

    @property
    def n_nodes(self):
        return len(self.size)

    def is_leaf(self, node):
        return self.n_children[node] == 0

    def children(self, node):
        first = self.first_child[node]
        return range(first, first + self.n_children[node])


def root_cube(pos):
    """Centro y lado del cubo raíz (D6)."""
    lo = pos.min(axis=0)
    hi = pos.max(axis=0)
    center = 0.5 * (lo + hi)
    size = float((hi - lo).max()) * (1.0 + ROOT_MARGIN)
    if size == 0.0:
        # Todas las partículas en el mismo punto: cualquier lado positivo sirve.
        size = 1.0
    return center, size


def octant_of(points, center):
    """Octante (0..7) de cada punto respecto al centro de una celda."""
    bx = (points[:, 0] >= center[0]).astype(np.int64)
    by = (points[:, 1] >= center[1]).astype(np.int64)
    bz = (points[:, 2] >= center[2]).astype(np.int64)
    return (bx << 2) | (by << 1) | bz


def child_center(parent_center, parent_size, octant):
    """Centro del hijo `octant` de una celda."""
    quarter = 0.25 * parent_size
    sx = 1.0 if (octant >> 2) & 1 else -1.0
    sy = 1.0 if (octant >> 1) & 1 else -1.0
    sz = 1.0 if octant & 1 else -1.0
    return parent_center + quarter * np.array([sx, sy, sz])


class _Builder:
    """Acumula los nodos en listas y al final los convierte en un Octree."""

    def __init__(self, pos, mass):
        self.pos = pos
        self.particle_mass = mass
        self.order = np.arange(len(mass))
        self.center, self.size, self.mass, self.com = [], [], [], []
        self.start, self.end, self.depth = [], [], []
        self.first_child, self.n_children = [], []

    def add_node(self, center, size, start, end, depth):
        """Crea un nodo con su masa total y su centro de masa."""
        members = self.order[start:end]
        m = self.particle_mass[members]
        total = float(m.sum())
        com = (m[:, np.newaxis] * self.pos[members]).sum(axis=0) / total

        self.center.append(center)
        self.size.append(size)
        self.mass.append(total)
        self.com.append(com)
        self.start.append(start)
        self.end.append(end)
        self.depth.append(depth)
        self.first_child.append(-1)
        self.n_children.append(0)
        return len(self.size) - 1

    def subdivide(self, node):
        """Divide el nodo en sus octantes no vacíos y repite en cada hijo."""
        start, end, depth = self.start[node], self.end[node], self.depth[node]
        if end - start <= 1 or depth == MAX_DEPTH:
            return  # hoja

        # Reordenar las partículas del nodo por octante (orden estable).
        members = self.order[start:end]
        octants = octant_of(self.pos[members], self.center[node])
        by_octant = np.argsort(octants, kind="stable")
        self.order[start:end] = members[by_octant]
        counts = np.bincount(octants, minlength=8)

        # Crear los hijos no vacíos de forma contigua y luego subdividirlos.
        children = []
        child_start = start
        for octant in range(8):
            count = int(counts[octant])
            if count == 0:
                continue
            center = child_center(self.center[node], self.size[node], octant)
            child = self.add_node(center, 0.5 * self.size[node],
                                  child_start, child_start + count, depth + 1)
            children.append(child)
            child_start += count

        self.first_child[node] = children[0]
        self.n_children[node] = len(children)
        for child in children:
            self.subdivide(child)

    def to_octree(self):
        rank = np.empty_like(self.order)
        rank[self.order] = np.arange(len(self.order))
        return Octree(
            center=np.array(self.center, dtype=np.float64),
            size=np.array(self.size, dtype=np.float64),
            mass=np.array(self.mass, dtype=np.float64),
            com=np.array(self.com, dtype=np.float64),
            start=np.array(self.start, dtype=np.int64),
            end=np.array(self.end, dtype=np.int64),
            first_child=np.array(self.first_child, dtype=np.int64),
            n_children=np.array(self.n_children, dtype=np.int64),
            depth=np.array(self.depth, dtype=np.int64),
            order=self.order,
            rank=rank,
        )


def build_octree(pos, mass):
    """Construye el octree de las partículas. Se llama en cada paso de tiempo."""
    pos = np.asarray(pos, dtype=np.float64)
    mass = np.asarray(mass, dtype=np.float64)
    if len(mass) == 0:
        raise ValueError("no hay partículas")

    builder = _Builder(pos, mass)
    center, size = root_cube(pos)
    root = builder.add_node(center, size, 0, len(mass), 0)
    builder.subdivide(root)
    return builder.to_octree()
