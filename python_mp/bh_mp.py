"""Barnes–Hut con multiprocessing: fuerzas en paralelo con un Pool persistente.

Misma fórmula, θ, ε y recorrido que la versión serial: cada worker ejecuta
`bh_serial.accelerations_for` sobre su trozo de partículas, con el árbol
completo. El resultado es idéntico bit a bit al serial.

La dificultad es cómo llega el árbol (que se reconstruye en cada paso) a los
workers. Se implementan las tres opciones del enunciado (DECISIONS.md PY-1):

    "shared"   El padre construye el árbol y copia sus arreglos planos a
               memoria compartida (multiprocessing.shared_memory). Los workers
               los leen sin copiarlos. Construcción: 1 vez, en serie.
    "rebuild"  Cada worker reconstruye el árbol completo a partir de las
               posiciones (que están en memoria compartida). No se transfiere
               el árbol, pero la construcción se repite en cada worker.
    "pickle"   El padre construye el árbol y lo envía a cada worker como
               argumento de la tarea (comunicación explícita: pickle + tubería).

En las tres, posiciones y masas viven en memoria compartida: el padre escribe
las posiciones nuevas antes de cada evaluación y los workers las leen.

Reparto del trabajo: cada worker recibe un trozo contiguo de índices de
partículas con el mismo costo total, medido como el número de interacciones
de cada partícula en la evaluación anterior (costzones, DECISIONS.md OMP-2).
En la primera evaluación todas cuentan igual.

Uso:
    with ParallelForces(mass, eps, theta, workers=4, strategy="shared") as forces:
        acc = forces(pos)          # misma interfaz que la función accel del integrador
"""

import multiprocessing as mp
import time
from multiprocessing import shared_memory

import numpy as np

from python_mp.bh_serial import accelerations_for
from python_mp.octree import Octree, build_octree

STRATEGIES = ("shared", "rebuild", "pickle")


# ---------------------------------------------------------------------------
# Memoria compartida
# ---------------------------------------------------------------------------

def _create_block(shape, dtype):
    """Crea un bloque de memoria compartida y devuelve (bloque, vista numpy)."""
    nbytes = max(1, int(np.prod(shape)) * np.dtype(dtype).itemsize)
    block = shared_memory.SharedMemory(create=True, size=nbytes)
    return block, np.ndarray(shape, dtype=dtype, buffer=block.buf)


def _attach_block(name, shape, dtype):
    """Abre desde un worker un bloque creado por el padre.

    track=False: el padre es el dueño del bloque y quien lo libera; el worker
    solo lo usa.
    """
    block = shared_memory.SharedMemory(name=name, track=False)
    return block, np.ndarray(shape, dtype=dtype, buffer=block.buf)


class SharedTree:
    """Arreglos planos del árbol en memoria compartida (estrategia "shared").

    Solo se guardan los campos que usa el recorrido:
        floats (cap, 5):  com_x, com_y, com_z, mass, size
        ints   (cap, 4):  start, end, first_child, n_children
        perm   (2, N):    order, rank
    El número de nodos cambia en cada paso; si no cabe, se crean bloques más
    grandes (el doble de lo necesario) y se liberan los anteriores.
    """

    def __init__(self, n_particles):
        self.n = n_particles
        self.capacity = 0
        self.blocks = []
        self.perm_block, self.perm = _create_block((2, n_particles), np.int64)

    def _ensure_capacity(self, n_nodes):
        if n_nodes <= self.capacity:
            return
        self._release_node_blocks()
        self.capacity = 2 * n_nodes
        self.float_block, self.floats = _create_block((self.capacity, 5), np.float64)
        self.int_block, self.ints = _create_block((self.capacity, 4), np.int64)
        self.blocks = [self.float_block, self.int_block]

    def store(self, tree):
        """Copia el árbol a memoria compartida. Devuelve lo que necesita el worker."""
        n_nodes = tree.n_nodes
        self._ensure_capacity(n_nodes)
        self.floats[:n_nodes, 0:3] = tree.com
        self.floats[:n_nodes, 3] = tree.mass
        self.floats[:n_nodes, 4] = tree.size
        self.ints[:n_nodes, 0] = tree.start
        self.ints[:n_nodes, 1] = tree.end
        self.ints[:n_nodes, 2] = tree.first_child
        self.ints[:n_nodes, 3] = tree.n_children
        self.perm[0] = tree.order
        self.perm[1] = tree.rank
        return (self.float_block.name, self.int_block.name, self.capacity, n_nodes)

    def _release_node_blocks(self):
        for block in self.blocks:
            block.close()
            block.unlink()
        self.blocks = []

    def close(self):
        self._release_node_blocks()
        self.perm_block.close()
        self.perm_block.unlink()


# ---------------------------------------------------------------------------
# Lado del worker (funciones de módulo: con "spawn" deben poder importarse)
# ---------------------------------------------------------------------------

_worker = {}


def _init_worker(pos_name, mass_name, perm_name, n, eps, theta):
    """Se ejecuta una vez al arrancar cada worker."""
    _worker["pos_block"], _worker["pos"] = _attach_block(pos_name, (n, 3), np.float64)
    _worker["mass_block"], _worker["mass"] = _attach_block(mass_name, (n,), np.float64)
    if perm_name is not None:
        _worker["perm_block"], _worker["perm"] = _attach_block(perm_name, (2, n), np.int64)
    _worker["eps"] = eps
    _worker["theta"] = theta
    _worker["tree_blocks"] = (None, None, None)


def _shared_tree_view(float_name, int_name, capacity, n_nodes):
    """Octree cuyos arreglos son vistas de la memoria compartida (sin copias)."""
    cached_names, float_block, int_block = _worker["tree_blocks"]
    if cached_names != (float_name, int_name):
        # El padre creó bloques nuevos (el árbol creció): abrir los nuevos.
        if float_block is not None:
            float_block.close()
            int_block.close()
        float_block, _ = _attach_block(float_name, (capacity, 5), np.float64)
        int_block, _ = _attach_block(int_name, (capacity, 4), np.int64)
        _worker["tree_blocks"] = ((float_name, int_name), float_block, int_block)

    floats = np.ndarray((capacity, 5), dtype=np.float64, buffer=float_block.buf)[:n_nodes]
    ints = np.ndarray((capacity, 4), dtype=np.int64, buffer=int_block.buf)[:n_nodes]
    perm = _worker["perm"]
    return Octree(center=None, size=floats[:, 4], mass=floats[:, 3], com=floats[:, 0:3],
                  start=ints[:, 0], end=ints[:, 1], first_child=ints[:, 2],
                  n_children=ints[:, 3], depth=None, order=perm[0], rank=perm[1])


def _worker_task(task):
    """Calcula las aceleraciones de un trozo de partículas.

    task = (strategy, targets, tree_info). tree_info depende de la estrategia:
    nombres de los bloques ("shared"), el Octree completo ("pickle") o None
    ("rebuild").
    """
    strategy, targets, tree_info = task
    pos, mass = _worker["pos"], _worker["mass"]

    t0 = time.perf_counter()
    if strategy == "shared":
        tree = _shared_tree_view(*tree_info)
    elif strategy == "pickle":
        tree = tree_info
    else:  # "rebuild"
        tree = build_octree(pos, mass)
    t1 = time.perf_counter()
    acc, interactions = accelerations_for(targets, pos, mass, tree,
                                          _worker["eps"], _worker["theta"])
    t2 = time.perf_counter()
    return acc, interactions, t1 - t0, t2 - t1


# ---------------------------------------------------------------------------
# Lado del padre
# ---------------------------------------------------------------------------

def split_by_cost(costs, n_chunks):
    """Divide los índices 0..N-1 en n_chunks trozos contiguos de costo parecido.

    Corta la suma acumulada del costo en n_chunks partes iguales. Con todos los
    costos iguales es el reparto por bloques de tamaño N / n_chunks.
    """
    costs = np.asarray(costs, dtype=np.float64)
    cumulative = np.cumsum(costs)
    targets = cumulative[-1] * np.arange(1, n_chunks) / n_chunks
    cuts = np.searchsorted(cumulative, targets, side="left") + 1
    bounds = np.concatenate([[0], cuts, [len(costs)]])
    return [np.arange(bounds[k], bounds[k + 1]) for k in range(n_chunks)]


class ParallelForces:
    """Función pos -> acc que reparte el recorrido entre `workers` procesos.

    Se usa como gestor de contexto para que el Pool y la memoria compartida se
    liberen siempre. Después de cada llamada, `last_timing` tiene el desglose:
        build      construcción del árbol en el padre (0 en "rebuild")
        share      copia del árbol a memoria compartida (solo "shared")
        map        tiempo de pared del reparto (envío, cálculo y recogida)
        w_build    construcción o apertura del árbol en el worker más lento
        w_force    recorrido en el worker más lento
        w_total    w_build + w_force del worker más lento
        w_slow_build, w_slow_force
                   w_build y w_force de ese mismo worker (suman w_total)
        imbalance  w_force máximo / medio entre workers (1 = perfecto)
    """

    def __init__(self, mass, eps, theta, workers=1, strategy="shared"):
        if strategy not in STRATEGIES:
            raise ValueError(f"estrategia desconocida: {strategy}; opciones: {STRATEGIES}")
        if workers < 1:
            raise ValueError(f"workers debe ser >= 1 y es {workers}")
        if theta < 0:
            raise ValueError(f"theta debe ser >= 0 y es {theta}")

        mass = np.asarray(mass, dtype=np.float64)
        self.n = len(mass)
        self.eps, self.theta = eps, theta
        self.workers, self.strategy = workers, strategy
        self.costs = np.ones(self.n)
        self.last_interactions = None
        self.last_timing = {}

        self._pos_block, self._pos = _create_block((self.n, 3), np.float64)
        self._mass_block, self._mass = _create_block((self.n,), np.float64)
        self._mass[:] = mass
        self._tree = SharedTree(self.n) if strategy == "shared" else None

        perm_name = self._tree.perm_block.name if self._tree else None
        context = mp.get_context("spawn")  # igual en Windows y Linux
        self._pool = context.Pool(
            processes=workers, initializer=_init_worker,
            initargs=(self._pos_block.name, self._mass_block.name, perm_name,
                      self.n, eps, theta),
        )

    def __call__(self, pos):
        timing = {"build": 0.0, "share": 0.0}
        self._pos[:] = pos

        tree_info = None
        if self.strategy in ("shared", "pickle"):
            t0 = time.perf_counter()
            tree = build_octree(self._pos, self._mass)
            timing["build"] = time.perf_counter() - t0
            if self.strategy == "shared":
                t0 = time.perf_counter()
                tree_info = self._tree.store(tree)
                timing["share"] = time.perf_counter() - t0
            else:
                tree_info = tree

        chunks = [c for c in split_by_cost(self.costs, self.workers) if len(c) > 0]
        tasks = [(self.strategy, chunk, tree_info) for chunk in chunks]

        t0 = time.perf_counter()
        results = self._pool.map(_worker_task, tasks)
        timing["map"] = time.perf_counter() - t0

        acc = np.empty((self.n, 3))
        interactions = np.empty(self.n, dtype=np.int64)
        for chunk, (acc_chunk, inter_chunk, _, _) in zip(chunks, results):
            acc[chunk] = acc_chunk
            interactions[chunk] = inter_chunk

        w_build = [r[2] for r in results]
        w_force = [r[3] for r in results]
        timing["w_build"] = max(w_build)
        timing["w_force"] = max(w_force)
        # Worker más lento en total: build y force máximos pueden ser de workers distintos.
        slowest = max(range(len(results)), key=lambda k: w_build[k] + w_force[k])
        timing["w_total"] = w_build[slowest] + w_force[slowest]
        timing["w_slow_build"] = w_build[slowest]
        timing["w_slow_force"] = w_force[slowest]
        timing["imbalance"] = max(w_force) / (sum(w_force) / len(w_force)) if sum(w_force) > 0 else 1.0
        self.last_timing = timing

        # Costo para repartir la próxima evaluación (+1: ninguna partícula cuesta 0).
        self.last_interactions = interactions
        self.costs = interactions + 1.0
        return acc

    def close(self):
        if self._pool is not None:
            self._pool.close()
            self._pool.join()
            self._pool = None
        if self._tree is not None:
            self._tree.close()
            self._tree = None
        for block in (self._pos_block, self._mass_block):
            block.close()
            block.unlink()
        self._pos_block = self._mass_block = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
