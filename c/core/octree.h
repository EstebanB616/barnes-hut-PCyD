/*
 * Octree en arreglos planos construido en paralelo a partir del orden de
 * Morton (SPEC.md §4, DECISIONS.md CORE-1 y OMP-1).
 *
 * Mismo árbol que python_mp/octree.py: cubo raíz de la SPEC, hojas de como
 * máximo 1 partícula salvo a profundidad MAX_DEPTH, hijos no vacíos y
 * contiguos en orden de octante.
 *
 * Campos por nodo k:
 *   comx/comy/comz[k], mass[k]  centro de masa y masa total
 *   size[k]                     lado del cubo
 *   start[k], end[k]            rango [start, end) en `order`
 *   first_child[k], n_children[k]  hijos contiguos (n_children = 0: hoja)
 *
 * Permutación:
 *   order[p]  partícula que ocupa la posición p (orden de Morton)
 *   rank[i]   posición de la partícula i; un nodo contiene a i si
 *             start <= rank[i] < end
 */
#ifndef OCTREE_H
#define OCTREE_H

#include <stdint.h>

#include "morton.h"
#include "particles.h"

#define MAX_DEPTH MORTON_BITS

typedef struct {
    int n_nodes, capacity;
    double *comx, *comy, *comz, *mass, *size;
    int *start, *end, *first_child, *n_children;

    int n;              /* partículas */
    int *order, *rank;
    uint64_t *keys;         /* claves por partícula (orden original) */
    uint64_t *sorted_keys;  /* claves en orden de Morton */
} Octree;

/* Tiempos de la construcción, en segundos. */
typedef struct {
    double bbox, sort, build;
} BuildTiming;

void octree_init(Octree *t, int n);
void octree_free(Octree *t);

/* Reconstruye el árbol para las posiciones actuales (se llama en cada paso).
 * Reutiliza la memoria de la llamada anterior si alcanza. */
void octree_build(Octree *t, const Particles *p, BuildTiming *timing);

/* Igual, pero dentro de un cubo raíz dado (MPI: el cubo global, común a
 * todos los procesos, aunque cada uno construya solo con sus partículas).
 * Requiere p->n >= 1. */
void octree_build_in_cube(Octree *t, const Particles *p, RootCube cube, BuildTiming *timing);

#endif
