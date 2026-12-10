/*
 * Árbol esencial local (DECISIONS.md MPI-2). Ningún rank guarda el árbol
 * completo.
 *
 * Celda rama: la celda más grande cuyas partículas (de todos los ranks) son
 * todas de un mismo rank. Su subárbol global es idéntico al subárbol local de
 * ese rank. Las celdas por encima de las ramas forman el árbol superior; son
 * pocas, O(P log N).
 *
 * Lo que tiene cada rank r para calcular sus fuerzas:
 *   - el árbol superior, que arma a partir de la lista de ramas de todos
 *     (nivel y prefijo de Morton; MPI_Allgatherv);
 *   - sus propias ramas, con el subárbol local completo;
 *   - de cada rama ajena, solo la parte que sus partículas pueden abrir.
 *     El dueño q la recorre frente a las cajas envolventes de las partículas
 *     de r (una por grupo de ramas): si la celda se acepta para cualquier
 *     punto de esas cajas (s < θ·d_min), envía solo masa y centro de masa,
 *     sin hijos; si no, la abre. De las hojas envía las partículas. Todo en
 *     un MPI_Alltoallv.
 *
 * La forma y los valores de cada celda son los del árbol global, y el
 * recorrido es el de c/core/force.c, así que las fuerzas coinciden con la
 * versión serial con cualquier número de procesos.
 */
#ifndef LET_H
#define LET_H

#include <mpi.h>

#include "../core/morton.h"
#include "../core/octree.h"
#include "../core/particles.h"
#include "timer.h"

typedef struct {
    int n_nodes, node_cap;
    double *comx, *comy, *comz, *mass, *size;
    int *first_child, *n_children;
    int *leaf_start, *leaf_count;  /* partículas de la hoja en el búfer px.. */
    int *loc_lo, *loc_hi;          /* posiciones (orden Morton local) de las
                                      partículas propias que contiene: regla
                                      de la celda propia (D5) */
    unsigned char *pruned;         /* celda ajena aceptada por todas las
                                      partículas de este rank: sin hijos */

    int n_part, part_cap;
    double *px, *py, *pz, *pm;
    int *pidx;                     /* índice local, o -1 si es ajena */
} LetTree;

typedef struct {
    long long bytes;   /* enviados a otros ranks (ramas + árbol esencial) */
    int branches;      /* ramas de este rank */
    int branches_all;  /* ramas de todos (= hojas del árbol superior) */
    int let_nodes;     /* nodos del árbol que recorre este rank */
} LetStats;

void let_free(LetTree *L);

/* Arma el árbol esencial de este rank (colectiva). `local` es el árbol de
 * las partículas locales dentro del cubo global; si p->n == 0 no se usa. */
LetStats let_build(LetTree *L, const Octree *local, const Particles *p, RootCube cube,
                   double theta, PhaseTimer *timer, MPI_Comm comm);

/* Aceleraciones de las partículas locales y número de interacciones. */
void let_accelerations(const LetTree *L, const Octree *local, const Particles *p,
                       double eps, double theta,
                       double *ax, double *ay, double *az, int *interactions);

#endif
