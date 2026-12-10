/*
 * Descomposición del dominio (DECISIONS.md MPI-1): curva de Morton cortada
 * por costo acumulado.
 *
 *   1. Cubo raíz global: MPI_Allreduce de mínimos y máximos. Todos los ranks
 *      usan el mismo cubo, así que las claves de Morton son globales.
 *   2. Cortes: el rank r se queda con las claves de [split[r], split[r+1]).
 *      Cada corte se busca por bisección sobre el valor de la clave; en cada
 *      iteración, un MPI_Allreduce suma (en enteros, exacto) el peso de las
 *      claves menores que el candidato. Peso de una partícula: sus
 *      interacciones en la evaluación anterior + 1 (o 1, con --balance count).
 *   3. Migración: MPI_Alltoallv con x y z vx vy vz m, índice original y costo.
 *
 * Partículas con la misma clave caen siempre en el mismo rank.
 */
#ifndef DECOMP_H
#define DECOMP_H

#include <mpi.h>
#include <stdint.h>

#include "../core/morton.h"
#include "../core/particles.h"

/* Partículas de este rank. */
typedef struct {
    Particles p;
    long long *id;  /* índice en el archivo de entrada (orden original) */
    int *cost;      /* interacciones en la última evaluación de fuerzas */
} LocalSet;

/* Claves de las partículas locales, ordenadas (espacio de trabajo). */
typedef struct {
    int capacity;
    uint64_t *keys, *sorted;
    int *order;
} KeyWork;

#define FIELDS 9  /* x y z vx vy vz m id cost: doubles por partícula al migrar */

void localset_alloc(LocalSet *s, int n);
void localset_free(LocalSet *s);
void pack_particle(const LocalSet *s, int i, double *b);
void unpack_particle(LocalSet *s, int i, const double *b);

void keywork_free(KeyWork *w);

/* Cubo raíz de todas las partículas (colectiva). Mismo resultado que
 * root_cube() sobre el conjunto completo. */
RootCube global_root_cube(const Particles *p, MPI_Comm comm);

/* Claves de Morton de las partículas locales, ordenadas. Local. */
void sort_local(const LocalSet *s, RootCube cube, KeyWork *w);

/* split[0..P]: cortes sobre la curva con igual peso por rank (colectiva). */
void find_splitters(const LocalSet *s, const KeyWork *w, int use_cost, uint64_t *split, MPI_Comm comm);

/* Envía cada partícula al rank dueño de su clave (colectiva). Devuelve los
 * bytes enviados a otros ranks. */
long long migrate(LocalSet *s, const KeyWork *w, const uint64_t *split, MPI_Comm comm);

#endif
