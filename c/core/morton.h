/*
 * Cubo raíz, claves de Morton y ordenamiento paralelo (SPEC.md §4, D6–D7).
 *
 * Clave de Morton de 63 bits: 21 bits por eje, intercalados de modo que cada
 * grupo de 3 bits sea el octante en un nivel del árbol:
 *     octante = (bx << 2) | (by << 1) | bz
 * Los 3 bits más altos son el octante en el nivel 1 (hijos de la raíz), los
 * siguientes el del nivel 2, etc. Ordenar por clave deja juntas las
 * partículas de cada celda, a cualquier profundidad.
 */
#ifndef MORTON_H
#define MORTON_H

#include <stdint.h>

#include "particles.h"

#define MORTON_BITS 21   /* bits por eje = profundidad máxima del árbol (D7) */
#define ROOT_MARGIN 1e-6 /* margen relativo del cubo raíz (D7) */

typedef struct {
    double cx, cy, cz;  /* centro */
    double size;        /* lado */
} RootCube;

/* Centro de la caja envolvente y lado = mayor extensión × (1 + ROOT_MARGIN).
 * Si todas las partículas coinciden, el lado es 1. Reducción paralela. */
RootCube root_cube(const Particles *p);

/* keys[i] = clave de Morton de la partícula i. En paralelo. */
void morton_keys(const Particles *p, RootCube cube, uint64_t *keys);

/* Ordena las partículas por clave (desempate por índice, así el resultado no
 * depende del número de hilos). Escribe en order[k] la partícula que queda en
 * la posición k y en sorted_keys[k] su clave. Merge sort con tareas OpenMP. */
void sort_by_key(int n, const uint64_t *keys, int *order, uint64_t *sorted_keys);

#endif
