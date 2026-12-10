/*
 * Recorrido de Barnes–Hut: aceleraciones (SPEC.md §3–§4).
 *
 * Mismas reglas que python_mp/bh_serial.py:
 *   1. hoja: suma directa con sus partículas, excepto la propia i;
 *   2. celda que contiene a i: se abre siempre (D5);
 *   3. otra celda: se acepta como una partícula en su centro de masa si
 *      size < θ·d (equivale a s/d < θ sin dividir), con d = distancia de i
 *      al centro de masa (D4).
 * La pila es explícita (sin recursión) y los hijos se apilan en el mismo
 * orden que en Python.
 */
#ifndef FORCE_H
#define FORCE_H

#include "octree.h"
#include "particles.h"

/* Reparto de las partículas entre hilos (DECISIONS.md OMP-2). */
typedef enum {
    SCHEDULE_COSTZONES,  /* trozos contiguos (orden Morton) de igual costo */
    SCHEDULE_DYNAMIC,    /* schedule(dynamic, 64) sobre el orden Morton */
    SCHEDULE_STATIC      /* schedule(static): reparto ingenuo, para comparar */
} Schedule;

typedef struct {
    double seconds;    /* tiempo de pared de la fase de fuerzas */
    double imbalance;  /* tiempo del hilo más lento / tiempo medio (1 = perfecto) */
} ForceTiming;

/* Calcula ax, ay, az (orden original) e interactions[i] = número de
 * interacciones de la partícula i. cost[i] (puede ser NULL) es el costo de
 * cada partícula para SCHEDULE_COSTZONES; normalmente, interactions del paso
 * anterior. */
void accelerations(const Octree *t, const Particles *p, double eps, double theta,
                   Schedule schedule, const int *cost,
                   double *ax, double *ay, double *az, int *interactions,
                   ForceTiming *timing);

#endif
