/*
 * Piezas del leapfrog KDK (SPEC.md §5) y energía (SPEC.md §1, §3).
 *
 *   kick:   v += a · h        (h = dt/2)
 *   drift:  x += v · dt
 *
 * El bucle completo está en el programa principal, para que el orden de
 * kick, drift, fuerza y kick se lea en un solo sitio.
 */
#ifndef INTEGRATE_H
#define INTEGRATE_H

#include "particles.h"

typedef struct {
    double K, U, E;
    double px, py, pz;
} Energy;

void kick(Particles *p, const double *ax, const double *ay, const double *az, double h);
void drift(Particles *p, double dt);

/* K, U (suma directa O(N²), sin el término i = j), E y momento total. */
Energy energy(const Particles *p, double eps);

#endif
