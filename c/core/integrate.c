#include "integrate.h"

#include <math.h>

#define G 1.0

/* En kick y drift cada iteración actualiza solo la partícula i. */
void kick(Particles *p, const double *ax, const double *ay, const double *az, double h)
{
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < p->n; i++) {
        p->vx[i] += ax[i] * h;
        p->vy[i] += ay[i] * h;
        p->vz[i] += az[i] * h;
    }
}

void drift(Particles *p, double dt)
{
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < p->n; i++) {
        p->x[i] += p->vx[i] * dt;
        p->y[i] += p->vy[i] * dt;
        p->z[i] += p->vz[i] * dt;
    }
}

Energy energy(const Particles *p, double eps)
{
    const double eps2 = eps * eps;
    double K = 0.0, U = 0.0, px = 0.0, py = 0.0, pz = 0.0;

    /* Las sumas compartidas se acumulan con reduction: cada hilo suma en una
     * copia privada y OpenMP las combina al final. */
    #pragma omp parallel for reduction(+ : K, px, py, pz) schedule(static)
    for (int i = 0; i < p->n; i++) {
        double v2 = p->vx[i] * p->vx[i] + p->vy[i] * p->vy[i] + p->vz[i] * p->vz[i];
        K += 0.5 * p->m[i] * v2;
        px += p->m[i] * p->vx[i];
        py += p->m[i] * p->vy[i];
        pz += p->m[i] * p->vz[i];
    }

    /* U = −G Σ_{i<j} m_i m_j / sqrt(r² + ε²). Triangular: dynamic reparte mejor. */
    #pragma omp parallel for reduction(+ : U) schedule(dynamic, 64)
    for (int i = 0; i < p->n; i++) {
        double ui = 0.0;
        for (int j = i + 1; j < p->n; j++) {
            double dx = p->x[j] - p->x[i], dy = p->y[j] - p->y[i], dz = p->z[j] - p->z[i];
            ui += p->m[j] / sqrt(dx * dx + dy * dy + dz * dz + eps2);
        }
        U -= G * p->m[i] * ui;
    }

    Energy e = {K, U, K + U, px, py, pz};
    return e;
}
