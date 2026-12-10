#include "force.h"

#include <math.h>
#include <omp.h>
#include <stdlib.h>

#define G 1.0
/* Profundidad máxima de la pila: a lo sumo 7 hermanos pendientes por nivel
 * más los 8 hijos del último nodo abierto. */
#define STACK_SIZE (8 * (MAX_DEPTH + 1))

/* Aceleración de la partícula i. Solo lee el árbol y las partículas; escribe
 * en sus propias variables de salida. */
static void accelerate_one(const Octree *t, const Particles *p, int i,
                           double eps2, double theta,
                           double *ax_out, double *ay_out, double *az_out, int *count_out)
{
    const double xi = p->x[i], yi = p->y[i], zi = p->z[i];
    const int ri = t->rank[i];
    double ax = 0.0, ay = 0.0, az = 0.0;
    int count = 0;

    int stack[STACK_SIZE];
    int top = 0;
    stack[top++] = 0;  /* raíz */

    while (top > 0) {
        int node = stack[--top];

        if (t->n_children[node] == 0) {
            /* Hoja: suma directa con sus partículas, excepto la propia i. */
            for (int q = t->start[node]; q < t->end[node]; q++) {
                int j = t->order[q];
                if (j == i)
                    continue;
                double dx = p->x[j] - xi, dy = p->y[j] - yi, dz = p->z[j] - zi;
                double r2 = dx * dx + dy * dy + dz * dz + eps2;
                double f = G * p->m[j] / (r2 * sqrt(r2));
                ax += f * dx;
                ay += f * dy;
                az += f * dz;
                count++;
            }
            continue;
        }

        int contains_i = t->start[node] <= ri && ri < t->end[node];
        if (!contains_i) {
            double dx = t->comx[node] - xi, dy = t->comy[node] - yi, dz = t->comz[node] - zi;
            double d2 = dx * dx + dy * dy + dz * dz;
            if (t->size[node] < theta * sqrt(d2)) {
                /* Celda lejana: una sola partícula en su centro de masa. */
                double r2 = d2 + eps2;
                double f = G * t->mass[node] / (r2 * sqrt(r2));
                ax += f * dx;
                ay += f * dy;
                az += f * dz;
                count++;
                continue;
            }
        }

        /* Abrir la celda: apilar sus hijos (mismo orden que en Python). */
        int first = t->first_child[node];
        for (int c = first; c < first + t->n_children[node]; c++)
            stack[top++] = c;
    }

    *ax_out = ax;
    *ay_out = ay;
    *az_out = az;
    *count_out = count;
}

/* Costzones: bounds[k]..bounds[k+1] es el trozo del hilo k, en posiciones
 * del orden de Morton, de modo que todos los trozos sumen el mismo costo. */
static void costzone_bounds(const Octree *t, const int *cost, int n_threads, int *bounds)
{
    int n = t->n;
    double total = 0.0;
    for (int q = 0; q < n; q++)
        total += cost ? (double)cost[t->order[q]] + 1.0 : 1.0;

    bounds[0] = 0;
    double cumulative = 0.0;
    int q = 0;
    for (int k = 1; k < n_threads; k++) {
        double target = total * k / n_threads;
        while (q < n && cumulative < target) {
            cumulative += cost ? (double)cost[t->order[q]] + 1.0 : 1.0;
            q++;
        }
        bounds[k] = q;
    }
    bounds[n_threads] = n;
}

void accelerations(const Octree *t, const Particles *p, double eps, double theta,
                   Schedule schedule, const int *cost,
                   double *ax, double *ay, double *az, int *interactions,
                   ForceTiming *timing)
{
    const double eps2 = eps * eps;
    const int n = p->n;
    int *bounds = NULL;
    double *thread_seconds = NULL;
    int n_threads = 1;

    double t0 = omp_get_wtime();
    #pragma omp parallel
    {
        #pragma omp single
        {
            n_threads = omp_get_num_threads();
            thread_seconds = calloc((size_t)n_threads, sizeof(double));
            bounds = malloc((size_t)(n_threads + 1) * sizeof(int));
            if (schedule == SCHEDULE_COSTZONES)
                costzone_bounds(t, cost, n_threads, bounds);
        }  /* barrera implícita: todos ven bounds ya calculado */

        int tid = omp_get_thread_num();
        double start = omp_get_wtime();

        /* En los tres casos cada posición q la procesa un solo hilo, y la
         * partícula i = order[q] es distinta para cada q (order es una
         * permutación): cada hilo escribe solo en ax/ay/az/interactions[i]
         * de sus propias partículas. */
        if (schedule == SCHEDULE_COSTZONES) {
            for (int q = bounds[tid]; q < bounds[tid + 1]; q++) {
                int i = t->order[q];
                accelerate_one(t, p, i, eps2, theta, &ax[i], &ay[i], &az[i], &interactions[i]);
            }
        } else if (schedule == SCHEDULE_DYNAMIC) {
            #pragma omp for schedule(dynamic, 64) nowait
            for (int q = 0; q < n; q++) {
                int i = t->order[q];
                accelerate_one(t, p, i, eps2, theta, &ax[i], &ay[i], &az[i], &interactions[i]);
            }
        } else {
            #pragma omp for schedule(static) nowait
            for (int q = 0; q < n; q++) {
                int i = t->order[q];
                accelerate_one(t, p, i, eps2, theta, &ax[i], &ay[i], &az[i], &interactions[i]);
            }
        }

        thread_seconds[tid] = omp_get_wtime() - start;  /* cada hilo, su casilla */
    }
    double elapsed = omp_get_wtime() - t0;

    if (timing) {
        double max = 0.0, sum = 0.0;
        for (int k = 0; k < n_threads; k++) {
            sum += thread_seconds[k];
            if (thread_seconds[k] > max)
                max = thread_seconds[k];
        }
        timing->seconds = elapsed;
        timing->imbalance = (sum > 0.0) ? max / (sum / n_threads) : 1.0;
    }
    free(bounds);
    free(thread_seconds);
}
