#include "decomp.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define KEY_END (1ULL << 63)  /* una más que la mayor clave de 63 bits */

static void *xmalloc(size_t bytes)
{
    void *ptr = malloc(bytes > 0 ? bytes : 1);
    if (!ptr) {
        fprintf(stderr, "sin memoria\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    return ptr;
}

void localset_alloc(LocalSet *s, int n)
{
    size_t d = (size_t)n * sizeof(double);
    Particles *p = &s->p;
    p->n = n;
    p->x = xmalloc(d);  p->y = xmalloc(d);  p->z = xmalloc(d);
    p->vx = xmalloc(d); p->vy = xmalloc(d); p->vz = xmalloc(d);
    p->m = xmalloc(d);
    s->id = xmalloc((size_t)n * sizeof(long long));
    s->cost = xmalloc((size_t)n * sizeof(int));
}

void localset_free(LocalSet *s)
{
    particles_free(&s->p);
    free(s->id);
    free(s->cost);
    s->id = NULL;
    s->cost = NULL;
}

void pack_particle(const LocalSet *s, int i, double *b)
{
    const Particles *p = &s->p;
    b[0] = p->x[i];  b[1] = p->y[i];  b[2] = p->z[i];
    b[3] = p->vx[i]; b[4] = p->vy[i]; b[5] = p->vz[i];
    b[6] = p->m[i];
    b[7] = (double)s->id[i];    /* exacto hasta 2^53 */
    b[8] = (double)s->cost[i];
}

void unpack_particle(LocalSet *s, int i, const double *b)
{
    Particles *p = &s->p;
    p->x[i] = b[0];  p->y[i] = b[1];  p->z[i] = b[2];
    p->vx[i] = b[3]; p->vy[i] = b[4]; p->vz[i] = b[5];
    p->m[i] = b[6];
    s->id[i] = (long long)b[7];
    s->cost[i] = (int)b[8];
}

void keywork_free(KeyWork *w)
{
    free(w->keys);
    free(w->sorted);
    free(w->order);
    memset(w, 0, sizeof(*w));
}

RootCube global_root_cube(const Particles *p, MPI_Comm comm)
{
    /* Mínimos y máximos en una sola reducción: max(x) = −min(−x). */
    double local[6] = {INFINITY, INFINITY, INFINITY, INFINITY, INFINITY, INFINITY};
    for (int i = 0; i < p->n; i++) {
        local[0] = fmin(local[0], p->x[i]);  local[3] = fmin(local[3], -p->x[i]);
        local[1] = fmin(local[1], p->y[i]);  local[4] = fmin(local[4], -p->y[i]);
        local[2] = fmin(local[2], p->z[i]);  local[5] = fmin(local[5], -p->z[i]);
    }
    double g[6];
    MPI_Allreduce(local, g, 6, MPI_DOUBLE, MPI_MIN, comm);
    double xmin = g[0], ymin = g[1], zmin = g[2];
    double xmax = -g[3], ymax = -g[4], zmax = -g[5];

    /* Mismas fórmulas que root_cube() (c/core/morton.c). */
    RootCube c;
    c.cx = 0.5 * (xmin + xmax);
    c.cy = 0.5 * (ymin + ymax);
    c.cz = 0.5 * (zmin + zmax);
    double extent = fmax(xmax - xmin, fmax(ymax - ymin, zmax - zmin));
    c.size = extent * (1.0 + ROOT_MARGIN);
    if (c.size == 0.0)
        c.size = 1.0;
    return c;
}

void sort_local(const LocalSet *s, RootCube cube, KeyWork *w)
{
    int n = s->p.n;
    if (n > w->capacity) {
        keywork_free(w);
        w->capacity = n + n / 4;
        w->keys = xmalloc((size_t)w->capacity * sizeof(uint64_t));
        w->sorted = xmalloc((size_t)w->capacity * sizeof(uint64_t));
        w->order = xmalloc((size_t)w->capacity * sizeof(int));
    }
    if (n == 0)
        return;
    morton_keys(&s->p, cube, w->keys);
    sort_by_key(n, w->keys, w->order, w->sorted);
}

/* Número de claves ordenadas menores que key. */
static int count_below(const uint64_t *sorted, int n, uint64_t key)
{
    int lo = 0, hi = n;
    while (lo < hi) {
        int mid = lo + (hi - lo) / 2;
        if (sorted[mid] < key)
            lo = mid + 1;
        else
            hi = mid;
    }
    return lo;
}

void find_splitters(const LocalSet *s, const KeyWork *w, int use_cost, uint64_t *split, MPI_Comm comm)
{
    int P;
    MPI_Comm_size(comm, &P);
    int n = s->p.n;

    /* prefix[k] = peso de las k primeras partículas en orden de clave. */
    long long *prefix = xmalloc((size_t)(n + 1) * sizeof(long long));
    prefix[0] = 0;
    for (int k = 0; k < n; k++)
        prefix[k + 1] = prefix[k] + (use_cost ? (long long)s->cost[w->order[k]] + 1 : 1);

    long long total;
    MPI_Allreduce(&prefix[n], &total, 1, MPI_LONG_LONG, MPI_SUM, comm);

    split[0] = 0;
    split[P] = KEY_END;
    int m = P - 1;  /* cortes interiores */
    if (m > 0) {
        uint64_t *lo = xmalloc((size_t)m * sizeof(uint64_t));
        uint64_t *hi = xmalloc((size_t)m * sizeof(uint64_t));
        uint64_t *mid = xmalloc((size_t)m * sizeof(uint64_t));
        long long *target = xmalloc((size_t)m * sizeof(long long));
        long long *below_local = xmalloc((size_t)m * sizeof(long long));
        long long *below = xmalloc((size_t)m * sizeof(long long));
        for (int j = 0; j < m; j++) {
            lo[j] = 0;
            hi[j] = KEY_END;
            target[j] = total * (j + 1) / P;
        }
        /* Corte j = la menor clave c con peso(claves < c) >= target[j].
         * El intervalo [0, 2^63] se reduce a la mitad en cada iteración: 64
         * bastan. El número de iteraciones es fijo y lo, hi dependen solo de
         * sumas enteras que reciben todos por igual, así que todos los ranks
         * hacen las mismas llamadas (sin riesgo de bloqueo). */
        for (int it = 0; it < 64; it++) {
            for (int j = 0; j < m; j++) {
                mid[j] = lo[j] + (hi[j] - lo[j]) / 2;
                below_local[j] = prefix[count_below(w->sorted, n, mid[j])];
            }
            MPI_Allreduce(below_local, below, m, MPI_LONG_LONG, MPI_SUM, comm);
            for (int j = 0; j < m; j++) {
                if (lo[j] == hi[j])
                    continue;
                if (below[j] >= target[j])
                    hi[j] = mid[j];
                else
                    lo[j] = mid[j] + 1;
            }
        }
        for (int j = 0; j < m; j++)
            split[j + 1] = lo[j];
        free(lo); free(hi); free(mid); free(target); free(below_local); free(below);
    }
    free(prefix);
}

long long migrate(LocalSet *s, const KeyWork *w, const uint64_t *split, MPI_Comm comm)
{
    int P, me;
    MPI_Comm_size(comm, &P);
    MPI_Comm_rank(comm, &me);
    int n = s->p.n;

    int *scount = calloc((size_t)P, sizeof(int)), *sdispl = xmalloc((size_t)P * sizeof(int));
    int *rcount = xmalloc((size_t)P * sizeof(int)), *rdispl = xmalloc((size_t)P * sizeof(int));

    /* En orden de clave, el destino solo puede crecer: los bloques por rank
     * quedan contiguos en el búfer. */
    double *sbuf = xmalloc((size_t)n * FIELDS * sizeof(double));
    int dest = 0;
    for (int k = 0; k < n; k++) {
        while (dest < P - 1 && w->sorted[k] >= split[dest + 1])
            dest++;
        pack_particle(s, w->order[k], sbuf + (size_t)k * FIELDS);
        scount[dest] += FIELDS;
    }

    MPI_Alltoall(scount, 1, MPI_INT, rcount, 1, MPI_INT, comm);
    int stotal = 0, rtotal = 0;
    for (int r = 0; r < P; r++) {
        sdispl[r] = stotal;
        stotal += scount[r];
        rdispl[r] = rtotal;
        rtotal += rcount[r];
    }
    double *rbuf = xmalloc((size_t)rtotal * sizeof(double));
    MPI_Alltoallv(sbuf, scount, sdispl, MPI_DOUBLE, rbuf, rcount, rdispl, MPI_DOUBLE, comm);

    long long bytes = 0;
    for (int r = 0; r < P; r++)
        if (r != me)
            bytes += (long long)scount[r] * (long long)sizeof(double);

    localset_free(s);
    int new_n = rtotal / FIELDS;
    localset_alloc(s, new_n);
    for (int i = 0; i < new_n; i++)
        unpack_particle(s, i, rbuf + (size_t)i * FIELDS);

    free(sbuf); free(rbuf);
    free(scount); free(sdispl); free(rcount); free(rdispl);
    return bytes;
}
