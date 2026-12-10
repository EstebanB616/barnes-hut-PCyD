#include "morton.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

RootCube root_cube(const Particles *p)
{
    double xmin = INFINITY, ymin = INFINITY, zmin = INFINITY;
    double xmax = -INFINITY, ymax = -INFINITY, zmax = -INFINITY;

    /* Cada hilo reduce su parte; OpenMP combina los mínimos y máximos. */
    #pragma omp parallel for reduction(min : xmin, ymin, zmin) reduction(max : xmax, ymax, zmax)
    for (int i = 0; i < p->n; i++) {
        xmin = fmin(xmin, p->x[i]); xmax = fmax(xmax, p->x[i]);
        ymin = fmin(ymin, p->y[i]); ymax = fmax(ymax, p->y[i]);
        zmin = fmin(zmin, p->z[i]); zmax = fmax(zmax, p->z[i]);
    }

    RootCube c;
    c.cx = 0.5 * (xmin + xmax);
    c.cy = 0.5 * (ymin + ymax);
    c.cz = 0.5 * (zmin + zmax);
    double extent = fmax(xmax - xmin, fmax(ymax - ymin, zmax - zmin));
    c.size = extent * (1.0 + ROOT_MARGIN);
    if (c.size == 0.0)
        c.size = 1.0;  /* todas las partículas en el mismo punto */
    return c;
}

/* Separa los 21 bits de v para que queden en las posiciones 0, 3, 6, ... */
static uint64_t spread_bits(uint64_t v)
{
    v &= 0x1fffff;
    v = (v | v << 32) & 0x1f00000000ffffULL;
    v = (v | v << 16) & 0x1f0000ff0000ffULL;
    v = (v | v << 8)  & 0x100f00f00f00f00fULL;
    v = (v | v << 4)  & 0x10c30c30c30c30c3ULL;
    v = (v | v << 2)  & 0x1249249249249249ULL;
    return v;
}

/* Coordenada entera de 0 a 2^21 − 1 dentro del cubo raíz. */
static uint64_t quantize(double x, double lower, double size)
{
    const double cells = (double)(1u << MORTON_BITS);
    double q = floor((x - lower) / size * cells);
    if (q < 0.0)
        q = 0.0;
    if (q > cells - 1.0)
        q = cells - 1.0;
    return (uint64_t)q;
}

void morton_keys(const Particles *p, RootCube c, uint64_t *keys)
{
    double half = 0.5 * c.size;
    /* Cada iteración escribe solo keys[i]: sin conflictos entre hilos. */
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < p->n; i++) {
        uint64_t ix = quantize(p->x[i], c.cx - half, c.size);
        uint64_t iy = quantize(p->y[i], c.cy - half, c.size);
        uint64_t iz = quantize(p->z[i], c.cz - half, c.size);
        keys[i] = (spread_bits(ix) << 2) | (spread_bits(iy) << 1) | spread_bits(iz);
    }
}

/* ---- Ordenamiento: merge sort con tareas --------------------------------- */

typedef struct {
    uint64_t key;
    int index;
} KeyIndex;

static int less(KeyIndex a, KeyIndex b)
{
    return a.key < b.key || (a.key == b.key && a.index < b.index);
}

static int compare(const void *pa, const void *pb)
{
    KeyIndex a = *(const KeyIndex *)pa, b = *(const KeyIndex *)pb;
    return less(a, b) ? -1 : (less(b, a) ? 1 : 0);
}

#define SORT_SERIAL_CUTOFF 4096  /* por debajo, qsort en serie dentro de la tarea */

/* Ordena a[lo, hi) usando tmp como espacio auxiliar. Las dos mitades son
 * disjuntas, así que sus tareas no escriben en las mismas posiciones; la
 * mezcla empieza solo después de taskwait, cuando ambas mitades terminaron. */
static void merge_sort(KeyIndex *a, KeyIndex *tmp, int lo, int hi)
{
    int n = hi - lo;
    if (n <= SORT_SERIAL_CUTOFF) {
        qsort(a + lo, (size_t)n, sizeof(KeyIndex), compare);
        return;
    }
    int mid = lo + n / 2;
    #pragma omp task
    merge_sort(a, tmp, lo, mid);
    #pragma omp task
    merge_sort(a, tmp, mid, hi);
    #pragma omp taskwait

    int i = lo, j = mid, k = lo;
    while (i < mid && j < hi)
        tmp[k++] = less(a[j], a[i]) ? a[j++] : a[i++];
    while (i < mid)
        tmp[k++] = a[i++];
    while (j < hi)
        tmp[k++] = a[j++];
    memcpy(a + lo, tmp + lo, (size_t)n * sizeof(KeyIndex));
}

void sort_by_key(int n, const uint64_t *keys, int *order, uint64_t *sorted_keys)
{
    KeyIndex *a = malloc((size_t)n * sizeof(KeyIndex));
    KeyIndex *tmp = malloc((size_t)n * sizeof(KeyIndex));

    #pragma omp parallel for schedule(static)
    for (int i = 0; i < n; i++) {
        a[i].key = keys[i];
        a[i].index = i;
    }

    #pragma omp parallel
    #pragma omp single
    merge_sort(a, tmp, 0, n);

    #pragma omp parallel for schedule(static)
    for (int k = 0; k < n; k++) {
        order[k] = a[k].index;
        sorted_keys[k] = a[k].key;
    }

    free(a);
    free(tmp);
}
