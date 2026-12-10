/*
 * Construcción paralela del octree a partir del orden de Morton.
 *
 * Estrategia (sin candados):
 *  1. Cubo raíz por reducción paralela y clave de Morton de cada partícula
 *     (cada hilo escribe solo las claves de sus partículas).
 *  2. Ordenamiento por clave (merge sort con tareas). Después, las
 *     partículas de cualquier celda ocupan un rango contiguo [start, end), y
 *     los hijos de una celda son subrangos contiguos que se encuentran con
 *     búsquedas binarias sobre los 3 bits del nivel.
 *  3. Pasada de conteo: cuántos nodos tendrá el árbol (recursión con
 *     tareas; solo lee las claves). Con ese número se reserva la memoria
 *     exacta antes de escribir nada.
 *  4. Pasada de construcción: recursión con tareas. Cada nodo tiene un
 *     único escritor:
 *       - el padre reserva un bloque contiguo para sus hijos con un contador
 *         atómico (atomic capture), así dos tareas nunca reciben el mismo
 *         índice;
 *       - el padre escribe el lado de cada hijo antes de crear sus tareas;
 *       - cada tarea escribe todos los demás campos de su nodo;
 *       - la masa y el centro de masa del padre se calculan después de
 *         `taskwait`, cuando los hijos ya terminaron.
 *     Los índices de los nodos pueden cambiar de una ejecución a otra, pero
 *     la forma del árbol, el orden de los hijos y los valores no, así que
 *     las fuerzas son las mismas con cualquier número de hilos.
 */
#include "octree.h"

#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Rangos con menos partículas se construyen en serie dentro de su tarea:
 * crear tareas para subárboles diminutos cuesta más de lo que ahorra. */
#define TASK_CUTOFF 2048

void octree_init(Octree *t, int n)
{
    memset(t, 0, sizeof(*t));
    t->n = n;
    t->order = malloc((size_t)n * sizeof(int));
    t->rank = malloc((size_t)n * sizeof(int));
    t->keys = malloc((size_t)n * sizeof(uint64_t));
    t->sorted_keys = malloc((size_t)n * sizeof(uint64_t));
}

void octree_free(Octree *t)
{
    free(t->comx); free(t->comy); free(t->comz); free(t->mass); free(t->size);
    free(t->start); free(t->end); free(t->first_child); free(t->n_children);
    free(t->order); free(t->rank); free(t->keys); free(t->sorted_keys);
    memset(t, 0, sizeof(*t));
}

static void ensure_capacity(Octree *t, int n_nodes)
{
    if (n_nodes <= t->capacity)
        return;
    int cap = n_nodes + n_nodes / 4;  /* margen para pasos siguientes */
    size_t d = (size_t)cap * sizeof(double), k = (size_t)cap * sizeof(int);
    t->comx = realloc(t->comx, d);  t->comy = realloc(t->comy, d);
    t->comz = realloc(t->comz, d);  t->mass = realloc(t->mass, d);
    t->size = realloc(t->size, d);
    t->start = realloc(t->start, k);  t->end = realloc(t->end, k);
    t->first_child = realloc(t->first_child, k);
    t->n_children = realloc(t->n_children, k);
    t->capacity = cap;
}

/* Octante de la posición p en el nivel `level` (la raíz es el nivel 0). */
static int octant_at(const uint64_t *sorted_keys, int p, int level)
{
    int shift = 3 * (MAX_DEPTH - 1 - level);
    return (int)((sorted_keys[p] >> shift) & 7);
}

/* Primera posición de [lo, hi) cuyo octante en `level` es >= oct. */
static int lower_bound(const uint64_t *sorted_keys, int lo, int hi, int level, int oct)
{
    while (lo < hi) {
        int mid = lo + (hi - lo) / 2;
        if (octant_at(sorted_keys, mid, level) < oct)
            lo = mid + 1;
        else
            hi = mid;
    }
    return lo;
}

/* bounds[o]..bounds[o+1] es el rango del octante o dentro de [s, e). */
static void child_ranges(const uint64_t *sorted_keys, int s, int e, int level, int bounds[9])
{
    bounds[0] = s;
    for (int o = 1; o < 8; o++)
        bounds[o] = lower_bound(sorted_keys, bounds[o - 1], e, level, o);
    bounds[8] = e;
}

static int is_leaf(int s, int e, int level)
{
    return e - s <= 1 || level == MAX_DEPTH;
}

/* ---- Pasada 1: contar nodos ---------------------------------------------- */

static long count_nodes(const uint64_t *sorted_keys, int s, int e, int level)
{
    if (is_leaf(s, e, level))
        return 1;
    int b[9];
    child_ranges(sorted_keys, s, e, level, b);

    long counts[8] = {0};  /* cada tarea escribe solo su counts[o] */
    for (int o = 0; o < 8; o++) {
        int cs = b[o], ce = b[o + 1];
        if (ce == cs)
            continue;
        if (e - s > TASK_CUTOFF) {
            #pragma omp task shared(counts) firstprivate(o, cs, ce)
            counts[o] = count_nodes(sorted_keys, cs, ce, level + 1);
        } else {
            counts[o] = count_nodes(sorted_keys, cs, ce, level + 1);
        }
    }
    #pragma omp taskwait

    long total = 1;
    for (int o = 0; o < 8; o++)
        total += counts[o];
    return total;
}

/* ---- Pasada 2: construir -------------------------------------------------- */

static void build_node(Octree *t, const Particles *p, int node, int s, int e, int level)
{
    t->start[node] = s;
    t->end[node] = e;

    if (is_leaf(s, e, level)) {
        /* Hoja: masa y centro de masa directamente de sus partículas. */
        double m = 0.0, mx = 0.0, my = 0.0, mz = 0.0;
        for (int q = s; q < e; q++) {
            int i = t->order[q];
            m += p->m[i];
            mx += p->m[i] * p->x[i];
            my += p->m[i] * p->y[i];
            mz += p->m[i] * p->z[i];
        }
        t->first_child[node] = -1;
        t->n_children[node] = 0;
        t->mass[node] = m;
        t->comx[node] = mx / m;
        t->comy[node] = my / m;
        t->comz[node] = mz / m;
        return;
    }

    int b[9];
    child_ranges(t->sorted_keys, s, e, level, b);
    int k = 0;
    for (int o = 0; o < 8; o++)
        k += (b[o + 1] > b[o]);

    /* Reservar k índices contiguos para los hijos. atomic capture garantiza
     * que dos tareas que reservan a la vez reciben bloques distintos. */
    int first;
    #pragma omp atomic capture
    { first = t->n_nodes; t->n_nodes += k; }

    t->first_child[node] = first;
    t->n_children[node] = k;

    int child = first;
    for (int o = 0; o < 8; o++) {
        int cs = b[o], ce = b[o + 1];
        if (ce == cs)
            continue;
        t->size[child] = 0.5 * t->size[node];  /* único escritor: el padre */
        if (e - s > TASK_CUTOFF) {
            #pragma omp task firstprivate(child, cs, ce)
            build_node(t, p, child, cs, ce, level + 1);
        } else {
            build_node(t, p, child, cs, ce, level + 1);
        }
        child++;
    }
    #pragma omp taskwait  /* los hijos terminaron: ya se pueden leer */

    double m = 0.0, mx = 0.0, my = 0.0, mz = 0.0;
    for (int c = first; c < first + k; c++) {
        m += t->mass[c];
        mx += t->mass[c] * t->comx[c];
        my += t->mass[c] * t->comy[c];
        mz += t->mass[c] * t->comz[c];
    }
    t->mass[node] = m;
    t->comx[node] = mx / m;
    t->comy[node] = my / m;
    t->comz[node] = mz / m;
}

void octree_build(Octree *t, const Particles *p, BuildTiming *timing)
{
    double t0 = omp_get_wtime();
    RootCube cube = root_cube(p);
    double t1 = omp_get_wtime();

    octree_build_in_cube(t, p, cube, timing);
    if (timing)
        timing->bbox = t1 - t0;
}

void octree_build_in_cube(Octree *t, const Particles *p, RootCube cube, BuildTiming *timing)
{
    double t1 = omp_get_wtime();

    morton_keys(p, cube, t->keys);
    sort_by_key(p->n, t->keys, t->order, t->sorted_keys);
    /* order es una permutación: cada iteración escribe un rank distinto. */
    #pragma omp parallel for schedule(static)
    for (int q = 0; q < p->n; q++)
        t->rank[t->order[q]] = q;
    double t2 = omp_get_wtime();

    long n_nodes = 0;
    #pragma omp parallel
    #pragma omp single
    n_nodes = count_nodes(t->sorted_keys, 0, p->n, 0);
    ensure_capacity(t, (int)n_nodes);

    t->n_nodes = 1;  /* la raíz es el nodo 0 */
    t->size[0] = cube.size;
    #pragma omp parallel
    #pragma omp single
    build_node(t, p, 0, 0, p->n, 0);
    double t3 = omp_get_wtime();

    /* Comprobación de seguridad: las dos pasadas recorren los mismos rangos,
     * así que deben dar el mismo número de nodos. */
    if (t->n_nodes != n_nodes) {
        fprintf(stderr, "octree_build: %d nodos construidos y %ld contados\n", t->n_nodes, n_nodes);
        abort();
    }

    if (timing) {
        timing->bbox = 0.0;
        timing->sort = t2 - t1;
        timing->build = t3 - t2;
    }
}
