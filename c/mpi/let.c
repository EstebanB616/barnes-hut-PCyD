#include "let.h"

#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define G 1.0
#define STACK_SIZE (8 * (MAX_DEPTH + 1))

/* Formato del árbol esencial que viaja entre ranks: nodos en preorden, cada
 * uno con una cabecera de 6 doubles
 *     tipo, masa, comx, comy, comz, cantidad
 *   tipo 0 (interno): cantidad = hijos, que siguen a continuación;
 *   tipo 1 (hoja):    cantidad = partículas, seguidas de x y z m de cada una;
 *   tipo 2 (podado):  celda aceptada por todas las partículas del destino;
 *                     no lleva hijos (cantidad = 0).
 * El lado de cada celda no viaja: es lado_raíz / 2^nivel. */
#define HEADER 6
enum { KIND_INTERNAL = 0, KIND_LEAF = 1, KIND_PRUNED = 2 };

static void die(const char *msg)
{
    fprintf(stderr, "let: %s\n", msg);
    MPI_Abort(MPI_COMM_WORLD, 1);
}

static void *xrealloc(void *ptr, size_t bytes)
{
    void *bigger = realloc(ptr, bytes > 0 ? bytes : 1);
    if (!bigger)
        die("sin memoria");
    return bigger;
}

/* ---- Búfer de doubles que crece ------------------------------------------ */

typedef struct {
    double *data;
    long n, cap;
} Vec;

static void vec_push(Vec *v, double x)
{
    if (v->n == v->cap) {
        v->cap = v->cap ? 2 * v->cap : 4096;
        v->data = xrealloc(v->data, (size_t)v->cap * sizeof(double));
    }
    v->data[v->n++] = x;
}

static void vec_header(Vec *v, int kind, double mass, double cx, double cy, double cz, int count)
{
    vec_push(v, kind);
    vec_push(v, mass);
    vec_push(v, cx);
    vec_push(v, cy);
    vec_push(v, cz);
    vec_push(v, count);
}

/* ---- Nodos y partículas del árbol esencial -------------------------------- */

/* Reserva k nodos contiguos y devuelve el primero. Puede mover los arreglos:
 * por eso en todo el archivo se usan índices, nunca punteros a nodos. */
static int alloc_nodes(LetTree *L, int k)
{
    if (L->n_nodes + k > L->node_cap) {
        int cap = L->node_cap ? 2 * L->node_cap : 1024;
        if (cap < L->n_nodes + k)
            cap = L->n_nodes + k;
        size_t d = (size_t)cap * sizeof(double), i = (size_t)cap * sizeof(int);
        L->comx = xrealloc(L->comx, d);  L->comy = xrealloc(L->comy, d);
        L->comz = xrealloc(L->comz, d);  L->mass = xrealloc(L->mass, d);
        L->size = xrealloc(L->size, d);
        L->first_child = xrealloc(L->first_child, i);
        L->n_children = xrealloc(L->n_children, i);
        L->leaf_start = xrealloc(L->leaf_start, i);
        L->leaf_count = xrealloc(L->leaf_count, i);
        L->loc_lo = xrealloc(L->loc_lo, i);
        L->loc_hi = xrealloc(L->loc_hi, i);
        L->pruned = xrealloc(L->pruned, (size_t)cap);
        L->node_cap = cap;
    }
    int first = L->n_nodes;
    L->n_nodes += k;
    return first;
}

static void add_particle(LetTree *L, double x, double y, double z, double m, int idx)
{
    if (L->n_part == L->part_cap) {
        int cap = L->part_cap ? 2 * L->part_cap : 4096;
        size_t d = (size_t)cap * sizeof(double);
        L->px = xrealloc(L->px, d);  L->py = xrealloc(L->py, d);
        L->pz = xrealloc(L->pz, d);  L->pm = xrealloc(L->pm, d);
        L->pidx = xrealloc(L->pidx, (size_t)cap * sizeof(int));
        L->part_cap = cap;
    }
    int k = L->n_part++;
    L->px[k] = x;  L->py[k] = y;  L->pz[k] = z;  L->pm[k] = m;
    L->pidx[k] = idx;
}

/* Valores por defecto de un nodo: sin hijos, sin partículas, sin locales. */
static void set_node(LetTree *L, int node, double size, double mass, double cx, double cy, double cz)
{
    L->size[node] = size;
    L->mass[node] = mass;
    L->comx[node] = cx;
    L->comy[node] = cy;
    L->comz[node] = cz;
    L->first_child[node] = -1;
    L->n_children[node] = 0;
    L->leaf_start[node] = 0;
    L->leaf_count[node] = 0;
    L->loc_lo[node] = 0;
    L->loc_hi[node] = 0;
    L->pruned[node] = 0;
}

void let_free(LetTree *L)
{
    free(L->comx); free(L->comy); free(L->comz); free(L->mass); free(L->size);
    free(L->first_child); free(L->n_children); free(L->leaf_start); free(L->leaf_count);
    free(L->loc_lo); free(L->loc_hi); free(L->pruned);
    free(L->px); free(L->py); free(L->pz); free(L->pm); free(L->pidx);
    memset(L, 0, sizeof(*L));
}

/* ---- Celdas puras y ramas ------------------------------------------------- */

/* Los ranks tienen intervalos de claves ordenados: para saber si una celda
 * con partículas de este rank contiene también partículas de otro, basta con
 * mirar la mayor clave del rank no vacío anterior y la menor del siguiente. */
typedef struct {
    int has_prev, has_next;
    uint64_t prev_max, next_min;
} Neighbors;

static int is_pure(const Neighbors *nb, int level, uint64_t prefix)
{
    int shift = 3 * (MAX_DEPTH - level);
    uint64_t lo = prefix << shift;
    uint64_t hi = lo + (1ULL << shift);  /* exclusivo; en la raíz, 2^63 */
    if (nb->has_prev && nb->prev_max >= lo)
        return 0;
    if (nb->has_next && nb->next_min < hi)
        return 0;
    return 1;
}

typedef struct {
    int n, cap;
    int *level;
    uint64_t *prefix;
    int *node;  /* nodo del árbol local, o -1 si es una hoja "bajada" */
    int *pos;   /* para la hoja bajada: posición de su partícula (orden Morton) */
} Branches;

static void add_branch(Branches *b, int level, uint64_t prefix, int node, int pos)
{
    if (b->n == b->cap) {
        b->cap = b->cap ? 2 * b->cap : 64;
        b->level = xrealloc(b->level, (size_t)b->cap * sizeof(int));
        b->prefix = xrealloc(b->prefix, (size_t)b->cap * sizeof(uint64_t));
        b->node = xrealloc(b->node, (size_t)b->cap * sizeof(int));
        b->pos = xrealloc(b->pos, (size_t)b->cap * sizeof(int));
    }
    b->level[b->n] = level;
    b->prefix[b->n] = prefix;
    b->node[b->n] = node;
    b->pos[b->n] = pos;
    b->n++;
}

static void branches_free(Branches *b)
{
    free(b->level); free(b->prefix); free(b->node); free(b->pos);
}

/* Recorre el árbol local desde la raíz y anota las ramas en orden de Morton.
 * Una celda impura tiene partículas de dos ranks: en el árbol global es
 * interna, así que se baja a sus hijos. */
static void find_branches(const Octree *t, const Neighbors *nb, int node, int level, uint64_t prefix,
                          Branches *b)
{
    if (is_pure(nb, level, prefix)) {
        add_branch(b, level, prefix, node, -1);
        return;
    }
    if (t->n_children[node] == 0) {
        /* Hoja local impura: tiene una sola partícula, pero en el árbol
         * global comparte celda con partículas de otro rank. Se baja por su
         * clave hasta la primera celda pura, que en el árbol global es una
         * hoja con esa partícula. A profundidad máxima la celda es una sola
         * clave, que tiene un único dueño, así que siempre se encuentra. */
        int q = t->start[node];
        uint64_t key = t->sorted_keys[q];
        for (int lv = level + 1; lv <= MAX_DEPTH; lv++) {
            uint64_t pre = key >> (3 * (MAX_DEPTH - lv));
            if (is_pure(nb, lv, pre)) {
                add_branch(b, lv, pre, -1, q);
                return;
            }
        }
        die("no se encontró una celda pura para una hoja");
    }
    int first = t->first_child[node];
    for (int c = first; c < first + t->n_children[node]; c++) {
        uint64_t key = t->sorted_keys[t->start[c]];
        int oct = (int)((key >> (3 * (MAX_DEPTH - 1 - level))) & 7);
        find_branches(t, nb, c, level + 1, (prefix << 3) | (uint64_t)oct, b);
    }
}

/* ---- Exportar: lo que el rank destino necesita de una rama propia ---------- */

/* ¿Aceptan la celda todas las partículas dentro de la caja? Se usa la
 * distancia mínima de la caja al centro de masa, calculada con las mismas
 * operaciones que el recorrido (com − x, suma de cuadrados, sqrt). Como el
 * redondeo es monótono, d_min calculado <= d_i calculado para cualquier
 * partícula de la caja, y s < θ·d_min implica s < θ·d_i: la prueba es exacta,
 * no aproximada. */
static int accepted_by_box(double size, double cx, double cy, double cz, const double *box, double theta)
{
    double dx = cx < box[0] ? cx - box[0] : (cx > box[3] ? cx - box[3] : 0.0);
    double dy = cy < box[1] ? cy - box[1] : (cy > box[4] ? cy - box[4] : 0.0);
    double dz = cz < box[2] ? cz - box[2] : (cz > box[5] ? cz - box[5] : 0.0);
    double d2 = dx * dx + dy * dy + dz * dz;
    return size < theta * sqrt(d2);
}

/* Las partículas del destino están en la unión de sus cajas: la celda se
 * puede podar solo si la acepta cada una. */
static int accepted_by_boxes(double size, double cx, double cy, double cz,
                             const double *boxes, int n_boxes, double theta)
{
    for (int b = 0; b < n_boxes; b++)
        if (!accepted_by_box(size, cx, cy, cz, boxes + 6 * b, theta))
            return 0;
    return 1;
}

static void export_subtree(Vec *out, const Octree *t, const Particles *p, int node,
                           const double *boxes, int n_boxes, double theta)
{
    int k = t->n_children[node];
    if (k == 0) {
        /* Las hojas no se podan: en la versión serial se suman partícula a
         * partícula (puede haber varias a profundidad máxima). */
        int s = t->start[node], e = t->end[node];
        vec_header(out, KIND_LEAF, t->mass[node], t->comx[node], t->comy[node], t->comz[node], e - s);
        for (int q = s; q < e; q++) {
            int i = t->order[q];
            vec_push(out, p->x[i]);
            vec_push(out, p->y[i]);
            vec_push(out, p->z[i]);
            vec_push(out, p->m[i]);
        }
        return;
    }
    if (accepted_by_boxes(t->size[node], t->comx[node], t->comy[node], t->comz[node], boxes, n_boxes, theta)) {
        vec_header(out, KIND_PRUNED, t->mass[node], t->comx[node], t->comy[node], t->comz[node], 0);
        return;
    }
    vec_header(out, KIND_INTERNAL, t->mass[node], t->comx[node], t->comy[node], t->comz[node], k);
    int first = t->first_child[node];
    for (int c = first; c < first + k; c++)
        export_subtree(out, t, p, c, boxes, n_boxes, theta);
}

/* Centro de masa de una hoja de una partícula, con las mismas operaciones
 * que c/core/octree.c (0 + m·x) / (0 + m): mismos bits en todas las versiones. */
static double leaf_com(double m, double x)
{
    return (0.0 + m * x) / (0.0 + m);
}

static void export_branch(Vec *out, const Octree *t, const Particles *p, const Branches *b, int k,
                          const double *boxes, int n_boxes, double theta)
{
    if (b->node[k] >= 0) {
        export_subtree(out, t, p, b->node[k], boxes, n_boxes, theta);
        return;
    }
    int i = t->order[b->pos[k]];
    double m = p->m[i];
    vec_header(out, KIND_LEAF, m, leaf_com(m, p->x[i]), leaf_com(m, p->y[i]), leaf_com(m, p->z[i]), 1);
    vec_push(out, p->x[i]);
    vec_push(out, p->y[i]);
    vec_push(out, p->z[i]);
    vec_push(out, m);
}

/* ---- Cajas de un rank ------------------------------------------------------- */

/* Un tramo de la curva de Morton puede quedar partido en pedazos lejanos
 * (cuando cruza el borde de un octante grande): una sola caja envolvente
 * abarcaría casi todo el dominio y no se podaría casi nada. Por eso cada rank
 * se describe con una caja por grupo de ramas: las ramas que comparten
 * antecesor en el nivel BOX_LEVEL (a lo sumo 8^3 = 512 grupos; en la práctica,
 * pocos por rank). Las ramas están en orden de Morton, así que cada grupo es
 * contiguo. */
#define BOX_LEVEL 3

static void grow_box(double *box, double x, double y, double z)
{
    box[0] = fmin(box[0], x); box[3] = fmax(box[3], x);
    box[1] = fmin(box[1], y); box[4] = fmax(box[4], y);
    box[2] = fmin(box[2], z); box[5] = fmax(box[5], z);
}

static int branch_boxes(const Octree *t, const Particles *p, const Branches *b, Vec *boxes)
{
    int n_boxes = 0, prev_level = -1;
    uint64_t prev_group = 0;
    for (int k = 0; k < b->n; k++) {
        int lv = b->level[k] < BOX_LEVEL ? b->level[k] : BOX_LEVEL;
        uint64_t group = b->prefix[k] >> (3 * (b->level[k] - lv));
        if (k == 0 || lv != prev_level || group != prev_group) {
            for (int c = 0; c < 3; c++) vec_push(boxes, INFINITY);
            for (int c = 0; c < 3; c++) vec_push(boxes, -INFINITY);
            n_boxes++;
            prev_level = lv;
            prev_group = group;
        }
        double *box = boxes->data + 6 * (n_boxes - 1);
        int s = b->node[k] >= 0 ? t->start[b->node[k]] : b->pos[k];
        int e = b->node[k] >= 0 ? t->end[b->node[k]] : b->pos[k] + 1;
        for (int q = s; q < e; q++) {
            int i = t->order[q];
            grow_box(box, p->x[i], p->y[i], p->z[i]);
        }
    }
    return n_boxes;
}

/* ---- Armar el árbol esencial ---------------------------------------------- */

static void import_subtree(LetTree *L, const double *buf, long *cursor, int node, double size)
{
    const double *h = buf + *cursor;
    *cursor += HEADER;
    int kind = (int)h[0], count = (int)h[5];
    set_node(L, node, size, h[1], h[2], h[3], h[4]);

    if (kind == KIND_PRUNED) {
        L->pruned[node] = 1;
    } else if (kind == KIND_LEAF) {
        L->leaf_start[node] = L->n_part;
        L->leaf_count[node] = count;
        for (int c = 0; c < count; c++) {
            const double *q = buf + *cursor;
            add_particle(L, q[0], q[1], q[2], q[3], -1);
            *cursor += 4;
        }
    } else {
        int first = alloc_nodes(L, count);
        L->first_child[node] = first;
        L->n_children[node] = count;
        for (int c = 0; c < count; c++)
            import_subtree(L, buf, cursor, first + c, 0.5 * size);
    }
}

static void copy_local(LetTree *L, const Octree *t, const Particles *p, int src, int node)
{
    set_node(L, node, t->size[src], t->mass[src], t->comx[src], t->comy[src], t->comz[src]);
    L->loc_lo[node] = t->start[src];
    L->loc_hi[node] = t->end[src];

    int k = t->n_children[src];
    if (k == 0) {
        L->leaf_start[node] = L->n_part;
        L->leaf_count[node] = t->end[src] - t->start[src];
        for (int q = t->start[src]; q < t->end[src]; q++) {
            int i = t->order[q];
            add_particle(L, p->x[i], p->y[i], p->z[i], p->m[i], i);
        }
        return;
    }
    int first = alloc_nodes(L, k);
    L->first_child[node] = first;
    L->n_children[node] = k;
    for (int c = 0; c < k; c++)
        copy_local(L, t, p, t->first_child[src] + c, first + c);
}

typedef struct {
    LetTree *L;
    const Octree *t;
    const Particles *p;
    double root_size;
    int me;
    const int *blevel, *bowner;
    const uint64_t *bprefix;
    int my_first;             /* índice global de la primera rama propia */
    const Branches *mine;
    const double *rbuf;
    const int *rdispl;
    long *cursor;             /* posición de lectura en el mensaje de cada rank */
} TopCtx;

static void attach_branch(TopCtx *c, int node, int b, int level)
{
    LetTree *L = c->L;
    double size = ldexp(c->root_size, -level);  /* = lado_raíz · 0.5^nivel, exacto */
    int owner = c->bowner[b];

    if (owner != c->me) {
        import_subtree(L, c->rbuf + c->rdispl[owner], &c->cursor[owner], node, size);
        return;
    }
    int k = b - c->my_first;
    if (c->mine->node[k] >= 0) {
        copy_local(L, c->t, c->p, c->mine->node[k], node);
        return;
    }
    /* Hoja bajada con una partícula propia. */
    int q = c->mine->pos[k], i = c->t->order[q];
    double m = c->p->m[i];
    set_node(L, node, size, m, leaf_com(m, c->p->x[i]), leaf_com(m, c->p->y[i]), leaf_com(m, c->p->z[i]));
    L->loc_lo[node] = q;
    L->loc_hi[node] = q + 1;
    L->leaf_start[node] = L->n_part;
    L->leaf_count[node] = 1;
    add_particle(L, c->p->x[i], c->p->y[i], c->p->z[i], m, i);
}

/* Celda (level, prefix) que contiene las ramas globales [lo, hi), ordenadas
 * por clave. Si una rama es la celda misma, se cuelga su subárbol; si no, es
 * una celda del árbol superior y se divide por octantes. */
static void build_top(TopCtx *c, int node, int level, uint64_t prefix, int lo, int hi)
{
    LetTree *L = c->L;
    if (c->blevel[lo] == level) {
        if (hi - lo != 1 || c->bprefix[lo] != prefix)
            die("ramas inconsistentes");
        attach_branch(c, node, lo, level);
        return;
    }

    int counts[8] = {0};
    for (int b = lo; b < hi; b++) {
        int shift = 3 * (c->blevel[b] - level - 1);
        counts[(c->bprefix[b] >> shift) & 7]++;
    }
    int k = 0;
    for (int o = 0; o < 8; o++)
        k += (counts[o] > 0);

    int first = alloc_nodes(L, k);
    set_node(L, node, ldexp(c->root_size, -level), 0.0, 0.0, 0.0, 0.0);
    L->first_child[node] = first;
    L->n_children[node] = k;

    int child = first, start = lo;
    for (int o = 0; o < 8; o++) {
        if (counts[o] == 0)
            continue;
        build_top(c, child, level + 1, (prefix << 3) | (uint64_t)o, start, start + counts[o]);
        start += counts[o];
        child++;
    }

    /* Masa y centro de masa como en c/core/octree.c (suma sobre los hijos). */
    double m = 0.0, mx = 0.0, my = 0.0, mz = 0.0;
    int loc_lo = INT_MAX, loc_hi = INT_MIN;
    for (int ch = first; ch < first + k; ch++) {
        m += L->mass[ch];
        mx += L->mass[ch] * L->comx[ch];
        my += L->mass[ch] * L->comy[ch];
        mz += L->mass[ch] * L->comz[ch];
        if (L->loc_hi[ch] > L->loc_lo[ch]) {
            if (L->loc_lo[ch] < loc_lo) loc_lo = L->loc_lo[ch];
            if (L->loc_hi[ch] > loc_hi) loc_hi = L->loc_hi[ch];
        }
    }
    L->mass[node] = m;
    L->comx[node] = mx / m;
    L->comy[node] = my / m;
    L->comz[node] = mz / m;
    /* Las partículas propias bajo una celda forman un rango contiguo en el
     * orden de Morton local (las claves de una celda son un intervalo). */
    L->loc_lo[node] = (loc_hi > loc_lo) ? loc_lo : 0;
    L->loc_hi[node] = (loc_hi > loc_lo) ? loc_hi : 0;
}

LetStats let_build(LetTree *L, const Octree *t, const Particles *p, RootCube cube,
                   double theta, PhaseTimer *timer, MPI_Comm comm)
{
    int P, me;
    MPI_Comm_size(comm, &P);
    MPI_Comm_rank(comm, &me);
    const int n = p->n;
    LetStats st = {0};

    /* 1. Rango de claves de cada rank. */
    phase_begin(timer, PH_COMM);
    uint64_t info[3] = {(uint64_t)n, n ? t->sorted_keys[0] : 0, n ? t->sorted_keys[n - 1] : 0};
    uint64_t *all_info = xrealloc(NULL, (size_t)3 * P * sizeof(uint64_t));
    MPI_Allgather(info, 3, MPI_UINT64_T, all_info, 3, MPI_UINT64_T, comm);

    phase_end(timer);

    /* 2. Ramas propias. */
    phase_begin(timer, PH_BUILD);
    Neighbors nb = {0, 0, 0, 0};
    for (int r = me - 1; r >= 0; r--)
        if (all_info[3 * r] > 0) {
            nb.has_prev = 1;
            nb.prev_max = all_info[3 * r + 2];
            break;
        }
    for (int r = me + 1; r < P; r++)
        if (all_info[3 * r] > 0) {
            nb.has_next = 1;
            nb.next_min = all_info[3 * r + 1];
            break;
        }
    Branches mine = {0};
    Vec my_boxes = {0};
    int n_my_boxes = 0;
    if (n > 0) {
        find_branches(t, &nb, 0, 0, 0, &mine);
        n_my_boxes = branch_boxes(t, p, &mine, &my_boxes);
    }
    phase_end(timer);

    /* 3. Lista global de ramas y árbol esencial para cada rank. */
    phase_begin(timer, PH_COMM);
    int *bcount = xrealloc(NULL, (size_t)P * sizeof(int));
    int *bdispl = xrealloc(NULL, (size_t)P * sizeof(int));
    MPI_Allgather(&mine.n, 1, MPI_INT, bcount, 1, MPI_INT, comm);
    int total = 0;
    for (int r = 0; r < P; r++) {
        bdispl[r] = total;
        total += bcount[r];
    }
    int *blevel = xrealloc(NULL, (size_t)total * sizeof(int));
    int *bowner = xrealloc(NULL, (size_t)total * sizeof(int));
    uint64_t *bprefix = xrealloc(NULL, (size_t)total * sizeof(uint64_t));
    MPI_Allgatherv(mine.level, mine.n, MPI_INT, blevel, bcount, bdispl, MPI_INT, comm);
    MPI_Allgatherv(mine.prefix, mine.n, MPI_UINT64_T, bprefix, bcount, bdispl, MPI_UINT64_T, comm);
    for (int r = 0; r < P; r++)
        for (int k = 0; k < bcount[r]; k++)
            bowner[bdispl[r] + k] = r;

    int *xcount = xrealloc(NULL, (size_t)P * sizeof(int)), *xdispl = xrealloc(NULL, (size_t)P * sizeof(int));
    int my_box_doubles = 6 * n_my_boxes;
    MPI_Allgather(&my_box_doubles, 1, MPI_INT, xcount, 1, MPI_INT, comm);
    int box_total = 0;
    for (int r = 0; r < P; r++) {
        xdispl[r] = box_total;
        box_total += xcount[r];
    }
    double *all_boxes = xrealloc(NULL, (size_t)box_total * sizeof(double));
    MPI_Allgatherv(my_boxes.data, my_box_doubles, MPI_DOUBLE, all_boxes, xcount, xdispl, MPI_DOUBLE, comm);

    /* A los ranks sin partículas no se les envía nada: no calculan fuerzas. */
    Vec out = {0};
    int *scount = xrealloc(NULL, (size_t)P * sizeof(int)), *sdispl = xrealloc(NULL, (size_t)P * sizeof(int));
    int *rcount = xrealloc(NULL, (size_t)P * sizeof(int)), *rdispl = xrealloc(NULL, (size_t)P * sizeof(int));
    for (int r = 0; r < P; r++) {
        long begin = out.n;
        if (r != me && all_info[3 * r] > 0)
            for (int k = 0; k < mine.n; k++)
                export_branch(&out, t, p, &mine, k, all_boxes + xdispl[r], xcount[r] / 6, theta);
        if (out.n > INT_MAX)
            die("mensaje demasiado grande para MPI_Alltoallv");
        sdispl[r] = (int)begin;
        scount[r] = (int)(out.n - begin);
    }
    MPI_Alltoall(scount, 1, MPI_INT, rcount, 1, MPI_INT, comm);
    long rtotal = 0;
    for (int r = 0; r < P; r++) {
        rdispl[r] = (int)rtotal;
        rtotal += rcount[r];
    }
    if (rtotal > INT_MAX)
        die("mensaje demasiado grande para MPI_Alltoallv");
    double *rbuf = xrealloc(NULL, (size_t)rtotal * sizeof(double));
    MPI_Alltoallv(out.data, scount, sdispl, MPI_DOUBLE, rbuf, rcount, rdispl, MPI_DOUBLE, comm);

    for (int r = 0; r < P; r++)
        if (r != me)
            st.bytes += (long long)scount[r] * (long long)sizeof(double);
    st.bytes += ((long long)mine.n * (long long)(sizeof(int) + sizeof(uint64_t))
                 + (long long)my_box_doubles * (long long)sizeof(double)) * (P - 1);
    phase_end(timer);

    /* 4. Árbol que recorre este rank: superior + ramas propias + ramas ajenas. */
    phase_begin(timer, PH_BUILD);
    L->n_nodes = 0;
    L->n_part = 0;
    if (n > 0) {
        long *cursor = calloc((size_t)P, sizeof(long));
        TopCtx ctx = {L, t, p, cube.size, me, blevel, bowner, bprefix, bdispl[me], &mine,
                      rbuf, rdispl, cursor};
        int root = alloc_nodes(L, 1);
        build_top(&ctx, root, 0, 0, 0, total);
        /* Cada mensaje recibido debe haberse leído completo. */
        for (int r = 0; r < P; r++)
            if (r != me && cursor[r] != rcount[r])
                die("mensaje del árbol esencial leído a medias");
        free(cursor);
    }
    phase_end(timer);

    st.branches = mine.n;
    st.branches_all = total;
    st.let_nodes = L->n_nodes;

    free(all_info);
    free(my_boxes.data); free(xcount); free(xdispl); free(all_boxes);
    branches_free(&mine);
    free(bcount); free(bdispl); free(blevel); free(bowner); free(bprefix);
    free(out.data); free(scount); free(sdispl); free(rcount); free(rdispl); free(rbuf);
    return st;
}

/* ---- Recorrido -------------------------------------------------------------- */

/* Mismas reglas y mismo orden que c/core/force.c. Las celdas podadas son
 * celdas que la versión serial aceptaría para cualquier partícula de este
 * rank: se suman como monopolo con la misma fórmula. */
void let_accelerations(const LetTree *L, const Octree *t, const Particles *p,
                       double eps, double theta,
                       double *ax_out, double *ay_out, double *az_out, int *interactions)
{
    const double eps2 = eps * eps;
    for (int i = 0; i < p->n; i++) {
        const double xi = p->x[i], yi = p->y[i], zi = p->z[i];
        const int ri = t->rank[i];
        double ax = 0.0, ay = 0.0, az = 0.0;
        int count = 0;

        int stack[STACK_SIZE];
        int top = 0;
        stack[top++] = 0;

        while (top > 0) {
            int node = stack[--top];

            if (L->pruned[node]) {
                double dx = L->comx[node] - xi, dy = L->comy[node] - yi, dz = L->comz[node] - zi;
                double r2 = dx * dx + dy * dy + dz * dz + eps2;
                double f = G * L->mass[node] / (r2 * sqrt(r2));
                ax += f * dx;
                ay += f * dy;
                az += f * dz;
                count++;
                continue;
            }

            if (L->n_children[node] == 0) {
                int s = L->leaf_start[node], e = s + L->leaf_count[node];
                for (int q = s; q < e; q++) {
                    if (L->pidx[q] == i)
                        continue;
                    double dx = L->px[q] - xi, dy = L->py[q] - yi, dz = L->pz[q] - zi;
                    double r2 = dx * dx + dy * dy + dz * dz + eps2;
                    double f = G * L->pm[q] / (r2 * sqrt(r2));
                    ax += f * dx;
                    ay += f * dy;
                    az += f * dz;
                    count++;
                }
                continue;
            }

            int contains_i = L->loc_lo[node] <= ri && ri < L->loc_hi[node];
            if (!contains_i) {
                double dx = L->comx[node] - xi, dy = L->comy[node] - yi, dz = L->comz[node] - zi;
                double d2 = dx * dx + dy * dy + dz * dz;
                if (L->size[node] < theta * sqrt(d2)) {
                    double r2 = d2 + eps2;
                    double f = G * L->mass[node] / (r2 * sqrt(r2));
                    ax += f * dx;
                    ay += f * dy;
                    az += f * dz;
                    count++;
                    continue;
                }
            }

            int first = L->first_child[node];
            for (int c = first; c < first + L->n_children[node]; c++)
                stack[top++] = c;
        }

        ax_out[i] = ax;
        ay_out[i] = ay;
        az_out[i] = az;
        interactions[i] = count;
    }
}
