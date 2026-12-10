/*
 * Barnes–Hut en CUDA (SPEC.md; DECISIONS.md D9, D19 y CU-1).
 *
 * Todo el bucle de simulación corre en la GPU; la CPU solo lee la entrada,
 * escribe las salidas y lanza los kernels. Cada evaluación de fuerzas:
 *
 *   bbox   caja envolvente (reducción) -> cubo raíz de la SPEC, en la CPU.
 *   sort   clave de Morton de 63 bits por partícula, ordenamiento radix
 *          (thrust/CUB) y reordenamiento de TODAS las partículas: entre pasos
 *          quedan guardadas en orden de Morton, así que el ordenamiento de un
 *          paso parte casi ordenado y los accesos del recorrido son contiguos.
 *   build  árbol aplanado en preorden, sin punteros ni recursión (ver abajo).
 *   com    masa y centro de masa de cada nodo con sumas prefijas.
 *   force  recorrido sin pila ni recursión: cada nodo guarda `skip`, el índice
 *          del siguiente nodo en preorden fuera de su subárbol.
 *   integrate  leapfrog KDK (SPEC.md §5) en double.
 *
 * Árbol plano
 * -----------
 * Con las claves ordenadas, sea L[i] el número de niveles que comparten las
 * claves i e i+1 (21 si son iguales). Una celda de nivel l empieza en la
 * posición s si s = 0 o L[s-1] < l, y tiene al menos 2 partículas si
 * L[s] >= l. Por tanto, en la posición s empiezan:
 *   - los nodos internos de niveles Lm+1 .. min(Lp, 20), con Lm = L[s-1] y
 *     Lp = L[s] (−1 fuera del arreglo);
 *   - la hoja de la partícula s, de nivel min(max(Lm, Lp) + 1, 21), salvo que
 *     s sea la 2.ª, 3.ª... partícula de un grupo con la misma clave (Lm = 21),
 *     que comparte la hoja de profundidad máxima del grupo (D8).
 * Ordenar los nodos por (posición inicial, nivel) es exactamente el preorden,
 * así que basta contar los nodos de cada posición, hacer una suma prefija y
 * escribir cada nodo en su lugar: todo en paralelo, sin candados, y es el
 * mismo octree único de la SPEC (§4). El primer hijo de un nodo interno es el
 * nodo siguiente (k + 1) y skip(k) es el primer nodo de la posición `end`.
 *
 * Precisión (D9): árbol, claves e integración en double; recorrido en float,
 * con coordenadas relativas al centro del cubo raíz. Ver cuda/README.md.
 */
#include <cuda_runtime.h>
#include <thrust/device_vector.h>
#include <thrust/execution_policy.h>
#include <thrust/host_vector.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/reduce.h>
#include <thrust/scan.h>
#include <thrust/sequence.h>
#include <thrust/sort.h>
#include <thrust/transform_reduce.h>

#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <getopt.h>
#include <sys/stat.h>
#include <vector>

extern "C" {
#include "../c/core/particles.h"
}

/* Estrategias de reparto del recorrido entre hilos (CU-1). */
enum Strategy {
    STRATEGY_THREAD,  /* cada hilo recorre el árbol por su cuenta (divergencia libre) */
    STRATEGY_WARP     /* el warp recorre junto la unión de los nodos que necesitan sus
                         32 partículas; cada hilo sigue aplicando su propio criterio */
};
/* Qué partícula procesa el hilo t. */
enum Assign {
    ASSIGN_MORTON,    /* la t-ésima en orden de Morton: un warp = 32 vecinas */
    ASSIGN_INPUT      /* la t-ésima del archivo: vecinas al azar, para comparar */
};

/* ========================= PARÁMETROS PARA LA DEMO =========================
 * Todos se pueden cambiar también desde la línea de comandos sin recompilar:
 *   --theta X   --strategy warp|thread   --block N   --assign morton|input
 */
#define THETA_DEFAULT    0.5             /* criterio de apertura: s/d < theta */
#define STRATEGY_DEFAULT STRATEGY_WARP   /* reparto del recorrido */
#define BLOCK_DEFAULT    128             /* hilos por bloque del recorrido (múltiplo de 32) */
#define ASSIGN_DEFAULT   ASSIGN_MORTON   /* partícula de cada hilo */
/* ========================================================================== */

#define MAX_LEVEL 21          /* profundidad máxima = bits de Morton por eje (D7) */
#define ROOT_MARGIN 1e-6      /* margen del cubo raíz (D7) */
#define THREADS 256           /* hilos por bloque del resto de kernels */
#define G 1.0

#define CUDA_CHECK(call)                                                          \
    do {                                                                          \
        cudaError_t err_ = (call);                                                \
        if (err_ != cudaSuccess) {                                                \
            fprintf(stderr, "error CUDA en %s:%d: %s\n", __FILE__, __LINE__,       \
                    cudaGetErrorString(err_));                                    \
            exit(1);                                                              \
        }                                                                         \
    } while (0)
#define KERNEL_CHECK() CUDA_CHECK(cudaGetLastError())

template <typename T>
static T *raw(thrust::device_vector<T> &v) { return thrust::raw_pointer_cast(v.data()); }

static int blocks_for(long long n, int threads) { return (int)((n + threads - 1) / threads); }

/* ---- Caja envolvente ------------------------------------------------------ */

struct Box {
    double lo[3], hi[3];
};

struct BoxOfParticle {
    const double *x, *y, *z;
    __host__ __device__ Box operator()(int i) const
    {
        Box b;
        b.lo[0] = b.hi[0] = x[i];
        b.lo[1] = b.hi[1] = y[i];
        b.lo[2] = b.hi[2] = z[i];
        return b;
    }
};

struct BoxUnion {
    __host__ __device__ Box operator()(const Box &a, const Box &b) const
    {
        Box c;
        for (int d = 0; d < 3; d++) {
            c.lo[d] = fmin(a.lo[d], b.lo[d]);
            c.hi[d] = fmax(a.hi[d], b.hi[d]);
        }
        return c;
    }
};

struct Cube {
    double cx, cy, cz, size;
};

/* Mismas fórmulas que root_cube en c/core/morton.c (SPEC.md §4). */
static Cube cube_from_box(const Box &b)
{
    Cube c;
    c.cx = 0.5 * (b.lo[0] + b.hi[0]);
    c.cy = 0.5 * (b.lo[1] + b.hi[1]);
    c.cz = 0.5 * (b.lo[2] + b.hi[2]);
    double extent = fmax(b.hi[0] - b.lo[0], fmax(b.hi[1] - b.lo[1], b.hi[2] - b.lo[2]));
    c.size = extent * (1.0 + ROOT_MARGIN);
    if (c.size == 0.0)
        c.size = 1.0;
    return c;
}

/* ---- Claves de Morton y reordenamiento ------------------------------------ */

__device__ static uint64_t spread_bits(uint64_t v)
{
    v &= 0x1fffff;
    v = (v | v << 32) & 0x1f00000000ffffULL;
    v = (v | v << 16) & 0x1f0000ff0000ffULL;
    v = (v | v << 8) & 0x100f00f00f00f00fULL;
    v = (v | v << 4) & 0x10c30c30c30c30c3ULL;
    v = (v | v << 2) & 0x1249249249249249ULL;
    return v;
}

/* Igual que quantize en c/core/morton.c: mismas operaciones en double. */
__device__ static uint64_t quantize(double x, double lower, double size)
{
    const double cells = (double)(1u << MAX_LEVEL);
    double q = floor(__ddiv_rn(x - lower, size) * cells);
    q = fmax(q, 0.0);
    q = fmin(q, cells - 1.0);
    return (uint64_t)q;
}

__global__ void keys_kernel(int n, const double *x, const double *y, const double *z, Cube c,
                            uint64_t *keys, int *perm)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    double half = 0.5 * c.size;
    uint64_t ix = quantize(x[i], c.cx - half, c.size);
    uint64_t iy = quantize(y[i], c.cy - half, c.size);
    uint64_t iz = quantize(z[i], c.cz - half, c.size);
    keys[i] = (spread_bits(ix) << 2) | (spread_bits(iy) << 1) | spread_bits(iz);
    perm[i] = i;
}

/* Arreglos de las partículas, en orden de Morton. */
struct ParticleArrays {
    double *x, *y, *z, *vx, *vy, *vz, *m;
    int *id;  /* posición en el archivo de entrada */
};

/* dst[q] = src[perm[q]] para todos los campos; además, pos4 = (x − c, m) en
 * float para el recorrido. */
__global__ void reorder_kernel(int n, const int *perm, ParticleArrays src, ParticleArrays dst,
                               Cube c, float4 *pos4)
{
    int q = blockIdx.x * blockDim.x + threadIdx.x;
    if (q >= n)
        return;
    int i = perm[q];
    double x = src.x[i], y = src.y[i], z = src.z[i], m = src.m[i];
    dst.x[q] = x;
    dst.y[q] = y;
    dst.z[q] = z;
    dst.vx[q] = src.vx[i];
    dst.vy[q] = src.vy[i];
    dst.vz[q] = src.vz[i];
    dst.m[q] = m;
    dst.id[q] = src.id[i];
    pos4[q] = make_float4((float)(x - c.cx), (float)(y - c.cy), (float)(z - c.cz), (float)m);
}

/* ---- Construcción del árbol plano ----------------------------------------- */

/* Niveles comunes de dos claves: 0..20, o 21 si son iguales. Los 3 bits más
 * altos (62..60) son el octante del nivel 1. */
__device__ static int common_levels(uint64_t a, uint64_t b)
{
    uint64_t d = a ^ b;
    if (d == 0)
        return MAX_LEVEL;
    int high = 63 - __clzll((long long)d);  /* bit más alto distinto */
    return (62 - high) / 3;
}

__global__ void common_kernel(int n, const uint64_t *keys, int *L)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n - 1)
        L[i] = common_levels(keys[i], keys[i + 1]);
}

__device__ static void neighbours(int n, const int *L, int s, int *lm, int *lp)
{
    *lm = s > 0 ? L[s - 1] : -1;
    *lp = s < n - 1 ? L[s] : -1;
}

/* Nodos que empiezan en la posición s (ver el comentario del principio). */
__global__ void count_kernel(int n, const int *L, int *count)
{
    int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= n)
        return;
    int lm, lp;
    neighbours(n, L, s, &lm, &lp);
    int internal = max(0, min(lp, MAX_LEVEL - 1) - lm);
    count[s] = internal + (lm != MAX_LEVEL ? 1 : 0);
}

/* Fin (exclusivo) de la celda de nivel l que empieza en s: primera posición
 * cuya clave tiene otro prefijo de 3·l bits. Búsqueda binaria. */
__device__ static int cell_end(int n, const uint64_t *keys, int s, int level)
{
    int shift = 3 * (MAX_LEVEL - level);  /* 63 para la raíz: prefijo vacío */
    uint64_t prefix = keys[s] >> shift;
    int lo = s + 1, hi = n;
    while (lo < hi) {
        int mid = (lo + hi) >> 1;
        if ((keys[mid] >> shift) == prefix)
            lo = mid + 1;
        else
            hi = mid;
    }
    return lo;
}

/* Datos de cada nodo k:
 *   info[k] = (start, end, skip, hoja)  partículas [start, end) en orden de
 *             Morton; skip = siguiente nodo fuera del subárbol
 *   level[k]                            nivel (0 = raíz) */
__global__ void nodes_kernel(int n, const uint64_t *keys, const int *L, const int *offset,
                             int total, int4 *info, int *level)
{
    int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= n)
        return;
    int lm, lp;
    neighbours(n, L, s, &lm, &lp);
    int k = offset[s];
    int top = min(lp, MAX_LEVEL - 1);
    for (int l = lm + 1; l <= top; l++, k++) {
        int e = cell_end(n, keys, s, l);
        info[k] = make_int4(s, e, e < n ? offset[e] : total, 0);
        level[k] = l;
    }
    if (lm != MAX_LEVEL) {
        int l = min(max(lm, lp) + 1, MAX_LEVEL);
        int e = (lp == MAX_LEVEL) ? cell_end(n, keys, s, MAX_LEVEL) : s + 1;
        info[k] = make_int4(s, e, e < n ? offset[e] : total, 1);
        level[k] = l;
    }
}

/* ---- Masa y centro de masa: sumas prefijas -------------------------------- */

struct Moment {
    double m, mx, my, mz;  /* masa y momento (coordenadas relativas al centro) */
};

struct MomentSum {
    __host__ __device__ Moment operator()(const Moment &a, const Moment &b) const
    {
        Moment c = {a.m + b.m, a.mx + b.mx, a.my + b.my, a.mz + b.mz};
        return c;
    }
};

__global__ void moment_kernel(int n, ParticleArrays p, Cube c, Moment *w)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    double m = p.m[i];
    w[i] = Moment{m, m * (p.x[i] - c.cx), m * (p.y[i] - c.cy), m * (p.z[i] - c.cz)};
}

/* Para el recorrido: com[k] = (centro de masa relativo al centro, masa) y
 * size[k] = lado del cubo, en float. */
__global__ void com_kernel(int total, const int4 *info, const int *level, const Moment *prefix,
                           double root_size, float4 *com, float *size)
{
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= total)
        return;
    int4 nd = info[k];
    Moment hi = prefix[nd.y - 1];
    Moment lo = nd.x > 0 ? prefix[nd.x - 1] : Moment{0.0, 0.0, 0.0, 0.0};
    double m = hi.m - lo.m;
    com[k] = make_float4((float)((hi.mx - lo.mx) / m), (float)((hi.my - lo.my) / m),
                         (float)((hi.mz - lo.mz) / m), (float)m);
    size[k] = (float)ldexp(root_size, -level[k]);
}

/* ---- Recorrido ------------------------------------------------------------ */

struct TreeView {
    const int4 *info;
    const float4 *com;
    const float *size;
    int n_nodes;
};

/* Acumulador de la aceleración en float con suma compensada (Kahan): c
 * guarda lo que se perdió al redondear cada suma. Sin compensación, en las
 * partículas cuya fuerza neta es pequeña frente a sus términos (se cancelan)
 * el error relativo pasaba de 1e-5 (D9, T5). Cuesta 3 sumas más por
 * componente, todas en float. */
struct Accum {
    float x, y, z, cx, cy, cz;
};

__device__ __forceinline__ void kahan_add(float v, float &sum, float &comp)
{
    float y = v - comp;
    float t = sum + y;
    comp = (t - sum) - y;
    sum = t;
}

/* Suma la atracción de una masa m en (x, y, z) (SPEC.md §3). */
__device__ __forceinline__ void interact(float4 pi, float x, float y, float z, float m, float eps2,
                                         Accum &a)
{
    float dx = x - pi.x, dy = y - pi.y, dz = z - pi.z;
    float r2 = dx * dx + dy * dy + dz * dz + eps2;
    float inv = rsqrtf(r2);
    float f = (float)G * m * inv * inv * inv;
    kahan_add(f * dx, a.x, a.cx);
    kahan_add(f * dy, a.y, a.cy);
    kahan_add(f * dz, a.z, a.cz);
}

/* Hoja: suma directa con sus partículas, excepto la propia i. */
__device__ __forceinline__ int leaf_sum(int4 nd, int i, float4 pi, const float4 *__restrict__ pos,
                                        float eps2, Accum &a)
{
    int count = 0;
    for (int q = nd.x; q < nd.y; q++) {
        if (q == i)
            continue;
        float4 pj = pos[q];
        interact(pi, pj.x, pj.y, pj.z, pj.w, eps2, a);
        count++;
    }
    return count;
}

/* Criterio de la SPEC (§4, D4, D5): la celda que contiene a i se abre; las
 * demás se aceptan si size < theta·d, con d la distancia al centro de masa. */
__device__ __forceinline__ bool accept(const TreeView &t, int k, int4 nd, int i, float4 pi,
                                       float theta, float4 &c)
{
    if (nd.x <= i && i < nd.y)
        return false;
    c = t.com[k];
    float dx = c.x - pi.x, dy = c.y - pi.y, dz = c.z - pi.z;
    return t.size[k] < theta * sqrtf(dx * dx + dy * dy + dz * dz);
}

/* Partícula (posición en orden de Morton) que procesa el hilo t. */
__device__ __forceinline__ int target_of(int t, const int *target) { return target ? target[t] : t; }

/* STRATEGY_THREAD: un hilo por partícula; cada uno recorre el árbol solo.
 * Sin pila: abrir = pasar al nodo k + 1; aceptar o terminar una hoja = saltar
 * a skip(k). */
__global__ void force_thread_kernel(int n, const int *target, const float4 *__restrict__ pos,
                                    TreeView t, float eps2, float theta,
                                    double *ax_out, double *ay_out, double *az_out, int *inter)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n)
        return;
    int i = target_of(tid, target);
    float4 pi = pos[i];
    Accum a = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    int count = 0;
    int k = 0;
    while (k < t.n_nodes) {
        int4 nd = t.info[k];
        float4 c;
        if (nd.w) {
            count += leaf_sum(nd, i, pi, pos, eps2, a);
            k = nd.z;
        } else if (accept(t, k, nd, i, pi, theta, c)) {
            interact(pi, c.x, c.y, c.z, c.w, eps2, a);
            count++;
            k = nd.z;
        } else {
            k++;
        }
    }
    ax_out[i] = a.x;
    ay_out[i] = a.y;
    az_out[i] = a.z;
    inter[i] = count;
}

/* STRATEGY_WARP: los 32 hilos del warp avanzan juntos por el preorden. Cada
 * hilo guarda `wait`, el primer nodo que vuelve a necesitar (después de
 * aceptar una celda o terminar una hoja, el skip de ese nodo). En el nodo k
 * participan los hilos con wait <= k; si alguno lo abre, el warp baja a
 * k + 1; si no, salta a skip(k). Cada hilo hace exactamente las mismas
 * interacciones y en el mismo orden que en STRATEGY_THREAD (mismo resultado,
 * bit a bit), pero todos leen el mismo nodo a la vez y no divergen. */
__global__ void force_warp_kernel(int n, const int *target, const float4 *__restrict__ pos,
                                  TreeView t, float eps2, float theta,
                                  double *ax_out, double *ay_out, double *az_out, int *inter)
{
    const unsigned FULL = 0xffffffffu;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    bool valid = tid < n;
    if (!__any_sync(FULL, valid))
        return;  /* warp entero fuera de rango */
    int i = valid ? target_of(tid, target) : 0;
    float4 pi = valid ? pos[i] : make_float4(0.f, 0.f, 0.f, 0.f);
    int wait = valid ? 0 : INT_MAX;  /* los hilos sobrantes no participan nunca */
    Accum a = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    int count = 0;
    int k = 0;
    while (k < t.n_nodes) {  /* k es igual en todo el warp */
        int4 nd = t.info[k];
        bool open = false;
        if (wait <= k) {
            float4 c;
            if (nd.w) {
                count += leaf_sum(nd, i, pi, pos, eps2, a);
                wait = nd.z;
            } else if (accept(t, k, nd, i, pi, theta, c)) {
                interact(pi, c.x, c.y, c.z, c.w, eps2, a);
                count++;
                wait = nd.z;
            } else {
                open = true;
            }
        }
        k = __any_sync(FULL, open) ? k + 1 : nd.z;
    }
    if (valid) {
        ax_out[i] = a.x;
        ay_out[i] = a.y;
        az_out[i] = a.z;
        inter[i] = count;
    }
}

/* target[id[q]] = q: el hilo t procesa la partícula t del archivo. */
__global__ void input_order_kernel(int n, const int *id, int *target)
{
    int q = blockIdx.x * blockDim.x + threadIdx.x;
    if (q < n)
        target[id[q]] = q;
}

/* ---- Integración (leapfrog KDK, SPEC.md §5) -------------------------------- */

/* v += a·h y, si dt > 0, x += v·dt. */
__global__ void kick_drift_kernel(int n, ParticleArrays p, const double *ax, const double *ay,
                                  const double *az, double h, double dt)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    double vx = p.vx[i] + ax[i] * h, vy = p.vy[i] + ay[i] * h, vz = p.vz[i] + az[i] * h;
    p.vx[i] = vx;
    p.vy[i] = vy;
    p.vz[i] = vz;
    if (dt > 0.0) {
        p.x[i] += vx * dt;
        p.y[i] += vy * dt;
        p.z[i] += vz * dt;
    }
}

/* ---- Energía (SPEC.md §3) -------------------------------------------------- */

struct Kinetic {
    double K, px, py, pz;
};

struct KineticOfParticle {
    ParticleArrays p;
    __host__ __device__ Kinetic operator()(int i) const
    {
        double m = p.m[i];
        double v2 = p.vx[i] * p.vx[i] + p.vy[i] * p.vy[i] + p.vz[i] * p.vz[i];
        Kinetic k = {0.5 * m * v2, m * p.vx[i], m * p.vy[i], m * p.vz[i]};
        return k;
    }
};

struct KineticSum {
    __host__ __device__ Kinetic operator()(const Kinetic &a, const Kinetic &b) const
    {
        Kinetic c = {a.K + b.K, a.px + b.px, a.py + b.py, a.pz + b.pz};
        return c;
    }
};

/* pos4 = (x − c, m) en float con las posiciones actuales. Cualquier origen
 * sirve para las diferencias; se usa el centro del último cubo raíz. */
__global__ void pos4_kernel(int n, ParticleArrays p, Cube c, float4 *pos4)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        pos4[i] = make_float4((float)(p.x[i] - c.cx), (float)(p.y[i] - c.cy), (float)(p.z[i] - c.cz),
                              (float)p.m[i]);
}

/* Potencial por suma directa O(N²) en bloques de memoria compartida (D10):
 * cada par en float (como el recorrido), cada bloque de 256 pares se suma en
 * float y el total de cada partícula en double. partial[b] = Σ m_i Φ_i del
 * bloque b; U = ½ Σ_b partial[b]. */
__global__ void potential_kernel(int n, const float4 *__restrict__ pos, float eps2, double *partial)
{
    __shared__ float4 tile[THREADS];
    __shared__ double block_sum[THREADS];
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    float4 pi = i < n ? pos[i] : make_float4(0.f, 0.f, 0.f, 0.f);
    double phi = 0.0;
    for (int base = 0; base < n; base += THREADS) {
        int j = base + threadIdx.x;
        tile[threadIdx.x] = j < n ? pos[j] : make_float4(0.f, 0.f, 0.f, 0.f);
        __syncthreads();
        float part = 0.f;
        int count = min(THREADS, n - base);
        for (int q = 0; q < count; q++) {
            if (base + q == i)
                continue;  /* el término j = i se excluye (SPEC.md §3) */
            float4 pj = tile[q];
            float dx = pj.x - pi.x, dy = pj.y - pi.y, dz = pj.z - pi.z;
            part += pj.w * rsqrtf(dx * dx + dy * dy + dz * dz + eps2);
        }
        phi += (double)part;
        __syncthreads();
    }
    block_sum[threadIdx.x] = i < n ? -G * (double)pi.w * phi : 0.0;
    __syncthreads();
    for (int stride = THREADS / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride)
            block_sum[threadIdx.x] += block_sum[threadIdx.x + stride];
        __syncthreads();
    }
    if (threadIdx.x == 0)
        partial[blockIdx.x] = block_sum[0];
}

/* ---- Simulación ------------------------------------------------------------ */

enum Phase { PH_BBOX, PH_SORT, PH_BUILD, PH_COM, PH_FORCE, PH_INTEGRATE, N_PHASES };
static const char *PHASE_NAMES[N_PHASES] = {"bbox", "sort", "build", "com", "force", "integrate"};

struct Options {
    const char *input = NULL, *out = "out/run", *machine = "colab";
    int steps = 100, energy_every = 10, dump_acc = 0, rep = 0, workers = 1;
    double dt = 1e-3, eps = 0.01, theta = THETA_DEFAULT;
    Strategy strategy = STRATEGY_DEFAULT;
    Assign assign = ASSIGN_DEFAULT;
    int block = BLOCK_DEFAULT;
};

struct Simulation {
    int n;
    Options opt;
    /* Partículas (orden de Morton del último ordenamiento) y copia para
     * reordenar. */
    thrust::device_vector<double> x, y, z, vx, vy, vz, m, x2, y2, z2, vx2, vy2, vz2, m2;
    thrust::device_vector<int> id, id2;
    thrust::device_vector<double> ax, ay, az;
    thrust::device_vector<int> inter, perm, target;
    thrust::device_vector<uint64_t> keys;
    thrust::device_vector<float4> pos4;
    /* Árbol */
    thrust::device_vector<int> L, count, offset, level;
    thrust::device_vector<int4> info;
    thrust::device_vector<Moment> moments;
    thrust::device_vector<float4> com;
    thrust::device_vector<float> size;
    thrust::device_vector<double> partial;
    int n_nodes = 0;
    Cube cube;
    cudaEvent_t ev[N_PHASES + 1];

    ParticleArrays arrays()
    {
        return ParticleArrays{raw(x), raw(y), raw(z), raw(vx), raw(vy), raw(vz), raw(m), raw(id)};
    }
    ParticleArrays spare()
    {
        return ParticleArrays{raw(x2), raw(y2), raw(z2), raw(vx2), raw(vy2), raw(vz2), raw(m2), raw(id2)};
    }

    Simulation(const Particles &p, const Options &o) : n(p.n), opt(o)
    {
        x.assign(p.x, p.x + n); y.assign(p.y, p.y + n); z.assign(p.z, p.z + n);
        vx.assign(p.vx, p.vx + n); vy.assign(p.vy, p.vy + n); vz.assign(p.vz, p.vz + n);
        m.assign(p.m, p.m + n);
        id.resize(n);
        thrust::sequence(id.begin(), id.end());
        for (auto *v : {&x2, &y2, &z2, &vx2, &vy2, &vz2, &m2, &ax, &ay, &az})
            v->resize(n);
        id2.resize(n); inter.resize(n); perm.resize(n); target.resize(n);
        keys.resize(n); pos4.resize(n); count.resize(n); offset.resize(n);
        L.resize(n > 1 ? n - 1 : 1);
        moments.resize(n);
        partial.resize(blocks_for(n, THREADS));
        for (auto &e : ev)
            CUDA_CHECK(cudaEventCreate(&e));
    }
    ~Simulation()
    {
        for (auto &e : ev)
            cudaEventDestroy(e);
    }

    void bbox()
    {
        BoxOfParticle f{raw(x), raw(y), raw(z)};
        Box init;  /* la primera partícula (copia de 3 valores desde la GPU) */
        double first[3] = {x[0], y[0], z[0]};
        for (int d = 0; d < 3; d++)
            init.lo[d] = init.hi[d] = first[d];
        Box b = thrust::transform_reduce(thrust::device, thrust::counting_iterator<int>(0),
                                         thrust::counting_iterator<int>(n), f, init, BoxUnion());
        cube = cube_from_box(b);
    }

    void sort()
    {
        int nb = blocks_for(n, THREADS);
        keys_kernel<<<nb, THREADS>>>(n, raw(x), raw(y), raw(z), cube, raw(keys), raw(perm));
        KERNEL_CHECK();
        thrust::sort_by_key(keys.begin(), keys.end(), perm.begin());
        reorder_kernel<<<nb, THREADS>>>(n, raw(perm), arrays(), spare(), cube, raw(pos4));
        KERNEL_CHECK();
        x.swap(x2); y.swap(y2); z.swap(z2); vx.swap(vx2); vy.swap(vy2); vz.swap(vz2);
        m.swap(m2); id.swap(id2);
    }

    void build()
    {
        int nb = blocks_for(n, THREADS);
        if (n > 1) {
            common_kernel<<<blocks_for(n - 1, THREADS), THREADS>>>(n, raw(keys), raw(L));
            KERNEL_CHECK();
        }
        count_kernel<<<nb, THREADS>>>(n, raw(L), raw(count));
        KERNEL_CHECK();
        thrust::exclusive_scan(count.begin(), count.end(), offset.begin());
        int last_offset = offset[n - 1], last_count = count[n - 1];
        n_nodes = last_offset + last_count;
        if ((int)info.size() < n_nodes) {
            info.resize(n_nodes); level.resize(n_nodes); com.resize(n_nodes); size.resize(n_nodes);
        }
        nodes_kernel<<<nb, THREADS>>>(n, raw(keys), raw(L), raw(offset), n_nodes, raw(info), raw(level));
        KERNEL_CHECK();
    }

    void centres_of_mass()
    {
        moment_kernel<<<blocks_for(n, THREADS), THREADS>>>(n, arrays(), cube, raw(moments));
        KERNEL_CHECK();
        thrust::inclusive_scan(moments.begin(), moments.end(), moments.begin(), MomentSum());
        com_kernel<<<blocks_for(n_nodes, THREADS), THREADS>>>(n_nodes, raw(info), raw(level),
                                                             raw(moments), cube.size, raw(com), raw(size));
        KERNEL_CHECK();
    }

    void force()
    {
        const int *tgt = NULL;
        if (opt.assign == ASSIGN_INPUT) {
            input_order_kernel<<<blocks_for(n, THREADS), THREADS>>>(n, raw(id), raw(target));
            KERNEL_CHECK();
            tgt = raw(target);
        }
        TreeView t{raw(info), raw(com), raw(size), n_nodes};
        float eps2 = (float)(opt.eps * opt.eps), theta = (float)opt.theta;
        int nb = blocks_for(n, opt.block);
        if (opt.strategy == STRATEGY_WARP)
            force_warp_kernel<<<nb, opt.block>>>(n, tgt, raw(pos4), t, eps2, theta,
                                                 raw(ax), raw(ay), raw(az), raw(inter));
        else
            force_thread_kernel<<<nb, opt.block>>>(n, tgt, raw(pos4), t, eps2, theta,
                                                   raw(ax), raw(ay), raw(az), raw(inter));
        KERNEL_CHECK();
    }

    /* Una evaluación A(x) completa. Con times != NULL acumula el tiempo de
     * cada fase medido con cudaEvent. */
    void evaluate(double *times)
    {
        CUDA_CHECK(cudaEventRecord(ev[PH_BBOX]));
        bbox();
        CUDA_CHECK(cudaEventRecord(ev[PH_SORT]));
        sort();
        CUDA_CHECK(cudaEventRecord(ev[PH_BUILD]));
        build();
        CUDA_CHECK(cudaEventRecord(ev[PH_COM]));
        centres_of_mass();
        CUDA_CHECK(cudaEventRecord(ev[PH_FORCE]));
        force();
        CUDA_CHECK(cudaEventRecord(ev[PH_FORCE + 1]));
        CUDA_CHECK(cudaEventSynchronize(ev[PH_FORCE + 1]));
        if (times) {
            for (int ph = PH_BBOX; ph <= PH_FORCE; ph++) {
                float ms;
                CUDA_CHECK(cudaEventElapsedTime(&ms, ev[ph], ev[ph + 1]));
                times[ph] += 1e-3 * ms;
            }
        }
    }

    /* v += a·h (y x += v·dt si dt > 0), medido como integración. */
    void integrate(double h, double dt, double *times)
    {
        CUDA_CHECK(cudaEventRecord(ev[0]));
        kick_drift_kernel<<<blocks_for(n, THREADS), THREADS>>>(n, arrays(), raw(ax), raw(ay), raw(az), h, dt);
        KERNEL_CHECK();
        CUDA_CHECK(cudaEventRecord(ev[1]));
        CUDA_CHECK(cudaEventSynchronize(ev[1]));
        float ms;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev[0], ev[1]));
        times[PH_INTEGRATE] += 1e-3 * ms;
    }

    long long total_interactions()
    {
        return thrust::reduce(inter.begin(), inter.end(), 0LL, thrust::plus<long long>());
    }

    /* K, U, E y momento lineal. pos4 se recalcula porque la integración
     * movió las partículas desde el último ordenamiento. */
    void energy(double out[6])
    {
        Kinetic k = thrust::transform_reduce(thrust::device, thrust::counting_iterator<int>(0),
                                             thrust::counting_iterator<int>(n), KineticOfParticle{arrays()},
                                             Kinetic{0, 0, 0, 0}, KineticSum());
        int nb = blocks_for(n, THREADS);
        pos4_kernel<<<nb, THREADS>>>(n, arrays(), cube, raw(pos4));
        KERNEL_CHECK();
        potential_kernel<<<nb, THREADS>>>(n, raw(pos4), (float)(opt.eps * opt.eps), raw(partial));
        KERNEL_CHECK();
        double U = 0.5 * thrust::reduce(partial.begin(), partial.begin() + nb, 0.0);
        out[0] = k.K; out[1] = U; out[2] = k.K + U; out[3] = k.px; out[4] = k.py; out[5] = k.pz;
    }

    /* Copia a la CPU en el orden original del archivo. */
    void download(thrust::device_vector<double> &src, std::vector<double> &dst)
    {
        thrust::host_vector<double> h = src;
        thrust::host_vector<int> hid = id;
        dst.resize(n);
        for (int q = 0; q < n; q++)
            dst[hid[q]] = h[q];
    }
};

/* ---- Entrada/salida y main ------------------------------------------------- */

static void usage(void)
{
    puts("Uso: bh_cuda --input ARCHIVO [opciones]\n"
         "  --steps N          pasos de tiempo (100)\n"
         "  --dt X             paso de tiempo (1e-3)\n"
         "  --eps X            suavizado (0.01)\n"
         "  --theta X          criterio de apertura (0.5)\n"
         "  --energy-every K   registrar la energia cada K pasos; 0 la desactiva (10)\n"
         "  --dump-acc         escribir las aceleraciones del paso 0\n"
         "  --out PREFIJO      prefijo de las salidas (out/run)\n"
         "  --strategy S       warp | thread: reparto del recorrido (warp)\n"
         "  --block N          hilos por bloque del recorrido, multiplo de 32 (128)\n"
         "  --assign A         morton | input: particula de cada hilo (morton)\n"
         "  --machine NOMBRE   nombre de la maquina para el CSV de tiempos (colab)\n"
         "  --rep K            numero de repeticion para el CSV de tiempos (0)\n"
         "  --workers N        se acepta por compatibilidad; en CUDA no aplica");
}

static int parse_options(int argc, char **argv, Options *o)
{
    static struct option long_opts[] = {
        {"input", required_argument, 0, 'i'},  {"steps", required_argument, 0, 's'},
        {"dt", required_argument, 0, 'd'},     {"eps", required_argument, 0, 'e'},
        {"theta", required_argument, 0, 't'},  {"workers", required_argument, 0, 'w'},
        {"energy-every", required_argument, 0, 'k'}, {"dump-acc", no_argument, 0, 'a'},
        {"out", required_argument, 0, 'o'},    {"strategy", required_argument, 0, 'g'},
        {"block", required_argument, 0, 'b'},  {"assign", required_argument, 0, 'n'},
        {"machine", required_argument, 0, 'm'}, {"rep", required_argument, 0, 'r'},
        {"help", no_argument, 0, 'h'},         {0, 0, 0, 0}};
    int opt;
    while ((opt = getopt_long(argc, argv, "", long_opts, NULL)) != -1) {
        switch (opt) {
        case 'i': o->input = optarg; break;
        case 's': o->steps = atoi(optarg); break;
        case 'd': o->dt = atof(optarg); break;
        case 'e': o->eps = atof(optarg); break;
        case 't': o->theta = atof(optarg); break;
        case 'w': o->workers = atoi(optarg); break;
        case 'k': o->energy_every = atoi(optarg); break;
        case 'a': o->dump_acc = 1; break;
        case 'o': o->out = optarg; break;
        case 'm': o->machine = optarg; break;
        case 'r': o->rep = atoi(optarg); break;
        case 'b': o->block = atoi(optarg); break;
        case 'g':
            if (strcmp(optarg, "warp") == 0) o->strategy = STRATEGY_WARP;
            else if (strcmp(optarg, "thread") == 0) o->strategy = STRATEGY_THREAD;
            else { fprintf(stderr, "--strategy desconocida: %s\n", optarg); return -1; }
            break;
        case 'n':
            if (strcmp(optarg, "morton") == 0) o->assign = ASSIGN_MORTON;
            else if (strcmp(optarg, "input") == 0) o->assign = ASSIGN_INPUT;
            else { fprintf(stderr, "--assign desconocido: %s\n", optarg); return -1; }
            break;
        case 'h': usage(); exit(0);
        default: usage(); return -1;
        }
    }
    if (!o->input) { fprintf(stderr, "falta --input\n"); usage(); return -1; }
    if (o->steps < 0 || o->dt <= 0 || o->eps < 0 || o->theta < 0) {
        fprintf(stderr, "parametros invalidos: steps >= 0, dt > 0, eps >= 0, theta >= 0\n");
        return -1;
    }
    if (o->block < 32 || o->block > 1024 || o->block % 32 != 0) {
        fprintf(stderr, "--block debe ser multiplo de 32 entre 32 y 1024\n");
        return -1;
    }
    if (o->workers != 1)
        fprintf(stderr, "aviso: --workers no aplica en CUDA; se ignora\n");
    return 0;
}

static void make_parent_dirs(const char *prefix)
{
    char path[4096];
    snprintf(path, sizeof(path), "%s", prefix);
    char *slash = strrchr(path, '/');
    if (!slash)
        return;
    *slash = '\0';
    for (char *c = path + 1; *c; c++) {
        if (*c == '/') {
            *c = '\0';
            mkdir(path, 0755);
            *c = '/';
        }
    }
    if (mkdir(path, 0755) != 0 && errno != EEXIST)
        perror(path);
}

static double energy_row(FILE *f, int step, double dt, Simulation &sim)
{
    double e[6];
    sim.energy(e);
    fprintf(f, "%d,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g\n", step, step * dt, e[0], e[1], e[2],
            e[3], e[4], e[5]);
    return e[2];
}

static const char *variant_name(const Options &o, char *buf, size_t len)
{
    snprintf(buf, len, "%s-b%d%s", o.strategy == STRATEGY_WARP ? "warp" : "thread", o.block,
             o.assign == ASSIGN_INPUT ? "-input" : "");
    return buf;
}

int main(int argc, char **argv)
{
    Options o;
    if (parse_options(argc, argv, &o) != 0)
        return 2;

    Particles p;
    char err[512];
    if (particles_read(o.input, &p, err, sizeof(err)) != 0) {
        fprintf(stderr, "%s\n", err);
        return 1;
    }
    const int n = p.n;
    make_parent_dirs(o.out);
    char path[4096];
    snprintf(path, sizeof(path), "%s_final.txt", o.out);
    FILE *probe = fopen(path, "w");
    if (!probe) {
        fprintf(stderr, "no se puede escribir %s: %s\n", path, strerror(errno));
        particles_free(&p);
        return 1;
    }
    fclose(probe);

    int device;
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDevice(&device));
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device));

    double times[N_PHASES] = {0};
    long long interactions = 0;
    double max_drift = 0.0;
    int max_nodes = 0;
    char variant[64];
    variant_name(o, variant, sizeof(variant));
    {
        Simulation sim(p, o);
        FILE *energy_file = NULL;
        double e0 = 0.0;
        if (o.energy_every > 0) {
            snprintf(path, sizeof(path), "%s_energy.csv", o.out);
            energy_file = fopen(path, "w");
            fprintf(energy_file, "step,t,K,U,E,px,py,pz\n");
        }

        /* a_0 = A(x_0): evaluación inicial, no se mide (D3). */
        sim.evaluate(NULL);
        if (o.dump_acc) {
            std::vector<double> hx, hy, hz;
            sim.download(sim.ax, hx);
            sim.download(sim.ay, hy);
            sim.download(sim.az, hz);
            snprintf(path, sizeof(path), "%s_acc.txt", o.out);
            vectors_write(path, n, hx.data(), hy.data(), hz.data());
        }
        if (energy_file)
            e0 = energy_row(energy_file, 0, o.dt, sim);

        const double half_dt = 0.5 * o.dt;
        for (int step = 1; step <= o.steps; step++) {
            sim.integrate(half_dt, o.dt, times);  /* v_{n+½} y x_{n+1} */
            sim.evaluate(times);                  /* a_{n+1} = A(x_{n+1}) */
            sim.integrate(half_dt, 0.0, times);   /* v_{n+1} */
            interactions += sim.total_interactions();
            if (sim.n_nodes > max_nodes)
                max_nodes = sim.n_nodes;
            if (energy_file && (step % o.energy_every == 0 || step == o.steps)) {
                double e = energy_row(energy_file, step, o.dt, sim);
                double drift_rel = fabs(e - e0) / fabs(e0);
                if (drift_rel > max_drift)
                    max_drift = drift_rel;
            }
        }
        if (o.steps == 0)
            max_nodes = sim.n_nodes;
        if (energy_file)
            fclose(energy_file);

        std::vector<double> buf;
        double *fields[7] = {p.x, p.y, p.z, p.vx, p.vy, p.vz, p.m};
        thrust::device_vector<double> *src[7] = {&sim.x, &sim.y, &sim.z, &sim.vx, &sim.vy, &sim.vz, &sim.m};
        for (int f = 0; f < 7; f++) {
            sim.download(*src[f], buf);
            memcpy(fields[f], buf.data(), (size_t)n * sizeof(double));
        }
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    snprintf(path, sizeof(path), "%s_final.txt", o.out);
    if (particles_write(path, &p) != 0)
        fprintf(stderr, "error al escribir %s\n", path);

    double total = 0.0;
    for (int ph = 0; ph < N_PHASES; ph++)
        total += times[ph];
    snprintf(path, sizeof(path), "%s_timing.csv", o.out);
    FILE *tf = fopen(path, "w");
    fprintf(tf, "version,variant,machine,N,theta,eps,dt,workers,rep,phase,seconds_total,steps\n");
    for (int ph = 0; ph <= N_PHASES; ph++)
        fprintf(tf, "cuda,%s,%s,%d,%g,%g,%g,1,%d,%s,%.6f,%d\n", variant, o.machine, n, o.theta, o.eps,
                o.dt, o.rep, ph < N_PHASES ? PHASE_NAMES[ph] : "total", ph < N_PHASES ? times[ph] : total,
                o.steps);
    fclose(tf);

    printf("GPU: %s (%d SM, cc %d.%d)\n", prop.name, prop.multiProcessorCount, prop.major, prop.minor);
    printf("N = %d, theta = %g, steps = %d, dt = %g, eps = %g\n", n, o.theta, o.steps, o.dt, o.eps);
    printf("recorrido: strategy = %s, block = %d, assign = %s; nodos (max) = %d\n",
           o.strategy == STRATEGY_WARP ? "warp" : "thread", o.block,
           o.assign == ASSIGN_INPUT ? "input" : "morton", max_nodes);
    if (o.steps > 0) {
        printf("interacciones por particula = %.1f, interacciones por segundo = %.3e\n",
               (double)interactions / ((double)n * o.steps),
               times[PH_FORCE] > 0 ? interactions / times[PH_FORCE] : 0.0);
        printf("tiempo por fase (cudaEvent, sin la evaluacion inicial):\n");
        printf("  ordenamiento  %.4f s  (bbox %.4f + claves y sort %.4f)\n",
               times[PH_BBOX] + times[PH_SORT], times[PH_BBOX], times[PH_SORT]);
        printf("  construccion  %.4f s  (arbol %.4f + centros de masa %.4f)\n",
               times[PH_BUILD] + times[PH_COM], times[PH_BUILD], times[PH_COM]);
        printf("  recorrido     %.4f s\n", times[PH_FORCE]);
        printf("  integracion   %.4f s\n", times[PH_INTEGRATE]);
        printf("  total         %.4f s  (%.3f ms por paso)\n", total, 1e3 * total / o.steps);
    }
    if (o.energy_every > 0)
        printf("max |E - E0| / |E0| = %.3e\n", max_drift);
    printf("salidas con prefijo %s\n", o.out);

    particles_free(&p);
    return 0;
}
