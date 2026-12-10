/*
 * Barnes–Hut con MPI: simulación completa (SPEC.md §1, §2 y §5).
 *
 *   mpirun -np 4 ./bin/bh_mpi --input data/uniform_20000.txt --out out/mpi_20000
 *
 * Mismos parámetros y salidas que las demás versiones. --workers se acepta
 * por compatibilidad, pero el número de procesos lo fija mpirun -np.
 * Parámetros adicionales (no están en la SPEC; propios de esta versión):
 *   --balance cost|count   peso de cada partícula al cortar la curva de
 *                          Morton: interacciones del paso anterior + 1, o 1
 *   --machine NOMBRE  --rep K   solo para el CSV de tiempos
 *
 * Diseño: decomp.h (partición) y let.h (árbol esencial local).
 * Solo se usan colectivas, en el mismo orden en todos los ranks; los errores
 * de lectura y de escritura se deciden en el rank 0 y se difunden antes de
 * cualquier otra comunicación.
 */
#define _POSIX_C_SOURCE 200809L

#include <errno.h>
#include <getopt.h>
#include <math.h>
#include <mpi.h>
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#include "../core/integrate.h"
#include "../core/octree.h"
#include "../core/particles.h"
#include "decomp.h"
#include "let.h"
#include "timer.h"

#define G 1.0

typedef struct {
    const char *input, *out, *machine;
    int steps, workers, energy_every, dump_acc, rep, use_cost;
    double dt, eps, theta;
} Options;

typedef struct {
    MPI_Comm comm;
    int P, me;
    Options o;
    LocalSet s;
    KeyWork kw;
    Octree tree;
    LetTree let;
    uint64_t *split;
    double *ax, *ay, *az;
    int acc_cap;
    PhaseTimer timer;
    /* Acumulados de este rank en los pasos medidos (sin la evaluación inicial). */
    double force_seconds;
    long long interactions, bytes, let_nodes, branches_all;
} State;

static void usage(void)
{
    puts("Uso: mpirun -np P bh_mpi --input ARCHIVO [opciones]\n"
         "  --steps N          pasos de tiempo (100)\n"
         "  --dt X             paso de tiempo (1e-3)\n"
         "  --eps X            suavizado (0.01)\n"
         "  --theta X          criterio de apertura (0.5)\n"
         "  --workers N        se acepta por compatibilidad; los procesos los fija mpirun -np\n"
         "  --energy-every K   registrar la energia cada K pasos; 0 la desactiva (10)\n"
         "  --dump-acc         escribir las aceleraciones del paso 0\n"
         "  --out PREFIJO      prefijo de las salidas (out/run)\n"
         "  --balance B        cost | count: peso de cada particula al repartir (cost)\n"
         "  --machine NOMBRE   nombre de la maquina para el CSV de tiempos (local)\n"
         "  --rep K            numero de repeticion para el CSV de tiempos (0)");
}

/* Todos los ranks leen las opciones; solo el 0 escribe mensajes.
 * Devuelve 0 si son válidas, 1 si se pidió --help y -1 si hay un error. */
static int parse_options(int argc, char **argv, Options *o, int me)
{
    *o = (Options){NULL, "out/run", "local", 100, 0, 10, 0, 0, 1, 1e-3, 0.01, 0.5};
    static struct option long_opts[] = {
        {"input", required_argument, 0, 'i'},  {"steps", required_argument, 0, 's'},
        {"dt", required_argument, 0, 'd'},     {"eps", required_argument, 0, 'e'},
        {"theta", required_argument, 0, 't'},  {"workers", required_argument, 0, 'w'},
        {"energy-every", required_argument, 0, 'k'}, {"dump-acc", no_argument, 0, 'a'},
        {"out", required_argument, 0, 'o'},    {"balance", required_argument, 0, 'b'},
        {"machine", required_argument, 0, 'm'}, {"rep", required_argument, 0, 'r'},
        {"help", no_argument, 0, 'h'},         {0, 0, 0, 0}};

    opterr = (me == 0);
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
        case 'b':
            if (strcmp(optarg, "cost") == 0) o->use_cost = 1;
            else if (strcmp(optarg, "count") == 0) o->use_cost = 0;
            else { if (me == 0) fprintf(stderr, "--balance desconocido: %s\n", optarg); return -1; }
            break;
        case 'h': if (me == 0) usage(); return 1;
        default: if (me == 0) usage(); return -1;
        }
    }
    if (!o->input) {
        if (me == 0) { fprintf(stderr, "falta --input\n"); usage(); }
        return -1;
    }
    if (o->steps < 0 || o->dt <= 0 || o->eps < 0 || o->theta < 0) {
        if (me == 0) fprintf(stderr, "parametros invalidos: steps >= 0, dt > 0, eps >= 0, theta >= 0\n");
        return -1;
    }
    return 0;
}

/* Crea la carpeta del prefijo de salida (como mkdir -p). */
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
    mkdir(path, 0755);
}

/* ---- Fuerzas: una evaluación completa A(x) --------------------------------- */

static void evaluate(State *st)
{
    PhaseTimer *tm = &st->timer;

    phase_begin(tm, PH_BBOX);
    RootCube cube = global_root_cube(&st->s.p, st->comm);
    phase_end(tm);

    phase_begin(tm, PH_SORT);
    sort_local(&st->s, cube, &st->kw);
    find_splitters(&st->s, &st->kw, st->o.use_cost, st->split, st->comm);
    phase_end(tm);

    phase_begin(tm, PH_COMM);
    long long bytes = migrate(&st->s, &st->kw, st->split, st->comm);
    phase_end(tm);

    const int n = st->s.p.n;
    phase_begin(tm, PH_BUILD);
    octree_free(&st->tree);
    octree_init(&st->tree, n);
    if (n > 0)
        octree_build_in_cube(&st->tree, &st->s.p, cube, NULL);
    phase_end(tm);

    LetStats ls = let_build(&st->let, &st->tree, &st->s.p, cube, st->o.theta, tm, st->comm);

    if (n > st->acc_cap) {
        st->acc_cap = n + n / 4;
        st->ax = realloc(st->ax, (size_t)st->acc_cap * sizeof(double));
        st->ay = realloc(st->ay, (size_t)st->acc_cap * sizeof(double));
        st->az = realloc(st->az, (size_t)st->acc_cap * sizeof(double));
    }

    phase_begin(tm, PH_FORCE);
    double t0 = MPI_Wtime();
    if (n > 0)  /* el costo de la próxima partición son estas interacciones */
        let_accelerations(&st->let, &st->tree, &st->s.p, st->o.eps, st->o.theta,
                          st->ax, st->ay, st->az, st->s.cost);
    double force_seconds = MPI_Wtime() - t0;  /* solo cálculo: mide el desbalance */
    phase_end(tm);

    if (tm->active) {
        st->force_seconds += force_seconds;
        for (int i = 0; i < n; i++)
            st->interactions += st->s.cost[i];
        st->bytes += bytes + ls.bytes;
        st->let_nodes += ls.let_nodes;
        st->branches_all += ls.branches_all;
    }
}

/* ---- Energía (diagnóstico, no se mide) ------------------------------------ */

/* K y momento con reducciones; U = −G/2 Σ_i m_i Σ_{j≠i} m_j / sqrt(r² + ε²):
 * cada rank calcula sus i contra todas las j, así que reúne las posiciones y
 * masas de todos (solo partículas, no el árbol, y solo en los pasos con
 * energía). */
static Energy energy_mpi(const State *st)
{
    const Particles *p = &st->s.p;
    const int n = p->n;
    const double eps2 = st->o.eps * st->o.eps;
    double local[5] = {0, 0, 0, 0, 0};  /* K, px, py, pz, Σ m_i m_j / r */
    for (int i = 0; i < n; i++) {
        double v2 = p->vx[i] * p->vx[i] + p->vy[i] * p->vy[i] + p->vz[i] * p->vz[i];
        local[0] += 0.5 * p->m[i] * v2;
        local[1] += p->m[i] * p->vx[i];
        local[2] += p->m[i] * p->vy[i];
        local[3] += p->m[i] * p->vz[i];
    }

    int *count = malloc((size_t)st->P * sizeof(int)), *displ = malloc((size_t)st->P * sizeof(int));
    int n4 = 4 * n;
    MPI_Allgather(&n4, 1, MPI_INT, count, 1, MPI_INT, st->comm);
    int total = 0;
    for (int r = 0; r < st->P; r++) {
        displ[r] = total;
        total += count[r];
    }
    double *mine = malloc((size_t)(n4 > 0 ? n4 : 1) * sizeof(double));
    double *all = malloc((size_t)total * sizeof(double));
    for (int i = 0; i < n; i++) {
        mine[4 * i] = p->x[i];
        mine[4 * i + 1] = p->y[i];
        mine[4 * i + 2] = p->z[i];
        mine[4 * i + 3] = p->m[i];
    }
    MPI_Allgatherv(mine, n4, MPI_DOUBLE, all, count, displ, MPI_DOUBLE, st->comm);

    const int N = total / 4, first = displ[st->me] / 4;
    for (int i = 0; i < n; i++) {
        double ui = 0.0;
        for (int j = 0; j < N; j++) {
            if (j == first + i)
                continue;
            double dx = all[4 * j] - p->x[i], dy = all[4 * j + 1] - p->y[i], dz = all[4 * j + 2] - p->z[i];
            ui += all[4 * j + 3] / sqrt(dx * dx + dy * dy + dz * dz + eps2);
        }
        local[4] += p->m[i] * ui;
    }
    double g[5];
    MPI_Allreduce(local, g, 5, MPI_DOUBLE, MPI_SUM, st->comm);
    free(count); free(displ); free(mine); free(all);

    Energy e;
    e.K = g[0];
    e.U = -0.5 * G * g[4];
    e.E = e.K + e.U;
    e.px = g[1];
    e.py = g[2];
    e.pz = g[3];
    return e;
}

/* ---- Reunir resultados en el rank 0, en orden original --------------------- */

/* out (solo en el rank 0) recibe width valores por partícula: out[id·width + c]. */
static void gather_ordered(const State *st, int width, double *const *cols, long long N, double *out)
{
    const int n = st->s.p.n, rec = width + 1;
    double *buf = malloc((size_t)(n > 0 ? n * rec : 1) * sizeof(double));
    for (int i = 0; i < n; i++) {
        buf[i * rec] = (double)st->s.id[i];
        for (int c = 0; c < width; c++)
            buf[i * rec + c + 1] = cols[c][i];
    }
    int sendn = n * rec;
    int *count = NULL, *displ = NULL;
    double *all = NULL;
    if (st->me == 0) {
        count = malloc((size_t)st->P * sizeof(int));
        displ = malloc((size_t)st->P * sizeof(int));
    }
    MPI_Gather(&sendn, 1, MPI_INT, count, 1, MPI_INT, 0, st->comm);
    if (st->me == 0) {
        int total = 0;
        for (int r = 0; r < st->P; r++) {
            displ[r] = total;
            total += count[r];
        }
        all = malloc((size_t)total * sizeof(double));
    }
    MPI_Gatherv(buf, sendn, MPI_DOUBLE, all, count, displ, MPI_DOUBLE, 0, st->comm);
    if (st->me == 0) {
        for (long long k = 0; k < N; k++) {
            const double *r = all + k * rec;
            long long id = (long long)r[0];
            for (int c = 0; c < width; c++)
                out[id * width + c] = r[c + 1];
        }
    }
    free(buf); free(count); free(displ); free(all);
}

static Energy energy_row(FILE *f, int step, const State *st)
{
    Energy e = energy_mpi(st);
    if (f)
        fprintf(f, "%d,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g\n",
                step, step * st->o.dt, e.K, e.U, e.E, e.px, e.py, e.pz);
    return e;
}

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);
    State st;
    memset(&st, 0, sizeof(st));
    st.comm = MPI_COMM_WORLD;
    MPI_Comm_size(st.comm, &st.P);
    MPI_Comm_rank(st.comm, &st.me);
    st.timer.comm = st.comm;
    omp_set_num_threads(1);  /* versión MPI pura: un hilo por proceso */

    int status = parse_options(argc, argv, &st.o, st.me);
    if (status != 0) {
        MPI_Finalize();
        return status > 0 ? 0 : 2;
    }
    const Options *o = &st.o;
    if (st.me == 0 && o->workers > 0 && o->workers != st.P)
        fprintf(stderr, "aviso: --workers %d ignorado; se usan los %d procesos de mpirun\n", o->workers, st.P);

    /* Lectura y comprobación de la salida en el rank 0; el resultado se
     * difunde antes de cualquier otra comunicación (nadie queda esperando). */
    Particles all = {0};
    long long N = -1;
    char path[4096];
    if (st.me == 0) {
        char err[512];
        if (particles_read(o->input, &all, err, sizeof(err)) != 0) {
            fprintf(stderr, "%s\n", err);
        } else {
            make_parent_dirs(o->out);
            snprintf(path, sizeof(path), "%s_final.txt", o->out);
            FILE *probe = fopen(path, "w");
            if (!probe)
                fprintf(stderr, "no se puede escribir %s: %s\n", path, strerror(errno));
            else {
                fclose(probe);
                N = all.n;
            }
        }
    }
    MPI_Bcast(&N, 1, MPI_LONG_LONG, 0, st.comm);
    if (N < 0) {
        particles_free(&all);
        MPI_Finalize();
        return 1;
    }

    /* Reparto inicial en bloques contiguos; la primera evaluación ya
     * redistribuye por la curva de Morton. */
    int *count = malloc((size_t)st.P * sizeof(int)), *displ = malloc((size_t)st.P * sizeof(int));
    for (int r = 0, off = 0; r < st.P; r++) {
        int nr = (int)(N / st.P + (r < N % st.P));
        count[r] = nr * FIELDS;
        displ[r] = off;
        off += count[r];
    }
    double *sendbuf = NULL;
    if (st.me == 0) {
        sendbuf = malloc((size_t)N * FIELDS * sizeof(double));
        LocalSet tmp = {all, NULL, NULL};
        tmp.id = malloc((size_t)N * sizeof(long long));
        tmp.cost = calloc((size_t)N, sizeof(int));
        for (long long i = 0; i < N; i++)
            tmp.id[i] = i;
        for (long long i = 0; i < N; i++)
            pack_particle(&tmp, (int)i, sendbuf + i * FIELDS);
        free(tmp.id);
        free(tmp.cost);
    }
    int my_n = count[st.me] / FIELDS;
    double *recvbuf = malloc((size_t)(my_n > 0 ? my_n : 1) * FIELDS * sizeof(double));
    MPI_Scatterv(sendbuf, count, displ, MPI_DOUBLE, recvbuf, count[st.me], MPI_DOUBLE, 0, st.comm);
    localset_alloc(&st.s, my_n);
    for (int i = 0; i < my_n; i++)
        unpack_particle(&st.s, i, recvbuf + (size_t)i * FIELDS);
    free(sendbuf); free(recvbuf); free(count); free(displ);
    st.split = malloc((size_t)(st.P + 1) * sizeof(uint64_t));

    FILE *energy_file = NULL;
    if (st.me == 0 && o->energy_every > 0) {
        snprintf(path, sizeof(path), "%s_energy.csv", o->out);
        energy_file = fopen(path, "w");
        fprintf(energy_file, "step,t,K,U,E,px,py,pz\n");
    }

    /* a_0 = A(x_0): evaluación inicial, no se mide (D3). */
    st.timer.active = 0;
    evaluate(&st);
    if (o->dump_acc) {
        double *acc = (st.me == 0) ? malloc((size_t)N * 3 * sizeof(double)) : NULL;
        double *cols[3] = {st.ax, st.ay, st.az};
        gather_ordered(&st, 3, cols, N, acc);
        if (st.me == 0) {
            snprintf(path, sizeof(path), "%s_acc.txt", o->out);
            FILE *f = fopen(path, "w");
            for (long long i = 0; i < N; i++)
                fprintf(f, "%.17g %.17g %.17g\n", acc[3 * i], acc[3 * i + 1], acc[3 * i + 2]);
            fclose(f);
            free(acc);
        }
    }
    Energy e0 = {0};
    if (o->energy_every > 0)
        e0 = energy_row(energy_file, 0, &st);

    double max_drift = 0.0;
    const double half_dt = 0.5 * o->dt;
    st.timer.active = 1;
    double t_loop = MPI_Wtime();

    for (int step = 1; step <= o->steps; step++) {
        phase_begin(&st.timer, PH_INTEGRATE);
        kick(&st.s.p, st.ax, st.ay, st.az, half_dt);  /* v_{n+½} = v_n + a_n·dt/2 */
        drift(&st.s.p, o->dt);                         /* x_{n+1} = x_n + v_{n+½}·dt */
        phase_end(&st.timer);

        evaluate(&st);                                 /* a_{n+1} = A(x_{n+1}); migra partículas */

        phase_begin(&st.timer, PH_INTEGRATE);
        kick(&st.s.p, st.ax, st.ay, st.az, half_dt);  /* v_{n+1} = v_{n+½} + a_{n+1}·dt/2 */
        phase_end(&st.timer);

        if (o->energy_every > 0 && (step % o->energy_every == 0 || step == o->steps)) {
            Energy now = energy_row(energy_file, step, &st);
            double drift_rel = fabs(now.E - e0.E) / fabs(e0.E);
            if (drift_rel > max_drift)
                max_drift = drift_rel;
        }
    }
    double loop_seconds = MPI_Wtime() - t_loop;
    if (energy_file)
        fclose(energy_file);

    /* Estado final en orden original. */
    {
        double *state = (st.me == 0) ? malloc((size_t)N * 7 * sizeof(double)) : NULL;
        Particles *p = &st.s.p;
        double *cols[7] = {p->x, p->y, p->z, p->vx, p->vy, p->vz, p->m};
        gather_ordered(&st, 7, cols, N, state);
        if (st.me == 0) {
            for (long long i = 0; i < N; i++) {
                all.x[i] = state[7 * i];      all.y[i] = state[7 * i + 1];  all.z[i] = state[7 * i + 2];
                all.vx[i] = state[7 * i + 3]; all.vy[i] = state[7 * i + 4]; all.vz[i] = state[7 * i + 5];
                all.m[i] = state[7 * i + 6];
            }
            snprintf(path, sizeof(path), "%s_final.txt", o->out);
            if (particles_write(path, &all) != 0)
                fprintf(stderr, "error al escribir %s\n", path);
            free(state);
        }
    }

    /* Resumen: máximo entre ranks por fase (SPEC.md §8) y desbalance. */
    double tmax[N_PHASES];
    MPI_Reduce(st.timer.total, tmax, N_PHASES, MPI_DOUBLE, MPI_MAX, 0, st.comm);
    double force_max, force_sum;
    MPI_Reduce(&st.force_seconds, &force_max, 1, MPI_DOUBLE, MPI_MAX, 0, st.comm);
    MPI_Reduce(&st.force_seconds, &force_sum, 1, MPI_DOUBLE, MPI_SUM, 0, st.comm);
    long long inter_max, inter_sum, bytes_max, bytes_sum, let_max, let_sum;
    MPI_Reduce(&st.interactions, &inter_max, 1, MPI_LONG_LONG, MPI_MAX, 0, st.comm);
    MPI_Reduce(&st.interactions, &inter_sum, 1, MPI_LONG_LONG, MPI_SUM, 0, st.comm);
    MPI_Reduce(&st.bytes, &bytes_max, 1, MPI_LONG_LONG, MPI_MAX, 0, st.comm);
    MPI_Reduce(&st.bytes, &bytes_sum, 1, MPI_LONG_LONG, MPI_SUM, 0, st.comm);
    MPI_Reduce(&st.let_nodes, &let_max, 1, MPI_LONG_LONG, MPI_MAX, 0, st.comm);
    MPI_Reduce(&st.let_nodes, &let_sum, 1, MPI_LONG_LONG, MPI_SUM, 0, st.comm);
    int n_min, n_max;
    MPI_Reduce(&st.s.p.n, &n_min, 1, MPI_INT, MPI_MIN, 0, st.comm);
    MPI_Reduce(&st.s.p.n, &n_max, 1, MPI_INT, MPI_MAX, 0, st.comm);

    if (st.me == 0) {
        const char *variant = o->use_cost ? "cost" : "count";
        snprintf(path, sizeof(path), "%s_timing.csv", o->out);
        FILE *tf = fopen(path, "w");
        fprintf(tf, "version,variant,machine,N,theta,eps,dt,workers,rep,phase,seconds_total,steps\n");
        const char *names[N_PHASES] = {"bbox", "sort", "comm", "build", "force", "integrate"};
        double sum = 0.0;
        for (int k = 0; k < N_PHASES; k++) {
            sum += tmax[k];
            fprintf(tf, "c_mpi,%s,%s,%lld,%g,%g,%g,%d,%d,%s,%.6f,%d\n", variant, o->machine, N,
                    o->theta, o->eps, o->dt, st.P, o->rep, names[k], tmax[k], o->steps);
        }
        fprintf(tf, "c_mpi,%s,%s,%lld,%g,%g,%g,%d,%d,total,%.6f,%d\n", variant, o->machine, N,
                o->theta, o->eps, o->dt, st.P, o->rep, sum, o->steps);
        fclose(tf);

        int steps = o->steps > 0 ? o->steps : 1;
        printf("N = %lld, theta = %g, steps = %d, dt = %g, eps = %g\n", N, o->theta, o->steps, o->dt, o->eps);
        printf("procesos = %d, balance = %s, particulas por proceso al final: min %d, max %d\n",
               st.P, variant, n_min, n_max);
        printf("tiempo por fase (max entre ranks, sin la evaluacion inicial): bbox %.3f s, sort %.3f s, "
               "comm %.3f s, build %.3f s, force %.3f s, integrate %.3f s\n",
               tmax[PH_BBOX], tmax[PH_SORT], tmax[PH_COMM], tmax[PH_BUILD], tmax[PH_FORCE], tmax[PH_INTEGRATE]);
        if (o->steps > 0) {
            double mean_force = force_sum / st.P, mean_inter = (double)inter_sum / st.P;
            printf("desbalance (max/medio): fuerza %.3f, interacciones %.3f\n",
                   mean_force > 0 ? force_max / mean_force : 1.0,
                   mean_inter > 0 ? inter_max / mean_inter : 1.0);
            printf("interacciones por particula = %.1f\n", (double)inter_sum / steps / N);
            printf("enviado por paso: total %.1f KB, max por rank %.1f KB\n",
                   bytes_sum / 1024.0 / steps, bytes_max / 1024.0 / steps);
            printf("nodos del arbol esencial por rank (media por paso): max %.0f, medio %.0f\n",
                   (double)let_max / steps, (double)let_sum / st.P / steps);
        }
        printf("bucle completo (incluye energia): %.3f s\n", loop_seconds);
        if (o->energy_every > 0)
            printf("max |E - E0| / |E0| = %.3e\n", max_drift);
        printf("salidas con prefijo %s\n", o->out);
    }

    particles_free(&all);
    localset_free(&st.s);
    keywork_free(&st.kw);
    octree_free(&st.tree);
    let_free(&st.let);
    free(st.split);
    free(st.ax); free(st.ay); free(st.az);
    MPI_Finalize();
    return 0;
}
