/*
 * Barnes–Hut con OpenMP: simulación completa (SPEC.md §1, §2 y §5).
 *
 * Parámetros con los nombres y valores por defecto de SPEC.md §2:
 *   --input F  --steps 100  --dt 1e-3  --eps 0.01  --theta 0.5
 *   --workers 1 (hilos)  --energy-every 10  --dump-acc  --out out/run
 * Parámetros adicionales (no están en la SPEC; propios de esta versión):
 *   --schedule dynamic|costzones|static   reparto entre hilos (OMP-2)
 *   --machine NOMBRE  --rep K             solo para el CSV de tiempos
 *
 * Salidas, con el prefijo --out:
 *   <out>_final.txt    estado final, orden original
 *   <out>_energy.csv   step,t,K,U,E,px,py,pz
 *   <out>_acc.txt      aceleraciones del paso 0 (solo con --dump-acc)
 *   <out>_timing.csv   tiempo total por fase (SPEC.md §8), sin la
 *                      evaluación inicial (D3)
 */
#define _POSIX_C_SOURCE 200809L

#include <errno.h>
#include <getopt.h>
#include <math.h>
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#include "../core/force.h"
#include "../core/integrate.h"
#include "../core/octree.h"
#include "../core/particles.h"

typedef struct {
    const char *input, *out, *machine;
    int steps, workers, energy_every, dump_acc, rep;
    double dt, eps, theta;
    Schedule schedule;
} Options;

static void usage(void)
{
    puts("Uso: bh_omp --input ARCHIVO [opciones]\n"
         "  --steps N          pasos de tiempo (100)\n"
         "  --dt X             paso de tiempo (1e-3)\n"
         "  --eps X            suavizado (0.01)\n"
         "  --theta X          criterio de apertura (0.5)\n"
         "  --workers N        hilos OpenMP (1)\n"
         "  --energy-every K   registrar la energia cada K pasos; 0 la desactiva (10)\n"
         "  --dump-acc         escribir las aceleraciones del paso 0\n"
         "  --out PREFIJO      prefijo de las salidas (out/run)\n"
         "  --schedule S       dynamic | costzones | static (dynamic)\n"
         "  --machine NOMBRE   nombre de la maquina para el CSV de tiempos (local)\n"
         "  --rep K            numero de repeticion para el CSV de tiempos (0)");
}

static int parse_options(int argc, char **argv, Options *o)
{
    *o = (Options){NULL, "out/run", "local", 100, 1, 10, 0, 0, 1e-3, 0.01, 0.5, SCHEDULE_DYNAMIC};
    static struct option long_opts[] = {
        {"input", required_argument, 0, 'i'},  {"steps", required_argument, 0, 's'},
        {"dt", required_argument, 0, 'd'},     {"eps", required_argument, 0, 'e'},
        {"theta", required_argument, 0, 't'},  {"workers", required_argument, 0, 'w'},
        {"energy-every", required_argument, 0, 'k'}, {"dump-acc", no_argument, 0, 'a'},
        {"out", required_argument, 0, 'o'},    {"schedule", required_argument, 0, 'c'},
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
        case 'c':
            if (strcmp(optarg, "costzones") == 0) o->schedule = SCHEDULE_COSTZONES;
            else if (strcmp(optarg, "dynamic") == 0) o->schedule = SCHEDULE_DYNAMIC;
            else if (strcmp(optarg, "static") == 0) o->schedule = SCHEDULE_STATIC;
            else { fprintf(stderr, "--schedule desconocido: %s\n", optarg); return -1; }
            break;
        case 'h': usage(); exit(0);
        default: usage(); return -1;
        }
    }
    if (!o->input) { fprintf(stderr, "falta --input\n"); usage(); return -1; }
    if (o->steps < 0 || o->dt <= 0 || o->eps < 0 || o->theta < 0 || o->workers < 1) {
        fprintf(stderr, "parametros invalidos: steps >= 0, dt > 0, eps >= 0, theta >= 0, workers >= 1\n");
        return -1;
    }
    return 0;
}

static const char *schedule_name(Schedule s)
{
    return s == SCHEDULE_COSTZONES ? "costzones" : s == SCHEDULE_DYNAMIC ? "dynamic" : "static";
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
    if (mkdir(path, 0755) != 0 && errno != EEXIST)
        perror(path);
}

/* Calcula la energía, la escribe como una fila del CSV y la devuelve. */
static Energy energy_row(FILE *f, int step, double dt, const Particles *p, double eps)
{
    Energy e = energy(p, eps);
    fprintf(f, "%d,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g\n",
            step, step * dt, e.K, e.U, e.E, e.px, e.py, e.pz);
    return e;
}

int main(int argc, char **argv)
{
    Options o;
    if (parse_options(argc, argv, &o) != 0)
        return 2;
    omp_set_num_threads(o.workers);

    Particles p;
    char err[512];
    if (particles_read(o.input, &p, err, sizeof(err)) != 0) {
        fprintf(stderr, "%s\n", err);
        return 1;
    }
    const int n = p.n;
    make_parent_dirs(o.out);
    char path[4096];

    /* Comprobar antes de simular que las salidas se pueden escribir; así
     * las demás llamadas a fopen sobre la misma carpeta no fallan después. */
    snprintf(path, sizeof(path), "%s_final.txt", o.out);
    FILE *probe = fopen(path, "w");
    if (!probe) {
        fprintf(stderr, "no se puede escribir %s: %s\n", path, strerror(errno));
        particles_free(&p);
        return 1;
    }
    fclose(probe);

    double *ax = malloc((size_t)n * sizeof(double));
    double *ay = malloc((size_t)n * sizeof(double));
    double *az = malloc((size_t)n * sizeof(double));
    int *interactions = malloc((size_t)n * sizeof(int));
    int *cost = malloc((size_t)n * sizeof(int));

    Octree tree;
    octree_init(&tree, n);
    BuildTiming bt;
    ForceTiming ft;

    FILE *energy_file = NULL;
    Energy e0 = {0};
    if (o.energy_every > 0) {
        snprintf(path, sizeof(path), "%s_energy.csv", o.out);
        energy_file = fopen(path, "w");
        fprintf(energy_file, "step,t,K,U,E,px,py,pz\n");
    }

    /* a_0 = A(x_0): evaluación inicial, no se mide (D3). */
    octree_build(&tree, &p, &bt);
    accelerations(&tree, &p, o.eps, o.theta, o.schedule, NULL, ax, ay, az, interactions, &ft);
    if (o.dump_acc) {
        snprintf(path, sizeof(path), "%s_acc.txt", o.out);
        vectors_write(path, n, ax, ay, az);
    }
    if (energy_file)
        e0 = energy_row(energy_file, 0, o.dt, &p, o.eps);

    double t_bbox = 0, t_sort = 0, t_build = 0, t_force = 0, t_integrate = 0, sum_imbalance = 0;
    long long sum_inter = 0;  /* interacciones sumadas en los pasos medidos */
    double max_drift = 0;
    const double half_dt = 0.5 * o.dt;
    double t_start = omp_get_wtime();

    for (int step = 1; step <= o.steps; step++) {
        memcpy(cost, interactions, (size_t)n * sizeof(int));  /* costo = paso anterior */

        double t0 = omp_get_wtime();
        kick(&p, ax, ay, az, half_dt);   /* v_{n+½} = v_n + a_n·dt/2 */
        drift(&p, o.dt);                 /* x_{n+1} = x_n + v_{n+½}·dt */
        double t1 = omp_get_wtime();

        octree_build(&tree, &p, &bt);    /* a_{n+1} = A(x_{n+1}) */
        accelerations(&tree, &p, o.eps, o.theta, o.schedule, cost, ax, ay, az, interactions, &ft);

        double t2 = omp_get_wtime();
        kick(&p, ax, ay, az, half_dt);   /* v_{n+1} = v_{n+½} + a_{n+1}·dt/2 */
        double t3 = omp_get_wtime();

        t_bbox += bt.bbox;
        t_sort += bt.sort;
        t_build += bt.build;
        t_force += ft.seconds;
        t_integrate += (t1 - t0) + (t3 - t2);
        sum_imbalance += ft.imbalance;
        for (int i = 0; i < n; i++)      /* fuera de las fases medidas */
            sum_inter += interactions[i];

        if (energy_file && (step % o.energy_every == 0 || step == o.steps)) {
            Energy now = energy_row(energy_file, step, o.dt, &p, o.eps);
            double drift_rel = fabs(now.E - e0.E) / fabs(e0.E);
            if (drift_rel > max_drift)
                max_drift = drift_rel;
        }
    }
    double t_total = omp_get_wtime() - t_start;
    if (energy_file)
        fclose(energy_file);

    snprintf(path, sizeof(path), "%s_final.txt", o.out);
    if (particles_write(path, &p) != 0)
        fprintf(stderr, "error al escribir %s\n", path);

    /* CSV de tiempos con el formato común (SPEC.md §8). */
    snprintf(path, sizeof(path), "%s_timing.csv", o.out);
    FILE *tf = fopen(path, "w");
    fprintf(tf, "version,variant,machine,N,theta,eps,dt,workers,rep,phase,seconds_total,steps\n");
    const char *phases[] = {"bbox", "sort", "build", "force", "integrate", "total"};
    double values[] = {t_bbox, t_sort, t_build, t_force, t_integrate,
                       t_bbox + t_sort + t_build + t_force + t_integrate};
    for (int k = 0; k < 6; k++)
        fprintf(tf, "c_openmp,%s,%s,%d,%g,%g,%g,%d,%d,%s,%.6f,%d\n", schedule_name(o.schedule),
                o.machine, n, o.theta, o.eps, o.dt, o.workers, o.rep, phases[k], values[k], o.steps);
    fclose(tf);

    /* Media de los pasos medidos, como MPI y CUDA (SPEC.md §8). Sin pasos,
     * la evaluación inicial. */
    long long total_inter = sum_inter;
    if (o.steps == 0)
        for (int i = 0; i < n; i++)
            total_inter += interactions[i];
    double inter_per_particle = (double)total_inter / ((double)n * (o.steps > 0 ? o.steps : 1));

    printf("N = %d, theta = %g, steps = %d, dt = %g, eps = %g\n", n, o.theta, o.steps, o.dt, o.eps);
    printf("hilos = %d, schedule = %s, nodos = %d, interacciones por particula = %.1f\n",
           o.workers, schedule_name(o.schedule), tree.n_nodes, inter_per_particle);
    printf("tiempo por fase (sin la evaluacion inicial): bbox %.3f s, sort %.3f s, build %.3f s, "
           "force %.3f s, integrate %.3f s\n", t_bbox, t_sort, t_build, t_force, t_integrate);
    if (o.steps > 0)
        printf("desbalance medio de la fase force (max/medio): %.3f\n", sum_imbalance / o.steps);
    printf("bucle completo (incluye energia): %.3f s\n", t_total);
    if (o.energy_every > 0)
        printf("max |E - E0| / |E0| = %.3e\n", max_drift);
    printf("salidas con prefijo %s\n", o.out);

    octree_free(&tree);
    particles_free(&p);
    free(ax); free(ay); free(az); free(interactions); free(cost);
    return 0;
}
