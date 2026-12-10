#define _POSIX_C_SOURCE 200809L   /* getline */

#include "particles.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define N_COLUMNS 7

/* Agranda los 7 arreglos cuando se llenan. */
static int grow(Particles *p, int *capacity)
{
    int new_cap = (*capacity == 0) ? 1024 : 2 * (*capacity);
    double **fields[N_COLUMNS] = {&p->x, &p->y, &p->z, &p->vx, &p->vy, &p->vz, &p->m};
    for (int k = 0; k < N_COLUMNS; k++) {
        double *bigger = realloc(*fields[k], (size_t)new_cap * sizeof(double));
        if (!bigger)
            return -1;
        *fields[k] = bigger;
    }
    *capacity = new_cap;
    return 0;
}

/* Convierte una línea en valores. Devuelve cuántos números leyó, o -1 si
 * encuentra un texto que no es un número. */
static int parse_numbers(char *line, double *values, int max_values)
{
    for (char *c = line; *c; c++)
        if (*c == ',')
            *c = ' ';

    int count = 0;
    char *cursor = line;
    for (;;) {
        while (*cursor == ' ' || *cursor == '\t' || *cursor == '\r' || *cursor == '\n')
            cursor++;
        if (*cursor == '\0')
            return count;

        char *end;
        double v = strtod(cursor, &end);
        if (end == cursor || (*end != '\0' && *end != ' ' && *end != '\t' &&
                              *end != '\r' && *end != '\n'))
            return -1;
        if (count < max_values)
            values[count] = v;
        count++;
        cursor = end;
    }
}

int particles_read(const char *path, Particles *p, char *err, size_t err_len)
{
    memset(p, 0, sizeof(*p));
    FILE *f = fopen(path, "r");
    if (!f) {
        snprintf(err, err_len, "%s: no se puede abrir", path);
        return -1;
    }

    char *line = NULL;
    size_t line_cap = 0;
    int capacity = 0, line_number = 0, header_seen = 0, status = 0;

    while (getline(&line, &line_cap, f) != -1) {
        line_number++;
        char *start = line;
        while (*start == ' ' || *start == '\t')
            start++;
        if (*start == '\0' || *start == '\n' || *start == '\r' || *start == '#')
            continue;

        double v[N_COLUMNS];
        int count = parse_numbers(start, v, N_COLUMNS);
        if (count < 0) {
            /* Un único encabezado no numérico, y solo antes de los datos. */
            if (p->n == 0 && !header_seen) {
                header_seen = 1;
                continue;
            }
            snprintf(err, err_len, "%s, línea %d: valor no numérico", path, line_number);
            status = -1;
            break;
        }
        if (count != N_COLUMNS) {
            snprintf(err, err_len, "%s, línea %d: se esperaban 7 columnas (x y z vx vy vz m) y hay %d",
                     path, line_number, count);
            status = -1;
            break;
        }
        int finite = 1;
        for (int k = 0; k < N_COLUMNS; k++)
            finite = finite && isfinite(v[k]);
        if (!finite) {
            snprintf(err, err_len, "%s, línea %d: hay un valor no finito (nan o inf)", path, line_number);
            status = -1;
            break;
        }
        if (v[6] <= 0.0) {
            snprintf(err, err_len, "%s, línea %d: la masa debe ser > 0", path, line_number);
            status = -1;
            break;
        }

        if (p->n == capacity && grow(p, &capacity) != 0) {
            snprintf(err, err_len, "%s: sin memoria", path);
            status = -1;
            break;
        }
        int i = p->n++;
        p->x[i] = v[0];  p->y[i] = v[1];  p->z[i] = v[2];
        p->vx[i] = v[3]; p->vy[i] = v[4]; p->vz[i] = v[5];
        p->m[i] = v[6];
    }

    free(line);
    fclose(f);
    if (status == 0 && p->n == 0) {
        snprintf(err, err_len, "%s: no contiene partículas", path);
        status = -1;
    }
    if (status != 0)
        particles_free(p);
    return status;
}

int particles_write(const char *path, const Particles *p)
{
    FILE *f = fopen(path, "w");
    if (!f)
        return -1;
    for (int i = 0; i < p->n; i++)
        fprintf(f, "%.17g %.17g %.17g %.17g %.17g %.17g %.17g\n",
                p->x[i], p->y[i], p->z[i], p->vx[i], p->vy[i], p->vz[i], p->m[i]);
    return fclose(f);
}

int vectors_write(const char *path, int n, const double *vx, const double *vy, const double *vz)
{
    FILE *f = fopen(path, "w");
    if (!f)
        return -1;
    for (int i = 0; i < n; i++)
        fprintf(f, "%.17g %.17g %.17g\n", vx[i], vy[i], vz[i]);
    return fclose(f);
}

void particles_free(Particles *p)
{
    free(p->x);  free(p->y);  free(p->z);
    free(p->vx); free(p->vy); free(p->vz);
    free(p->m);
    memset(p, 0, sizeof(*p));
}
