/*
 * Partículas y su lectura/escritura (SPEC.md §1).
 *
 * Formato de entrada: N filas y 7 columnas  x y z vx vy vz m
 *   - separador: espacios, tabuladores o comas;
 *   - se ignoran las líneas vacías y las que empiezan con '#';
 *   - se admite un encabezado no numérico antes de la primera fila de datos;
 *   - cada valor debe ser finito y la masa > 0.
 *
 * Las partículas se guardan como arreglos separados (SoA) en el orden del
 * archivo. Ese "orden original" es el que usan todas las salidas.
 */
#ifndef PARTICLES_H
#define PARTICLES_H

#include <stddef.h>

typedef struct {
    int n;
    double *x, *y, *z;      /* posición */
    double *vx, *vy, *vz;   /* velocidad */
    double *m;              /* masa */
} Particles;

/* Lee el archivo. Devuelve 0 si todo va bien; si no, escribe en err un
 * mensaje con el archivo y la línea, y devuelve -1. */
int particles_read(const char *path, Particles *p, char *err, size_t err_len);

/* Escribe el estado en el formato de entrada, con %.17g (sin pérdida). */
int particles_write(const char *path, const Particles *p);

/* Escribe un vector 3D por partícula (por ejemplo, ax ay az), con %.17g. */
int vectors_write(const char *path, int n, const double *vx, const double *vy, const double *vz);

void particles_free(Particles *p);

#endif
