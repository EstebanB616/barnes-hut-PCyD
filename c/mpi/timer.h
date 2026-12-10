/*
 * Tiempos por fase de la versión MPI (SPEC.md §8): MPI_Barrier antes de cada
 * fase y MPI_Wtime. Al final, main toma el máximo entre ranks.
 *
 * La barrera se ejecuta siempre (también en la evaluación inicial, que no se
 * mide), para que todos los ranks llamen a las mismas colectivas.
 */
#ifndef TIMER_H
#define TIMER_H

#include <mpi.h>

enum { PH_BBOX, PH_SORT, PH_COMM, PH_BUILD, PH_FORCE, PH_INTEGRATE, N_PHASES };

typedef struct {
    double total[N_PHASES];  /* segundos acumulados en este rank */
    double start;
    int current;
    int active;              /* 0 durante la evaluación inicial (D3) */
    MPI_Comm comm;
} PhaseTimer;

static inline void phase_begin(PhaseTimer *t, int phase)
{
    MPI_Barrier(t->comm);
    t->current = phase;
    t->start = MPI_Wtime();
}

static inline void phase_end(PhaseTimer *t)
{
    if (t->active)
        t->total[t->current] += MPI_Wtime() - t->start;
}

#endif
