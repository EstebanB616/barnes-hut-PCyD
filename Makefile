# Makefile raíz. Los objetivos se irán completando hito a hito.
# Compilar en WSL2 (gcc + OpenMP, OpenMPI). CUDA se compila en Colab.

CC      ?= gcc
# D18: -O3 -march=native, sin -ffast-math (cambiaría los resultados de T5).
CFLAGS  ?= -O3 -march=native -std=c11 -Wall -Wextra
OMPFLAGS = -fopenmp
LDLIBS   = -lm

CORE_SRC = c/core/particles.c c/core/morton.c c/core/octree.c c/core/force.c c/core/integrate.c
CORE_HDR = $(CORE_SRC:.c=.h)

.PHONY: all c mpi test bench clean

all: c mpi

c: bin/bh_omp   ## Versión C con OpenMP

bin/bh_omp: c/openmp/main.c $(CORE_SRC) $(CORE_HDR)
	mkdir -p bin
	$(CC) $(CFLAGS) $(OMPFLAGS) -o $@ c/openmp/main.c $(CORE_SRC) $(LDLIBS)

MPICC   ?= mpicc
MPI_SRC  = c/mpi/main.c c/mpi/decomp.c c/mpi/let.c
MPI_HDR  = c/mpi/decomp.h c/mpi/let.h c/mpi/timer.h

mpi: bin/bh_mpi   ## Versión MPI (OpenMPI, D14); reutiliza c/core

# -fopenmp solo porque c/core usa pragmas y omp_get_wtime; corre con 1 hilo por proceso.
bin/bh_mpi: $(MPI_SRC) $(MPI_HDR) $(CORE_SRC) $(CORE_HDR)
	mkdir -p bin
	$(MPICC) $(CFLAGS) $(OMPFLAGS) -o $@ $(MPI_SRC) $(CORE_SRC) $(LDLIBS)

PYTHON ?= python3

test:   ## Pruebas (en WSL sin numpy, ejecutarlas desde Windows con py -m unittest)
	$(PYTHON) -m unittest -v

bench:  ## Escalado de la versión OpenMP: make bench INPUT=data/uniform_20000.txt
	bash c/openmp/bench.sh $(INPUT)

clean:
	rm -rf bin build
