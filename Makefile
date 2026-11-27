# Makefile raíz. Los objetivos se irán completando hito a hito.
# Compilar en WSL2 (gcc + OpenMP, OpenMPI). CUDA se compila en Colab.

.PHONY: all c mpi test bench clean

all: c mpi

c:      ## H6-H7: versión C con OpenMP
	@echo "pendiente (H6-H7)"

mpi:    ## H8: versión MPI
	@echo "pendiente (H8)"

test:   ## H2+: verificación contra la suma directa
	@echo "pendiente (H2)"

bench:  ## H10: escalado 1/2/4/8/12/16
	@echo "pendiente (H10)"

clean:
	rm -rf bin build
