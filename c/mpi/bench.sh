#!/usr/bin/env bash
# Escalado de la versión MPI con 1, 2, 4 y 8 procesos (y 12, 16: más procesos que núcleos).
#
# Uso (en WSL, desde la raíz del repo, después de `make mpi`):
#   bash c/mpi/bench.sh data/uniform_20000.txt
#
# Variables opcionales:
#   STEPS=10  REPS=3  PROCS="1 2 4 8"  BALANCE=cost  MACHINE=local
#   CSV=out/bench_mpi/mpi.csv   (CSV combinado, formato SPEC.md §8)
#
# La energía se desactiva (--energy-every 0): es O(N²) y no forma parte de la
# medición. Cada corrida guarda su resumen (desbalance, bytes enviados) en
# out/bench_mpi/run_p<P>_r<K>.txt.
set -euo pipefail

INPUT=${1:?uso: bash c/mpi/bench.sh ARCHIVO_DE_PARTICULAS}
STEPS=${STEPS:-10}
REPS=${REPS:-3}
PROCS=${PROCS:-"1 2 4 8"}
BALANCE=${BALANCE:-cost}
MACHINE=${MACHINE:-local}
OUTDIR=out/bench_mpi
CSV=${CSV:-$OUTDIR/mpi_$(basename "$INPUT" .txt)_${BALANCE}.csv}

mkdir -p "$OUTDIR"
echo "version,variant,machine,N,theta,eps,dt,workers,rep,phase,seconds_total,steps" > "$CSV"

for p in $PROCS; do
    for r in $(seq 1 "$REPS"); do
        prefix="$OUTDIR/run_p${p}_r${r}"
        mpirun --oversubscribe -np "$p" ./bin/bh_mpi --input "$INPUT" --steps "$STEPS" --energy-every 0 \
               --balance "$BALANCE" --machine "$MACHINE" --rep "$r" --out "$prefix" > "$prefix.txt"
        tail -n +2 "$prefix"_timing.csv >> "$CSV"
        echo "procesos $p, repeticion $r: $(grep desbalance "$prefix.txt")"
    done
done

echo "CSV: $CSV"
python3 tools/summarize_timing.py "$CSV"
