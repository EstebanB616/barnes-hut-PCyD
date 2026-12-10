#!/usr/bin/env bash
# Escalado de la versión OpenMP con 1, 2, 4 y 8 hilos (y 12, 16: más hilos que núcleos).
#
# Uso (en WSL, desde la raíz del repo, después de `make c`):
#   bash c/openmp/bench.sh data/uniform_20000.txt
#
# Variables opcionales:
#   STEPS=10  REPS=3  THREADS="1 2 4 8 12 16"  SCHEDULE=dynamic  MACHINE=local
#   CSV=out/bench_omp/omp.csv   (CSV combinado, formato SPEC.md §8)
#
# La energía se desactiva (--energy-every 0): es O(N²) y no forma parte de la
# medición. Cada corrida escribe su propio <out>_timing.csv; al final se
# combinan en un solo CSV y se resumen con tools/summarize_timing.py.
set -euo pipefail

INPUT=${1:?uso: bash c/openmp/bench.sh ARCHIVO_DE_PARTICULAS}
STEPS=${STEPS:-10}
REPS=${REPS:-3}
THREADS=${THREADS:-"1 2 4 8 12 16"}
SCHEDULE=${SCHEDULE:-dynamic}
MACHINE=${MACHINE:-local}
OUTDIR=out/bench_omp
CSV=${CSV:-$OUTDIR/omp_$(basename "$INPUT" .txt)_${SCHEDULE}.csv}

mkdir -p "$OUTDIR"
echo "version,variant,machine,N,theta,eps,dt,workers,rep,phase,seconds_total,steps" > "$CSV"

for t in $THREADS; do
    for r in $(seq 1 "$REPS"); do
        prefix="$OUTDIR/run_t${t}_r${r}"
        ./bin/bh_omp --input "$INPUT" --steps "$STEPS" --workers "$t" --energy-every 0 \
                     --schedule "$SCHEDULE" --machine "$MACHINE" --rep "$r" --out "$prefix" > /dev/null
        tail -n +2 "$prefix"_timing.csv >> "$CSV"
        echo "hilos $t, repeticion $r: listo"
    done
done

echo "CSV: $CSV"
python3 tools/summarize_timing.py "$CSV"
