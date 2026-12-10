#!/usr/bin/env bash
# Batería de mediciones de C/OpenMP y MPI según bench/PROTOCOLO.md.
#
# Uso (en WSL, desde la raíz del repo, después de `make c mpi`):
#   bash bench/run_battery.sh
#
# Variables opcionales (valores por defecto entre paréntesis):
#   VERSIONS ("omp mpi")   NS ("20000 50000 100000 200000")   DIST (uniform)
#   WORKERS ("1 2 4 8 12 16")   REPS (3)   STEPS (100)   MACHINE (i5-13420H-wsl)
#   WORK ($HOME/bh_bench)  carpeta de trabajo dentro de WSL
#
# Orden (protocolo §3.4): cada repetición es una pasada completa por todas las
# N, todos los workers y todas las versiones. Así el calentamiento del portátil
# afecta por igual a todos los casos, en vez de a las últimas repeticiones de
# uno solo.
#
# Las entradas se copian a $WORK y las salidas se escriben ahí: leer y escribir
# 200 000 partículas en /mnt/c (OneDrive) tarda decenas de segundos. Eso no
# cambia los tiempos medidos (la E/S no se mide), pero alarga la batería. Al
# final, solo los CSV y los resúmenes vuelven a bench/results/.
#
# La energía se desactiva (--energy-every 0) y no se fija la afinidad de los
# hilos: en esta máquina, cores/close y threads/spread dieron lo mismo que sin
# fijar (protocolo §6, hueco 4).
set -euo pipefail

VERSIONS=${VERSIONS:-"omp mpi"}
NS=${NS:-"20000 50000 100000 200000"}
DIST=${DIST:-uniform}
WORKERS=${WORKERS:-"1 2 4 8 12 16"}
REPS=${REPS:-3}
STEPS=${STEPS:-100}
MACHINE=${MACHINE:-i5-13420H-wsl}
WORK=${WORK:-$HOME/bh_bench}
REPO=$(pwd)
RESULTS=$REPO/bench/results
TAG=${DIST}_$(date +%Y%m%d_%H%M)

for v in $VERSIONS; do
    [ -x "bin/bh_$v" ] || { echo "falta bin/bh_$v: ejecutar make c mpi" >&2; exit 1; }
done
mkdir -p "$WORK/data" "$WORK/out" "$RESULTS"
for n in $NS; do
    cp "data/${DIST}_$n.txt" "$WORK/data/"
done
cp bin/bh_omp bin/bh_mpi "$WORK/" 2>/dev/null || true

# Entorno de la medición (protocolo §3.6).
ENV_FILE=$RESULTS/env_$TAG.txt
{
    echo "fecha: $(date -Iseconds)"
    echo "commit: $(git -C "$REPO" rev-parse --short HEAD) $(git -C "$REPO" -c core.autocrlf=true status --porcelain --untracked-files=no | wc -l) archivos versionados con cambios"
    echo "maquina: $MACHINE"
    echo "parametros: VERSIONS=$VERSIONS NS=$NS DIST=$DIST WORKERS=$WORKERS REPS=$REPS STEPS=$STEPS"
    echo "OMP_PLACES=${OMP_PLACES:-<sin fijar>} OMP_PROC_BIND=${OMP_PROC_BIND:-<sin fijar>}"
    echo "kernel: $(uname -r)"
    gcc --version | head -1
    mpicc --showme:version 2>/dev/null || true
    echo "--- md5 de las entradas"
    (cd "$WORK/data" && md5sum ${DIST}_*.txt)
    echo "--- lscpu (WSL)"
    lscpu | grep -E 'Model name|Thread|Core|Socket|^CPU\(s\)'
    free -g | head -2
} > "$ENV_FILE"

declare -A CSV
for v in $VERSIONS; do
    CSV[$v]=$RESULTS/${v}_${TAG}.csv
    echo "version,variant,machine,N,theta,eps,dt,workers,rep,phase,seconds_total,steps" > "${CSV[$v]}"
done

total_runs=$(( REPS * $(wc -w <<< "$NS") * $(wc -w <<< "$WORKERS") * $(wc -w <<< "$VERSIONS") ))
run=0
start=$(date +%s)
cd "$WORK"
for r in $(seq 1 "$REPS"); do
    for n in $NS; do
        for w in $WORKERS; do
            for v in $VERSIONS; do
                run=$((run + 1))
                prefix=out/${v}_n${n}_w${w}_r${r}
                if [ "$v" = omp ]; then
                    ./bh_omp --input "data/${DIST}_$n.txt" --steps "$STEPS" --workers "$w" --energy-every 0 \
                             --machine "$MACHINE" --rep "$r" --out "$prefix" > "$prefix.txt"
                else
                    mpirun --oversubscribe -np "$w" ./bh_mpi --input "data/${DIST}_$n.txt" --steps "$STEPS" \
                           --energy-every 0 --machine "$MACHINE" --rep "$r" --out "$prefix" > "$prefix.txt"
                fi
                # Desbalance, interacciones y (MPI) bytes enviados: no están en el CSV.
                { echo "== N=$n W=$w rep=$r"; grep -E 'interacciones|desbalance|enviado|esencial' "$prefix.txt" || true; } \
                    >> "$RESULTS/${v}_${TAG}_resumen.txt"
                tail -n +2 "${prefix}_timing.csv" >> "${CSV[$v]}"
                rm -f "${prefix}_final.txt"
                total=$(grep ',total,' "${prefix}_timing.csv" | cut -d, -f11)
                printf '[%3d/%d] %4ds  %-3s N=%-6s W=%-2s rep %s  total %8.3f s\n' \
                       "$run" "$total_runs" $(( $(date +%s) - start )) "$v" "$n" "$w" "$r" "$total"
            done
        done
    done
done
cd "$REPO"

echo
for v in $VERSIONS; do
    echo "CSV: ${CSV[$v]}"
    python3 tools/summarize_timing.py "${CSV[$v]}"
done
echo "Entorno: $ENV_FILE"
