#!/usr/bin/env bash
# k copias independientes de bh_omp con 1 hilo cada una, al mismo tiempo.
# No hay paralelismo ni comunicación entre ellas: si cada copia tarda más que
# sola, es porque el núcleo va más lento con los demás ocupados (frecuencia,
# núcleos E, hyperthreading, caché y memoria compartidas). k / ralentización
# es el speedup máximo que permite el hardware con k trabajadores.
#
# Uso (WSL, raíz del repo, después de bench/run_battery.sh, que copia los datos):
#   KS="1 2 4 8 12" bash bench/throughput.sh
# El orden de KS importa: después de las corridas con muchas copias el portátil
# queda caliente y las siguientes salen más lentas. Se usa el orden creciente.
set -u
W=${WORK:-$HOME/bh_bench}
for n in 20000 200000; do
  steps=$([ $n = 20000 ] && echo 50 || echo 10)
  for k in ${KS:-1 2 4 8 12}; do
    for i in $(seq 1 $k); do
      ./bin/bh_omp --input $W/data/uniform_$n.txt --steps $steps --workers 1 --energy-every 0 \
                   --out $W/out/tp_$i > /dev/null &
    done
    wait
    t=$(for i in $(seq 1 $k); do grep ',total,' $W/out/tp_${i}_timing.csv | cut -d, -f11; done \
        | awk '{s+=$1; if($1>m)m=$1} END {printf "%.3f %.3f", s/NR, m}')
    echo "N=$n k=$k media_max $t"
  done
done
