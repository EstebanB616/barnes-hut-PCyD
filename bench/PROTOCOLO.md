# Protocolo de medición común

Cómo medir las cuatro versiones para que los tiempos se puedan comparar. Sigue `SPEC.md` §8. El enunciado menciona `docs/especificacion.md`, pero ese archivo no existe: la especificación es `SPEC.md`.

Estado: **propuesta**, revisada el 2026-12-10. Las secciones 5 y 6 dicen qué falta antes de poder medir.

---

## 1. Qué se comprobó

### Parámetros

Las cuatro versiones tienen los mismos valores por defecto: 100 pasos, `dt = 1e-3`, `ε = 0.01`, `θ = 0.5` y `--energy-every 10`. Los nombres de los parámetros también son los mismos (SPEC §2).

### Trabajo

Con el mismo archivo `data/uniform_20000.txt` (MD5 `980E2581920AF9AEF578CB2A95C35C33`), θ = 0.5 y ε = 0.01:

| Versión | Interacciones por partícula |
|---|---|
| Python (`bh_serial`, paso 0) | 444.8 |
| C/OpenMP (4 hilos, paso 1) | 444.8 |
| MPI (4 procesos, paso 1) | 444.8 |
| CUDA (Colab T4, promedio de 100 pasos) | 445.7 |

Con 100 pasos, la media de los pasos medidos coincide en C/OpenMP, MPI y CUDA (batería del 2026-12-10, 8 workers):

| N | C/OpenMP | MPI | CUDA |
|---|---|---|---|
| 20 000 | 445.7 | 445.7 | 445.7 |
| 50 000 | 541.1 | 541.1 | — |
| 100 000 | 612.0 | 612.0 | — |
| 200 000 | 680.4 | 680.4 | — |

La cifra sube con los pasos porque las partículas se van agrupando. Hasta el 2026-12-10, C/OpenMP imprimía el último paso en vez de la media (448.1 con N = 20 000 y 687.6 con N = 200 000), y parecía que hacía más trabajo que MPI. Ahora imprime la media de los pasos medidos, como pide `SPEC.md` §8 y como hacen MPI y CUDA. Las cuatro versiones tienen el mismo árbol y el mismo criterio de apertura (D4, D5), así que hacen el mismo trabajo. Falta comprobar el paso 0 de CUDA (sección 6).

### Qué mide cada versión

| | Python (`sim_mp`) | C/OpenMP | MPI | CUDA |
|---|---|---|---|---|
| Temporizador | `perf_counter` | `omp_get_wtime` | `MPI_Wtime` + `MPI_Barrier` antes de cada fase | `cudaEvent` |
| Evaluación inicial a₀ (D3) | no se mide | no se mide | no se mide | no se mide |
| Energía | fuera de las fases | fuera de las fases | fuera de las fases | fuera de las fases |
| E/S | fuera | fuera | fuera | fuera; también la copia inicial a la GPU y la final a la CPU |
| Fases | `build` (padre + worker más lento), `comm`, `force` (worker más lento), `integrate` | `bbox`, `sort`, `build` (incluye com), `force`, `integrate` | `bbox`, `sort`, `comm`, `build` (incluye com), `force`, `integrate` | `bbox`, `sort`, `build`, `com`, `force`, `integrate` |
| `total` | suma de las fases (= pared de las fuerzas + integración) | suma de las fases (barrera implícita al final de cada una) | suma de los máximos por fase entre ranks (barrera antes de cada una) | suma de las fases |
| Escribe `_timing.csv` | sí (desde el 2026-12-10; también `sim_serial`) | sí | sí (rank 0) | sí |
| Precisión del recorrido | double | double | double | float (Kahan) |
| Dónde corre | Windows (`py`) | WSL2 | WSL2 | Colab, Tesla T4 |

En las cuatro versiones, la evaluación inicial funciona como paso de calentamiento: ya creó el `Pool`, el contexto CUDA y los buffers. Por eso cumple lo que pide la SPEC ("se descarta el paso de calentamiento") sin descartar un paso adicional.

---

## 2. Diferencias que invalidan la comparación

Si cualquiera de estas condiciones no se cumple, los números no se pueden poner en la misma tabla.

1. **Distinta entrada o distintos parámetros.** Todas las versiones usan los mismos archivos `data/uniform_N.txt`, generados con `tools.gen_uniform` y semilla N. Hay que comparar el MD5 local con el de Colab y anotar los dos. θ, ε, dt y el número de pasos deben ser iguales.
2. **Número de pasos por defecto de los scripts.** `c/openmp/bench.sh` y `c/mpi/bench.sh` usan `STEPS=10` por defecto. Para este protocolo hay que poner `STEPS=100`, o comparar solo el tiempo por paso.
3. **Energía activa.** Toda corrida medida usa `--energy-every 0`. La energía es O(N²): no entra en las fases, pero calienta la CPU y ensucia la caché. T6 se comprueba en corridas aparte.
4. **Cómo se suman las fases.** MPI suma el máximo de cada fase entre ranks. Como hay una barrera antes de cada fase, esa suma es prácticamente el tiempo de pared del bucle, sin contar la latencia de las propias barreras. OpenMP hace algo equivalente: cada `parallel for` termina con una barrera implícita y su `total` es la suma de las fases. Por eso los dos totales son comparables.
   - Lo que invalidaría la comparación es usar en una versión el tiempo de pared y en otra la suma de fases, o el tiempo de cálculo sin esperas (`force_seconds` de MPI) frente al tiempo de la fase.
   - Las barreras impiden que el desbalance de una fase se compense en la siguiente. Eso se anota al interpretar MPI, pero no invalida la medición.
5. **Usar `bench_strategies` para Python.** Mide evaluaciones sueltas (`steps = 1`, `rep = median3`), no el bucle de pasos, y no sirve para estas tablas. Hay que usar el `_timing.csv` de `sim_mp` y `sim_serial`.
6. **Distinto sistema operativo en la misma máquina.** Python corre en Windows y C/MPI en WSL2. El planificador y la asignación a núcleos P/E son distintos. Hay que correr todo en el mismo entorno (sección 6), o anotarlo en cada tabla y no calcular speedups cruzados.
7. **Distinta máquina.** CUDA corre en una T4 de Colab y las demás versiones en el portátil. Comparar CUDA con la CPU solo vale como "tiempo por paso en el hardware disponible", nunca como speedup paralelo. La precisión también es distinta (float frente a double).
8. **Afinidad y topología.** La CPU (i5-13420H) tiene 4 núcleos P con HT y 4 núcleos E: 8 físicos y 12 lógicos. WSL2 la presenta como 6 núcleos × 2 hilos, así que `OMP_PLACES=cores` dentro de WSL **no** corresponde a los núcleos reales. Ningún script fija hoy `OMP_PLACES`/`OMP_PROC_BIND` (ENV-1). El valor debe ser el mismo en todas las corridas y quedar anotado.
9. **Estado térmico y de energía.** El portátil debe estar enchufado, con el plan de máximo rendimiento y sin otras cargas. Si las repeticiones se corren seguidas por número de workers, el calentamiento perjudica a los últimos casos: hay que alternarlas (ver 3.4).
10. **Base del speedup (D17).** El speedup es respecto a la misma versión con 1 worker. En Python, "1 worker" es un `Pool` de 1 proceso más el padre, que construye el árbol. La versión serial se reporta como referencia adicional, nunca como base silenciosa.
11. **Python con menos pasos (D13).** Si Python no puede correr 100 pasos con N grande, se compara el tiempo **por paso** y la tabla lo dice. Nunca se mezclan totales con distinto número de pasos.

---

## 3. Procedimiento

### 3.1 Antes de medir

- Pasan T3–T7 en la versión que se va a medir (SPEC §6) y T9 en CUDA.
- Compilación según D18: `make c mpi` (`-O3 -march=native`) y `make cuda` (`-O3 -arch=native`). Se anota la versión de gcc, de nvcc y de numpy.
- La máquina de referencia está acordada (D16).

### 3.2 Entradas

```
py -m tools.gen_uniform --n 20000  --out data/uniform_20000.txt
py -m tools.gen_uniform --n 50000  --out data/uniform_50000.txt
py -m tools.gen_uniform --n 100000 --out data/uniform_100000.txt
py -m tools.gen_uniform --n 200000 --out data/uniform_200000.txt
py -m tools.gen_concentrated --n 50000 --out data/concentrated_50000.txt   # desbalance
```

Se anota el MD5 de cada archivo (`Get-FileHash -Algorithm MD5` o `md5sum`). En Colab hay que obtener el mismo MD5.

### 3.3 Matriz de corridas

| | Valor |
|---|---|
| N | 20 000, 50 000, 100 000, 200 000 (uniforme); 50 000 concentrada para el desbalance |
| θ, ε, dt | 0.5, 0.01, 1e-3 |
| Pasos | 100 (Python: ver D13) |
| Workers (Python, OpenMP, MPI) | 1, 2, 4, 8; más 12 (= hilos lógicos) y 16 (> hilos lógicos) |
| CUDA | `warp`, bloque 128, `morton`; comparación de estrategias con N = 100 000 |
| Repeticiones | 3. Si (máx − mín) / mediana > 10 %, se pasa a 5 |
| Estadístico | mediana de cada fase y del total |
| Energía | `--energy-every 0` |

### 3.4 Orden

Por cada N, una pasada recorre todos los números de workers (1, 2, 4, 8, 12, 16), y se repite la pasada 3 veces. No se hacen las 3 repeticiones de un mismo caso seguidas. Así el calentamiento del portátil se reparte entre todos los casos.

### 3.5 Comandos

- **OpenMP** (WSL): `STEPS=100 REPS=3 THREADS="1 2 4 8 12 16" MACHINE=<máquina> bash c/openmp/bench.sh data/uniform_N.txt`
- **MPI** (WSL): `STEPS=100 REPS=3 PROCS="1 2 4 8 12 16" MACHINE=<máquina> bash c/mpi/bench.sh data/uniform_N.txt`. Por defecto el script **no** incluye 12 y 16, aunque su comentario lo diga. Usa `--oversubscribe`.
- **Python** (paralela): `py -m python_mp.sim_mp --input data/uniform_N.txt --steps S --workers W --energy-every 0 --machine <máquina> --rep R --out out/bench_py/run_wW_rR`. Escribe `<out>_timing.csv`. No hay script de batería: los CSV se juntan como en los `bench.sh` (cabecera una vez y las demás filas).
- **Python** (serial, referencia): `py -m python_mp.sim_serial` con los mismos parámetros. Escribe `version = python_serial`.
- **CUDA:** el notebook `cuda/barnes_hut_cuda.ipynb`, sección 7 (fases) y 8 (estrategias). Escribe `out/bench_cuda/cuda_timing_all.csv`.

Los CSV finales se guardan en `bench/results/`, con el nombre `<versión>_<distribución>_<N>_<máquina>.csv`. `py tools/summarize_timing.py <csv>` da la mediana, el speedup y la eficiencia.

### 3.6 Entorno que se registra con cada medición

CPU, núcleos físicos y lógicos (y lo que ve WSL), RAM, sistema operativo y versión de WSL, compilador y flags, `OMP_PLACES`/`OMP_PROC_BIND`, versión de OpenMPI, versiones de Python y numpy, GPU, driver y versión de CUDA, fecha, y si el equipo estaba enchufado.

---

## 4. Tablas de resultados

### 4.1 Escalado por versión (una tabla por versión, distribución y N)

Versión: ____ · Distribución: ____ · N = ____ · Máquina: ____ · Pasos: ____ · Mediana de __ repeticiones

| Workers | Ordenamiento (bbox + sort) | Construcción (build + com) | Comunicación | Fuerza | Integración | Total (s) | ms/paso | Speedup | Eficiencia | Desbalance (máx/medio) | Interacciones/partícula |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | | | | | | | | 1.00 | 1.00 | | |
| 2 | | | | | | | | | | | |
| 4 | | | | | | | | | | | |
| 8 | | | | | | | | | | | |

- **Comunicación:** `comm` en MPI y en Python. En Python es todo lo que no es construir ni recorrer: copia a memoria compartida, envío y recogida del `Pool`, espera y reparto. En OpenMP no aplica.
- **Python:** ordenamiento y construcción van juntos en `build`. El árbol lo construye el padre en serie (con `shared`), y `build` suma además lo que tarda el worker más lento en abrirlo. `force` es el recorrido de ese mismo worker.
- **MPI:** se añaden columnas con los bytes enviados por paso (total y máximo por rank).
- Speedup = total(1) / total(W). Eficiencia = speedup / W.

### 4.2 Más workers que núcleos

Misma versión, distribución y N que 4.1.

| Workers | Qué significa en esta CPU | Total (s) | ms/paso | Speedup | Eficiencia | Cambio frente a 8 workers |
|---|---|---|---|---|---|---|
| 8 | = núcleos físicos (4 P + 4 E) | | | | | — |
| 12 | = hilos lógicos (usa HT de los P) | | | | | |
| 16 | > hilos lógicos (sobresuscripción) | | | | | |

Si la máquina de D16 es otra, la columna "Qué significa" se rehace con su topología.

### 4.3 CUDA por fase

Máquina: ____ (GPU, driver, CUDA) · θ = 0.5 · estrategia `warp`, bloque 128, `morton` · 100 pasos · mediana de 3

| N | Ordenamiento (bbox + sort) | Construcción (build + com) | Recorrido (force) | Integración | Total (s) | ms/paso | Interacciones/s | Recorrido / total |
|---|---|---|---|---|---|---|---|---|
| 20 000 | | | | | | | | |
| 50 000 | | | | | | | | |
| 100 000 | | | | | | | | |
| 200 000 | | | | | | | | |

`cuda/README.md` tiene una primera medición en Colab T4 (2026-12-10) que sirve de ejemplo. Se repite al cerrar D16.

### 4.4 Resumen entre versiones

Uniforme, θ = 0.5, mejor configuración de cada versión. Se compara solo el tiempo por paso.

| N | Python serial | Python (W = __) | OpenMP 1 hilo | OpenMP (W = __) | MPI (P = __) | CUDA | Máquina(s) |
|---|---|---|---|---|---|---|---|
| 20 000 | | | | | | | |
| 50 000 | | | | | | | |
| 100 000 | | | | | | | |
| 200 000 | | | | | | | |

La columna de CUDA lleva una nota: otra máquina y precisión float.

---

## 5. Estimación de duración

La batería completa no se ha corrido. Medido el 2026-12-10 en el portátil de Esteban:

- **Python serial:** con N = 20 000, una evaluación tardó entre 5 y 8.5 s. 100 pasos son 9–14 min por corrida, y con N = 200 000 serían horas. Por eso hace falta resolver D13.
- **OpenMP y MPI:** 4 N × 6 números de workers × 3 repeticiones × 100 pasos se estima en 1–2 h por versión.
- **CUDA:** unos 2 min para todo el notebook.

---

## 6. Huecos antes de medir

| # | Hueco | Qué hacer | Bloquea |
|---|---|---|---|
| 1 | ~~`sim_mp` no escribe `_timing.csv`~~ | Hecho el 2026-12-10 (`python_mp/timing.py`; también en `sim_serial`). Falta un script de batería como los `bench.sh` | — |
| 2 | Ninguna versión escribe el tiempo de pared del bucle | Opcional: añadir una fila `wall` en OpenMP y MPI para comprobar que la suma de fases no deja fuera nada (latencia de barreras, `memcpy` del costo) | Nada; es una comprobación |
| 3 | Python en Windows, C/MPI en WSL2 | Decidir si Python se corre en WSL (requiere `sudo apt install python3-numpy`) o se documenta la diferencia | Speedups entre versiones de CPU |
| 4 | Afinidad sin fijar y topología falsa en WSL (6 × 2) | Prueba corta de 8 hilos con `OMP_PROC_BIND=false` y con `OMP_PLACES=threads OMP_PROC_BIND=spread`. Fijar el mejor en ENV-1 | Repetibilidad de 8–16 workers |
| 5 | `bench.sh` usa `STEPS=10`; el de MPI no incluye 12 y 16 | Pasar los valores del protocolo, o cambiar los valores por defecto | Comparación del total |
| 6 | D13 (pasos de Python con 200k) pendiente | Preguntar al profesor; mientras tanto, ms/paso con 10 pasos en Python | Tabla 4.4 |
| 7 | D16 (máquina de referencia) pendiente | Elegir la máquina; registrar la de Juancho en `DECISIONS.md` §3 | Todas |
| 8 | Interacciones de CUDA en el paso 0 sin comprobar | En Colab, `--steps 0` con N = 20 000; debe dar 444.8 | Comprobación de trabajo igual |
| 9 | Igualdad de entradas entre Windows/WSL y Colab | Comparar los MD5 de `data/uniform_*.txt` | Todas |
| 10 | Repeticiones alternadas | Los `bench.sh` hacen las repeticiones seguidas por número de workers. Cambiar el orden o lanzar una pasada por repetición | Sesgo térmico |
