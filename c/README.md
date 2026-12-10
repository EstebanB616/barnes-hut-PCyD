# c/: versiones en C

`c/core/` es el núcleo compartido por la versión OpenMP y la de MPI. `c/openmp/` es el programa principal con OpenMP; la versión MPI está documentada en [mpi/README.md](mpi/README.md).

| Archivo | Qué hace |
|---|---|
| `core/particles.c` | Lectura tolerante (SPEC §1) y escritura con `%.17g` |
| `core/morton.c` | Cubo raíz (reducción), claves de Morton de 63 bits y merge sort paralelo con tareas |
| `core/octree.c` | Construcción paralela del octree a partir del orden de Morton |
| `core/force.c` | Recorrido de Barnes–Hut y reparto de partículas entre hilos |
| `core/integrate.c` | Kick, drift y energía |
| `openmp/main.c` | Parámetros de la SPEC, bucle leapfrog KDK y salidas |
| `openmp/bench.sh` | Escalado con 1, 2, 4, 8, 12 y 16 hilos |

Mismo contrato que la versión Python: fórmula con suavizado Plummer, criterio `s/d < θ` con d al centro de masa, regla de la celda propia, leapfrog KDK, mismos parámetros y salidas. Las fuerzas coinciden con `python_mp/bh_serial.py` con un error relativo < 1e-10 (T5).

## Compilar (WSL)

Hace falta `gcc` y `make` en Ubuntu (una sola vez):

```bash
sudo apt-get update && sudo apt-get install -y build-essential
```

Desde la raíz del repo, dentro de WSL:

```bash
make c
```

Crea `bin/bh_omp` con `-O3 -march=native -fopenmp`, sin `-ffast-math` (D18).

## Ejecutar

Los datos se generan desde Windows (necesitan numpy):

```powershell
py -m tools.gen_uniform --n 20000 --out data/uniform_20000.txt
```

En WSL:

```bash
./bin/bh_omp --input data/uniform_20000.txt --workers 8 --out out/omp_20000
```

Parámetros de la SPEC: `--input --steps --dt --eps --theta --workers --energy-every --dump-acc --out`. Adicionales (solo de esta versión): `--schedule dynamic|costzones|static`, `--machine`, `--rep`.

Salidas: `<out>_final.txt`, `<out>_energy.csv`, `<out>_acc.txt` (con `--dump-acc`) y `<out>_timing.csv` (SPEC §8: `bbox`, `sort`, `build`, `force`, `integrate`, `total`, sin la evaluación inicial).

## Medir con 1, 2, 4 y 8 hilos

En WSL, después de `make c`:

```bash
bash c/openmp/bench.sh data/uniform_20000.txt
```

Por defecto: 10 pasos, 3 repeticiones, hilos `1 2 4 8 12 16`, reparto `dynamic`, energía desactivada. Se cambia con variables, por ejemplo `STEPS=20 THREADS="1 2 4 8" SCHEDULE=costzones bash c/openmp/bench.sh ...`. Al final imprime la mediana por fase, el speedup y la eficiencia (`tools/summarize_timing.py`, que solo usa la biblioteca estándar). Los CSV quedan en `out/bench_omp/` (formato SPEC §8).

### Medición en el portátil de Esteban

i5-13420H (4 núcleos P con hyperthreading + 4 núcleos E, 12 hilos lógicos), WSL2, gcc 15.2, `-O3 -march=native`, θ = 0.5, ε = 0.01. Mediana de 3 repeticiones; tiempo total de las fases, sin la evaluación inicial. Speedup respecto a 1 hilo.

Distribución uniforme, N = 20000, 10 pasos, reparto `costzones`:

| Hilos | sort | build | force | total (s) | Speedup | Eficiencia |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.077 | 0.065 | 1.996 | 2.142 | 1.00 | 1.00 |
| 2 | 0.042 | 0.069 | 0.974 | 1.090 | 1.96 | 0.98 |
| 4 | 0.033 | 0.052 | 0.492 | 0.582 | 3.68 | 0.92 |
| 8 | 0.026 | 0.037 | 0.390 | 0.457 | 4.69 | 0.59 |
| 12 | 0.053 | 0.049 | 0.299 | 0.419 | 5.11 | 0.43 |

Distribución uniforme, N = 100000, 5 pasos, `costzones`: speedup 1.90 (2 hilos), 3.57 (4), 4.28 (8) y 3.29 (12).

Hasta 4 hilos la escala es casi lineal (4 núcleos P). Desde el 5.º hilo entran los núcleos E, más lentos, o el hyperthreading, y la eficiencia cae a ~0.55. Con 12 hilos y N = 100000 empeora; probablemente porque WSL comparte la CPU con Windows y no queda ningún núcleo libre (no se midió por separado). La construcción (bbox + sort + build) es ~7 % del tiempo con 1 hilo y ~14 % con 8 (Amdahl).

Comparación de repartos, cúmulo concentrado (N = 50000: la mitad en una gaussiana con σ = 0.01 y la otra mitad uniforme), 5 pasos, fase `force`:

| Reparto | 4 hilos (s) | Desbalance | 8 hilos (s) | Desbalance |
|---|---:|---:|---:|---:|
| `static` | 1.741 | 1.47 | 1.219 | 1.56 |
| `costzones` | 1.390 | 1.08 | 0.947 | 1.11 |
| `dynamic` | 1.138 | 1.00 | 0.895 | 1.00 |

Por eso `dynamic` quedó por defecto: ajusta el reparto sobre la marcha, también con núcleos de distinta velocidad. `costzones` corrige casi todo el desbalance de `static`, pero el número de interacciones solo aproxima el costo real y supone que todos los hilos van igual de rápido. Con datos uniformes los tres repartos dan casi lo mismo (8 hilos, N = 20000: `static` 0.467 s, `costzones` 0.457 s, `dynamic` 0.434 s).

## Construcción paralela del árbol (OMP-1)

Se construye **a partir del orden de Morton, sin candados**:

1. **Cubo raíz** con una reducción `min`/`max` y **clave de Morton** de 63 bits por partícula (cada hilo escribe solo las claves de sus partículas). Cada grupo de 3 bits de la clave es el octante en un nivel: `(bx << 2) | (by << 1) | bz`, igual que en Python.
2. **Ordenamiento** por clave con un merge sort de tareas (desempate por índice, para que el orden no dependa de los hilos). Después, las partículas de cualquier celda forman un rango contiguo `[start, end)` y los hijos de una celda son subrangos que se encuentran con búsquedas binarias.
3. **Conteo**: una pasada recursiva con tareas cuenta los nodos (solo lee las claves). Con ese número se reserva la memoria exacta **antes** de escribir el árbol; así nunca hay que agrandarla en medio de la región paralela.
4. **Construcción**: la misma recursión con tareas. Cada nodo tiene un único escritor:
   - el padre reserva un bloque contiguo para sus hijos con un contador atómico (`#pragma omp atomic capture`), así dos tareas nunca reciben los mismos índices;
   - el padre escribe el lado de cada hijo antes de crear su tarea;
   - la tarea de cada nodo escribe sus demás campos;
   - la masa y el centro de masa del padre se suman **después de `taskwait`**, cuando sus hijos ya terminaron.

   Los rangos de menos de 2048 partículas se construyen en serie dentro de su tarea (crear tareas para subárboles diminutos cuesta más de lo que ahorra). Al final se comprueba que el número de nodos construidos coincida con el contado.

Los índices de los nodos pueden variar entre ejecuciones (dependen de qué tarea reserva primero), pero la forma del árbol, el orden de los hijos y los valores no. Por eso las fuerzas son **idénticas con 1, 2, 4 u 8 hilos** (lo comprueba T7).

Se descartó la **inserción con candados** porque obliga a bloquear nodos en cada inserción (mucha contención en los niveles altos, justo con distribuciones concentradas) y porque el árbol resultante depende del orden de inserción.

## Balance de carga (OMP-2)

`--schedule`:

- `dynamic` (por defecto): `schedule(dynamic, 64)` sobre el orden de Morton. Cada hilo toma el siguiente bloque de 64 partículas cuando termina el anterior. Los bloques son vecinos en el espacio, así que se aprovecha la caché.
- `costzones`: las partículas, en orden de Morton, se cortan en tantos trozos contiguos como hilos, todos con el mismo costo total. El costo de una partícula es su número de interacciones en el paso anterior (+1).
- `static`: reparto en bloques iguales, sin tener en cuenta el costo. Sirve para mostrar el desbalance con distribuciones concentradas.

El programa imprime el desbalance medio de la fase de fuerzas (tiempo del hilo más lento / tiempo medio).

## Revisión de escrituras compartidas

| Lugar | Escritura | Por qué es segura |
|---|---|---|
| `root_cube` | `xmin`, `xmax`, … | `reduction(min/max)`: cada hilo usa una copia privada |
| `morton_keys` | `keys[i]` | cada iteración escribe su propio `i` |
| `merge_sort` | `a[lo..hi)`, `tmp[lo..hi)` | las dos mitades son disjuntas; la mezcla espera a `taskwait` |
| `sort_by_key`, `octree_build` | `order[k]`, `rank[order[q]]` | `order` es una permutación: cada iteración escribe una posición distinta |
| `count_nodes` | `counts[o]` | cada tarea escribe una casilla distinta; se suma después de `taskwait` |
| `build_node` | `t->n_nodes` | solo con `atomic capture` durante la región paralela |
| `build_node` | campos del nodo | un único escritor por campo (el padre: `size`; la tarea del nodo: el resto) |
| `build_node` | masa y centro de masa del padre | se leen los hijos después de `taskwait` |
| `ensure_capacity` | `realloc` de los arreglos | fuera de toda región paralela |
| `accelerations` | `ax[i]`, `ay[i]`, `az[i]`, `interactions[i]` | cada posición `q` la procesa un hilo, e `i = order[q]` es distinta para cada `q` |
| `accelerations` | `bounds`, `thread_seconds` (punteros) | se crean en `single`; la barrera implícita los publica antes de usarlos |
| `accelerations` | `thread_seconds[tid]` | cada hilo, su casilla |
| `kick`, `drift` | `vx[i]`, `x[i]`, … | cada iteración su propio `i` |
| `energy` | `K`, `U`, `px`, … | `reduction(+)` |

Lecturas durante el recorrido: el árbol y las posiciones no cambian mientras se calculan las fuerzas (se construyen antes y el siguiente drift ocurre después de la región paralela).

Comprobaciones hechas:

- **Determinismo**: las aceleraciones y el estado final son idénticos byte a byte con 1, 2, 4, 8 y 12 hilos y con los tres repartos (T7 con N = 20000, y 60 corridas de 3 pasos con 12 hilos sobre el cúmulo de N = 50000). Una carrera en la construcción cambiaría el árbol y, con él, los bits del resultado.
- **AddressSanitizer + UBSan** (`-fsanitize=address,undefined`): sin errores con N = 20000 y con 10000 partículas casi coincidentes (hojas a profundidad máxima).
- **ThreadSanitizer**: no sirve con el gcc de Ubuntu, porque libgomp no está instrumentada y TSan no ve las barreras, los `taskwait` ni las reducciones. Por eso marca falsos positivos incluso entre regiones paralelas distintas. Para usarlo haría falta clang con Archer.
