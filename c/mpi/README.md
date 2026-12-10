# c/mpi/: versión MPI

C con OpenMPI (D14). Reutiliza `c/core/`: lector, claves de Morton, octree, kick, drift. Mismos parámetros y salidas que las demás versiones (SPEC §1, §2). Las fuerzas son **idénticas byte a byte** a las de la versión OpenMP con cualquier número de procesos.

| Archivo | Qué hace |
|---|---|
| `decomp.c` | Cubo raíz global, cortes de la curva de Morton por costo y migración de partículas |
| `let.c` | Celdas rama, árbol superior, árbol esencial local (exportar e importar) y recorrido |
| `main.c` | Parámetros, reparto inicial, bucle KDK, energía, salidas y resumen |
| `timer.h` | Tiempos por fase con `MPI_Barrier` antes de cada fase (SPEC §8) |
| `bench.sh` | Escalado con 1, 2, 4 y 8 procesos |

## Compilar y ejecutar (WSL)

```bash
sudo apt-get install -y build-essential openmpi-bin libopenmpi-dev   # una sola vez
make mpi
mpirun --oversubscribe -np 4 ./bin/bh_mpi --input data/uniform_20000.txt --out out/mpi_20000
```

- `--oversubscribe`: WSL informa menos núcleos de los que hay (6 en vez de 8), y sin esta opción OpenMPI no deja lanzar 8 procesos.
- `--workers` se acepta por compatibilidad con la interfaz común, pero el número de procesos lo fija `mpirun -np` (si no coinciden, se avisa).
- Parámetros propios de esta versión: `--balance cost|count` (peso de cada partícula al repartir), `--machine` y `--rep`.

Además de las salidas comunes, imprime:

- el desbalance (máximo / medio) del tiempo de fuerzas y de las interacciones;
- los bytes enviados por paso;
- el tamaño del árbol esencial de cada rank.

Pruebas: `py -m unittest -v tests.test_c_mpi` (desde Windows; lanza `wsl -- mpirun`). Medición:

```bash
bash c/mpi/bench.sh data/uniform_20000.txt                     # 1, 2, 4 y 8 procesos
BALANCE=count PROCS="4 8" bash c/mpi/bench.sh data/concentrated_50000.txt
```

`data/concentrated_50000.txt` se genera con `py -m tools.gen_concentrated --n 50000 --out data/concentrated_50000.txt` (SPEC §7: 95 % de las partículas en un volumen de 1e-3).

## Particionado: curva de Morton cortada por costo (MPI-1)

En cada evaluación de fuerzas:

1. **Cubo raíz global** con un `MPI_Allreduce` de mínimos y máximos. Todos usan el mismo cubo, así que la clave de Morton de cada partícula es la misma que en la versión serial.
2. **Cortes**: el rank r se queda con las claves de `[corte_r, corte_r+1)`. El peso de una partícula es su número de interacciones en la evaluación anterior + 1 (`--balance count`: peso 1).
   - Cada corte se busca **por bisección sobre el valor de la clave**: 64 iteraciones, cada una con un `MPI_Allreduce` de P−1 sumas enteras.
   - Así nadie ordena ni reúne todas las claves, y como las sumas son exactas, todos los ranks llegan a los mismos cortes.
   - Las partículas con la misma clave van siempre al mismo rank.
3. **Migración** con `MPI_Alltoall` (cuántos) y `MPI_Alltoallv` (posición, velocidad, masa, índice original y costo).

Los tramos de la curva de Morton son compactos en el espacio, así que cada rank necesita poco del árbol de los demás.

## Qué parte del árbol recibe cada proceso (MPI-2)

Nadie guarda el árbol completo. Cada rank construye el árbol de **sus** partículas dentro del cubo global (`octree_build_in_cube`), y luego:

1. **Celdas rama.** Una celda es *pura* si todas sus partículas, sumando las de todos los ranks, son de un mismo rank. Como los tramos de claves están ordenados, basta con comparar con la mayor clave del rank anterior y la menor del siguiente. Las ramas de un rank son sus celdas puras maximales, y su subárbol es idéntico al del árbol global.
2. **Árbol superior.** Cada rank publica sus ramas (nivel y prefijo de Morton, `MPI_Allgatherv`). Con esa lista, todos arman las celdas compartidas por encima de las ramas, que son pocas (cientos).
3. **Cajas.** Cada rank publica las cajas envolventes de sus partículas: una por grupo de ramas con el mismo antecesor de nivel 3. Una sola caja no sirve: un tramo de la curva que cruza el borde de un octante grande queda en dos pedazos lejanos, y su caja abarcaría casi todo el dominio.
4. **Árbol esencial.** Para cada rank destino r, cada rank q recorre sus ramas y decide nodo por nodo:
   - **celda interna aceptada** para cualquier punto de todas las cajas de r (`s < θ·d_min`): se envía solo su masa y su centro de masa, sin hijos;
   - **si no**, se abre;
   - **hojas**: se envían sus partículas (nunca se podan, porque la versión serial las suma partícula a partícula).

   Todo va en un único `MPI_Alltoallv`. La prueba con `d_min` usa las mismas operaciones que el recorrido, y el redondeo es monótono, así que es **exacta**: una celda podada es una celda que la versión serial habría aceptado para cada partícula de r.
5. **Recorrido.** Cada rank arma su árbol (superior + ramas propias completas + lo recibido) y lo recorre con las mismas reglas y el mismo orden que `c/core/force.c`. Las celdas podadas se suman como monopolo.

Tamaño del árbol que recorre cada rank, frente al árbol completo (máximo entre ranks, media por paso):

| Distribución | Árbol completo | 2 procesos | 4 procesos | 8 procesos |
|---|---:|---:|---:|---:|
| Uniforme, N = 20000 | 29483 nodos | 18554 (63 %) | 12196 (41 %) | 8282 (28 %) |
| Uniforme, N = 100000 | 148841 | 85893 (58 %) | 49995 (34 %) | 30255 (20 %) |
| Concentrada (SPEC §7), N = 50000 | 75205 | 47456 (63 %) | 31682 (42 %) | 23407 (31 %) |

Con una sola caja por rank, el rank con las partículas sueltas de la distribución concentrada recibía 75114 nodos: prácticamente el árbol completo. Con N = 100000 y 8 procesos se envían 5.3 MB por paso en total (0.7 MB por rank). Replicar el árbol completo costaría unos 9 MB **por rank**.

## Comunicación por evaluación de fuerzas

| Fase | Colectiva | Datos |
|---|---|---|
| bbox | `MPI_Allreduce` | 6 doubles |
| sort | `MPI_Allreduce` × 65 | peso total + P−1 enteros por iteración |
| comm | `MPI_Alltoall` + `MPI_Alltoallv` | partículas que cambian de rank (9 doubles cada una) |
| comm | `MPI_Allgather` | rango de claves de cada rank |
| comm | 2 `MPI_Allgather` + 3 `MPI_Allgatherv` | ramas (nivel, prefijo) y cajas |
| comm | `MPI_Alltoall` + `MPI_Alltoallv` | árbol esencial para cada destino |

En los pasos con energía se suman un `MPI_Allgatherv` de posiciones y masas (la U directa es O(N²)) y un `MPI_Allreduce`. Al final, `MPI_Gatherv` al rank 0 para escribir en el orden original.

## Bloqueos (deadlocks)

- **Solo colectivas** (no hay `Send`/`Recv`), y todos los ranks las llaman en la misma secuencia. Los `if (n > 0)` solo protegen cálculo local, nunca una colectiva: los ranks sin partículas siguen participando (lo prueba `test_mas_procesos_que_particulas`, con 5 partículas y 8 procesos).
- **El número de iteraciones de la bisección es fijo** (64), y sus decisiones dependen de sumas enteras que todos reciben iguales.
- **Los tamaños de cada `Alltoallv` y `Gatherv`** se intercambian antes con `Alltoall` o `Gather`.
- **Errores:**
  - la lectura de la entrada y la carpeta de salida se comprueban en el rank 0, que difunde el resultado con `MPI_Bcast` antes de cualquier otra comunicación (lo prueba `test_error_de_lectura_termina_sin_bloquearse`);
  - las opciones las leen todos los ranks por igual;
  - cualquier otro error usa `MPI_Abort`, que termina a todos.
- **Tiempo límite en las pruebas:** cada corrida tiene 300 s, así que un bloqueo haría fallar la prueba en lugar de colgarla.

## Mediciones (portátil de Esteban)

i5-13420H (4 núcleos P con hyperthreading + 4 núcleos E), WSL2, OpenMPI de Ubuntu 26.04, gcc 15.2, `-O3 -march=native`, θ = 0.5, ε = 0.01. Mediana de 3 repeticiones; máximo entre ranks por fase (SPEC §8), sin la evaluación inicial. Speedup respecto a 1 proceso (D17).

Uniforme, N = 20000, 10 pasos, `--balance cost`:

| Procesos | sort | comm | build | force | total (s) | Speedup | Eficiencia |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.009 | 0.010 | 0.032 | 0.557 | 0.610 | 1.00 | 1.00 |
| 2 | 0.005 | 0.008 | 0.018 | 0.294 | 0.330 | 1.85 | 0.92 |
| 4 | 0.004 | 0.008 | 0.014 | 0.219 | 0.246 | 2.48 | 0.62 |
| 8 | 0.004 | 0.009 | 0.011 | 0.145 | 0.170 | 3.58 | 0.45 |

Uniforme, N = 100000, 5 pasos: speedup 1.80 (2), 2.71 (4) y 3.67 (8). Las interacciones quedan perfectamente repartidas (desbalance 1.000), y el tiempo de fuerzas, con un desbalance de 1.01–1.08.

La eficiencia cae desde 4 procesos, aunque el trabajo está repartido. La causa probable es el hardware: con un solo proceso el núcleo funciona a su frecuencia máxima, y con 8 entran núcleos E o hyperthreading. La comunicación (`comm`) es < 6 % del total.

### Desbalance con distribuciones concentradas

5 pasos, N = 50000, fase de fuerzas (máximo entre ranks):

| Distribución | Procesos | `count`: fuerza (s) / desbalance | `cost`: fuerza (s) / desbalance |
|---|---:|---:|---:|
| Concentrada SPEC §7 (95 % en volumen 1e-3) | 4 | 0.601 / 1.12 | 0.608 / 1.05 |
| | 8 | 0.368 / 1.05 | 0.383 / 1.08 |
| Cúmulo gaussiano (50 % con σ = 0.01 en una esquina + 50 % uniforme) | 4 | 0.632 / 1.53 | **0.512 / 1.12** |
| | 8 | 0.449 / 1.56 | **0.335 / 1.09** |

- **Distribución de la SPEC:** el cúmulo es uniforme por dentro y casi todas las partículas cuestan lo mismo, así que repartir por cantidad ya queda balanceado y el costo no aporta.
- **Cúmulo gaussiano:** el costo por partícula varía mucho.
  - Con `count`, el rank que tiene el centro del cúmulo hace 1.5–1.7 veces el trabajo medio.
  - Con `cost`, los ranks del cúmulo se quedan con menos partículas (de 3457 a 11665 por rank con 8 procesos). Las interacciones quedan en 1.02 y la fase de fuerzas baja un 19 % con 4 procesos y un 25 % con 8.
- **El desbalance que queda (~1.1)** viene de que el costo real no es exactamente proporcional a las interacciones (accesos a memoria) y de los núcleos de distinta velocidad.

## Pruebas (`tests/test_c_mpi.py`)

- **T5:** N = 2000, θ = 0.5, con 1, 2, 4 y 8 procesos, frente a `python_mp/bh_serial.py`: error < 1e-10.
- **T3:** θ = 0 frente a la suma directa (3 procesos).
- **T7:** N = 20000 con 2, 4 y 8 procesos y los dos repartos, frente a 1 proceso. Además, comprobado a mano: idénticas byte a byte a la versión OpenMP con 1, 2, 3, 4 y 8 procesos.
- **T8:** distribución concentrada con 50 partículas en el mismo punto, θ = 0.5 y θ = 0, con 2, 4 y 8 procesos.
- **Más procesos que partículas:** 5 partículas y 8 procesos.
- **Leapfrog y energía** iguales a Python (4 procesos, 20 pasos).
- **CSV de tiempos:** las 6 fases de la SPEC (`com` va dentro de `build`) más `total`.
- **Error de lectura:** termina con código ≠ 0 sin bloquearse.
- **AddressSanitizer + UBSan:** sin errores con datos concentrados y 300 partículas en el mismo punto (3 y 8 procesos), y con 5 partículas y 8 procesos. Con el OpenMPI de Ubuntu hace falta `OMPI_MCA_memory=^patcher`; sin eso, hasta un "hola mundo" se cae con ASan.

## Limitaciones

- **Lectura y escritura centralizadas.** El rank 0 lee todo el archivo y reúne el estado final: O(N) de memoria en el rank 0, solo al principio y al final.
- **La energía reúne todas las posiciones** (U directa, O(N²)) en los pasos en que se registra. Son partículas, no el árbol, pero es O(N) por rank: para medir se usa `--energy-every 0`.
- **Lo que sí se replica:** la lista de ramas, las cajas y el árbol superior, que son O(P log N).
- **Con θ = 0** no se puede podar nada: cada rank recibe todo, como exige la suma exacta.
- **Partículas con la misma clave de Morton** (puntos repetidos) no se pueden separar entre ranks. Con 300 partículas en el mismo punto y 8 procesos, el desbalance de interacciones llega a 2.0.
- **El costo** es el número de interacciones del paso anterior: si la distribución cambia mucho en un paso, el reparto llega tarde.
- **Un hilo por proceso** (sin MPI + OpenMP híbrido).
- **Tamaño de los mensajes:** los conteos son `int`, así que cada mensaje admite hasta 2^31 doubles (de sobra para N ≤ 10^6).
