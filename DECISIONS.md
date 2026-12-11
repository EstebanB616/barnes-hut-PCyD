# Registro de decisiones

Este archivo registra **qué se acordó, cuándo y quién**. El contrato técnico está en [SPEC.md](SPEC.md):

- `D1`–`D20`: decisiones del contrato común. El valor vigente está en SPEC.md §9; aquí solo se anota cuándo pasan a *acordada* o cambian.
- `CORE-`, `PY-`, `OMP-`, `MPI-`, `CU-`, `ENV-`: decisiones de diseño internas de cada versión, que no obligan a las demás.

Cómo se registra un cambio: se añade una fila al registro de la sección 4 y, si es un D#, se actualiza también SPEC.md en el mismo pull request.

Equipo: Esteban y Juancho.

---

## 1. Estado de las decisiones del contrato (SPEC.md §9)

| # | Tema | Estado | Fecha | Acordado por |
|---|---|---|---|---|
| D1 | Valor de ε | propuesta | | |
| D2 | dt | propuesta | | |
| D3 | Variante del leapfrog | propuesta | | |
| D4 | Distancia y tamaño en el criterio de apertura | propuesta | | |
| D5 | Celda propia con θ > 0.577 | propuesta | | |
| D6 | Cubo raíz | propuesta | | |
| D7 | Margen y bits de Morton | propuesta | | |
| D8 | Hojas y bucket a profundidad máxima | propuesta | | |
| D9 | Precisión en CUDA / cuadrupolo | propuesta (implementada en CUDA: recorrido en float con suma de Kahan, resto en double, sin cuadrupolo) | | |
| D10 | Energía con N grande | propuesta | | |
| D11 | Umbrales de error T4–T6 | acordada (T4: p99 < 2e-2 con θ = 0.5) | 2026-12-10 | Esteban |
| D12 | Formato del archivo de la demo | propuesta | | |
| D13 | Numba y pasos de Python con 200k | acordada (sin Numba; Python mide 10 pasos) | 2026-12-10 | Esteban |
| D14 | Lenguaje e implementación de MPI | propuesta (implementada: C + OpenMPI, reutiliza c/core) | | |
| D15 | OpenMP o pthreads | propuesta | | |
| D16 | Máquina de referencia | acordada (portátil de Esteban, i5-13420H) | 2026-12-10 | Esteban |
| D17 | Base del speedup | propuesta | | |
| D18 | Flags de compilación | propuesta | | |
| D19 | Árbol en CUDA y asignación a warps | propuesta (implementada: octree plano en preorden a partir de las claves ordenadas, un hilo por partícula en orden Morton) | | |
| D20 | Reparto del trabajo y flujo de git | acordada (ver SPEC.md §9; commits directos a `main`) | 2026-12-10 | Esteban |

## 2. Decisiones de diseño por versión

Cada versión tiene un responsable (D20), que es quien propone estas decisiones. No se usaron pull requests: el otro integrante revisa los cambios en `main` y debe poder justificarlos en la sustentación.

| # | Versión | Decisión | Propuesta | Se decide en | Estado |
|---|---|---|---|---|---|
| CORE-1 | Común | Disposición del árbol en memoria | Arreglos planos SoA: `first_child`, `n_children`, `mass`, `com_x/y/z`, `size`, `next` (recorrido sin pila), `first_particle`, `n_particles` | H3 | propuesta |
| PY-1 | Python | Cómo se comparte el árbol | **`shared`**: lo construye el padre y lo deja en `shared_memory`. Se midieron también `rebuild` (cada worker lo reconstruye) y `pickle` (se envía como argumento); ver python_mp/README.md. Pool persistente (`spawn`) | H5 | propuesta (medida en el portátil de Esteban; repetir en la máquina de D16) |
| OMP-1 | C/OpenMP | Construcción paralela del árbol | A partir del orden Morton (sin candados): merge sort con tareas, conteo de nodos y construcción recursiva con tareas; hijos reservados con `atomic capture`. Ver c/README.md | H7 | implementada (propuesta) |
| OMP-2 | C/OpenMP | Balanceo de carga entre hilos | **`schedule(dynamic, 64)`** sobre el orden Morton. `costzones` (interacciones del paso anterior) y `static` quedan como opción `--schedule` para comparar | H7 | implementada (medida en el portátil de Esteban) |
| MPI-1 | MPI | Partición del espacio | Curva de Morton cortada por costo acumulado (interacciones del paso anterior + 1). Cortes por bisección sobre el valor de la clave con `MPI_Allreduce` de sumas enteras; migración con `MPI_Alltoallv`. `--balance count` para comparar | H8a | implementada (propuesta) |
| MPI-2 | MPI | Intercambio del árbol | Árbol esencial local: árbol superior armado con la lista de celdas rama (`MPI_Allgatherv`); para cada rank destino se recorre cada rama propia frente a su caja y se envían solo las celdas que puede abrir (las demás, como monopolo sin hijos); `MPI_Alltoallv`. Ver c/README.md | H8b | implementada (propuesta) |
| CU-1 | CUDA | Recorrido | Sin pila: preorden con `skip`. **`warp`** (por defecto): el warp avanza junto y baja si algún hilo abre (`__any_sync`), sin cambiar las interacciones de cada partícula. `thread` queda como opción. Ver cuda/README.md | H9d | implementada (medida en Colab T4) |
| ENV-1 | Entorno | Afinidad de hilos | `OMP_PLACES=cores`, `OMP_PROC_BIND=close`; anotar qué núcleos se usan | H7 | propuesta |
| ENV-2 | Entorno | Ubicación del repo para compilar en WSL | Clonar en `~/` dentro de WSL; OneDrive + `/mnt/c` es lento y sincroniza binarios | H6 | pendiente |

## 3. Máquinas

| Integrante | CPU | Núcleos físicos / lógicos | RAM | SO / WSL |
|---|---|---|---|---|
| Esteban | Intel i5-13420H (4 P con HT + 4 E) | 8 / 12 | 23.6 GB | Windows 11 + WSL2 Ubuntu |
| Juancho | | | | |

GPU: Colab, normalmente T4.

## 4. Registro de cambios

| Fecha | Decisión | Cambio | Motivo / medición | Quién |
|---|---|---|---|---|
| 2026-11-27 | — | Primera versión de decisiones (H0, proyecto individual) | — | Esteban |
| 2026-12-09 | Todas | Se pasa a equipo de dos. El contrato común se mueve a SPEC.md (D1–D20); este archivo queda como registro. La numeración anterior (D1–D26) se sustituye según la tabla de equivalencias | Evitar dos numeraciones D# distintas | Esteban |
| 2026-12-09 | PY-1 | Se propone `shared` frente a `rebuild` y `pickle` | N = 20000, 12 workers: shared 3.02 s, pickle 3.07 s, rebuild 12.4 s por evaluación; rebuild empeora desde 8 workers. Detalle en python_mp/README.md | Esteban |
| 2026-12-09 | OMP-1, OMP-2 | Versión C/OpenMP: árbol por Morton sin candados; reparto `dynamic` por defecto | Cúmulo N = 50000, 8 hilos, fase force: static 1.22 s (desbalance 1.56), costzones 0.95 s (1.11), dynamic 0.90 s (1.00). Uniforme N = 20000: speedup 4.7 con 8 hilos. Detalle en c/README.md | Esteban |
| 2026-12-10 | MPI-1, MPI-2, D14 | Versión MPI: Morton cortada por costo (bisección con Allreduce) y árbol esencial local con una caja por grupo de ramas (nivel 3) | Fuerzas idénticas a OpenMP con 1–8 procesos. Uniforme N = 100000, 8 procesos: speedup 3.7, árbol por rank 20 % del completo, 5.3 MB por paso. Cúmulo gaussiano, 8 procesos: desbalance 1.56 (count) frente a 1.09 (cost). Con una sola caja por rank, un rank recibía casi todo el árbol. Detalle en c/mpi/README.md | Esteban |
| 2026-12-10 | CU-1, D9, D19 | Versión CUDA: árbol plano construido en paralelo desde Morton, recorrido sin pila con estrategia `warp` y acumuladores float con Kahan | Colab T4, uniforme, θ = 0.5, 100 pasos: 1.31 ms/paso con N = 20000 y 8.73 ms/paso con N = 200000 (recorrido 74–83 %; sesión guardada en el notebook). N = 100000, sin orden Morton, `warp` tarda 7.3 veces más (2.69 s frente a 0.366 s en 100 pasos). Con la mediana de 5 rondas de 100 pasos, `warp` es 1.50× más rápido que `thread` (rango < 4 %); con corridas sueltas de 20 pasos había salido entre 0.96× y 1.5×. Sin Kahan, el error T5 llegaba a 1.25e-5; con Kahan, 3.1e-6. T6: deriva de energía 6.5e-6 con N = 20000. compute-sanitizer: 0 errores. Detalle en cuda/README.md | Esteban |
| 2026-12-10 | D11 | Umbral de T4: p99 < 2e-2 con θ = 0.5 (antes 1e-2) | T4, N = 5000: p99 1.6e-2 con θ = 0.5 y 3.8e-3 con θ = 0.3 (2.8 veces más interacciones). Igual en todas las versiones: es error del monopolo, no de la implementación. T5 y T6 cumplen sus umbrales sin cambios | Esteban |
| 2026-12-10 | D13, D16, D20 | Se cierran según lo hecho: sin Numba y 10 pasos en Python; mediciones en el portátil de Esteban; reparto por versiones y commits directos a `main` | Informe, sección 6 | Esteban |

### Equivalencias con la numeración anterior

| Antes | Ahora |
|---|---|
| D1 G = 1, D2 suavizado | SPEC §3 y D1 |
| D3 dt | D2 |
| D4 integrador | D3 |
| D5 criterio de apertura | D4 |
| D6 error de fuerzas, D7 energía | D11 |
| D8 cubo raíz | D6 |
| D9 construcción por Morton | D7 y OMP-1 |
| D10 partículas coincidentes | D8 |
| D11 disposición en memoria | CORE-1 |
| D12 Numba | D13 |
| D13 estrategia Python | PY-1 |
| D14 balanceo | OMP-2 y MPI-1 |
| D15–D16 lenguaje / implementación MPI | D14 |
| D17 intercambio MPI | MPI-2 |
| D18 precisión CUDA | D9 |
| D19 árbol CUDA | D19 |
| D20 recorrido CUDA | CU-1 |
| D21 qué se mide, D22 hilos | SPEC §8 y ENV-1 |
| D23 formato de entrada | SPEC §1 |
| D24 CSV de tiempos | SPEC §8 (el formato cambió) |
| D25 ubicación del repo | ENV-2 |
| D26 una rama por hito | Sustituida por D20 |
