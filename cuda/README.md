# Versión CUDA

Barnes–Hut completo en la GPU, según `SPEC.md`. Se ejecuta en Colab con el notebook [`barnes_hut_cuda.ipynb`](barnes_hut_cuda.ipynb).

| Archivo | Contenido |
|---|---|
| `bh_cuda.cu` | Programa completo: árbol, recorrido, integración, energía y salidas |
| `barnes_hut_cuda.ipynb` | Notebook de Colab: compila, compara con la referencia, corre `compute-sanitizer` y mide |
| `../tests/test_cuda.py` | Pruebas frente a Python. Sin GPU se omiten |

```
make cuda          # bin/bh_cuda      (nvcc -O3 -arch=native)
make cuda-debug    # bin/bh_cuda_dbg  (con -lineinfo, para compute-sanitizer)
./bin/bh_cuda --input data/uniform_20000.txt --steps 100 --theta 0.5 --strategy warp --block 128
```

Mismos parámetros y salidas que las demás versiones (`SPEC.md` §1–§2). Parámetros propios:

| Parámetro | Por defecto | Qué cambia |
|---|---|---|
| `--strategy warp\|thread` | `warp` | Reparto del recorrido (ver abajo) |
| `--block N` | 128 | Hilos por bloque del recorrido, múltiplo de 32 |
| `--assign morton\|input` | `morton` | Qué partícula procesa cada hilo |
| `--machine`, `--rep` | `colab`, 0 | Solo para el CSV de tiempos |

`--workers` se acepta y se ignora.

**Para la demo:** θ y la estrategia están en el bloque `PARÁMETROS PARA LA DEMO`, al principio de `bh_cuda.cu`, y en la primera celda del notebook. Las dos cosas se pueden cambiar por línea de comandos sin recompilar.

## Diseño

Las partículas viven en la GPU durante toda la simulación. La CPU solo lee la entrada, escribe las salidas y lanza los kernels. En cada paso:

1. **`bbox`:** reducción (`thrust::transform_reduce`) de la caja envolvente. El cubo raíz se calcula con las mismas fórmulas que `c/core/morton.c`.
2. **`sort`:** clave de Morton de 63 bits por partícula (misma cuantización en double que en C), `thrust::sort_by_key` (radix sort de CUB) y reordenamiento de **todos** los arreglos de las partículas. Entre pasos quedan guardadas en orden de Morton. Así el ordenamiento parte casi ordenado, y las 32 partículas de un warp son vecinas en el espacio y están contiguas en memoria.
3. **`build`:** árbol aplanado en preorden, construido en paralelo y sin candados (ver abajo).
4. **`com`:** masa y centro de masa de cada nodo a partir de sumas prefijas (`thrust::inclusive_scan`) de `m` y `m·(x − c)`. Un nodo cubre el rango contiguo `[start, end)`, así que su momento es `P[end−1] − P[start−1]`.
5. **`force`:** recorrido sin recursión y sin pila (ver abajo).
6. **`integrate`:** leapfrog KDK en double (`SPEC.md` §5).

### Árbol plano

Con las claves ordenadas, sea `L[i]` el número de niveles que comparten las claves `i` e `i+1` (21 si son iguales). Se calcula con un XOR y `__clzll`. En la posición `s` empiezan:

- los nodos internos de los niveles `L[s−1]+1 … min(L[s], 20)`;
- la hoja de la partícula `s`, de nivel `min(max(L[s−1], L[s]) + 1, 21)`, salvo que `s` repita la clave de la anterior (`L[s−1] = 21`). En ese caso comparte la hoja de profundidad máxima del grupo (D8).

Ordenar los nodos por (posición inicial, nivel) da exactamente el preorden. La construcción tiene tres pasos:

1. un kernel cuenta los nodos de cada posición;
2. `thrust::exclusive_scan` da el índice del primero;
3. otro kernel escribe cada nodo en su lugar.

El fin de cada celda se encuentra con una búsqueda binaria del prefijo. Resulta el mismo octree único de la SPEC (§4): hojas de una partícula, cubo raíz de la SPEC y los mismos 21 niveles. Es la idea de Karras (D19), pero sin pasar por el árbol binario.

Cada nodo `k` guarda `(start, end, skip, hoja)`, más `(com − c, masa)` y el lado en float. En preorden, el primer hijo de un nodo interno es `k + 1`, y `skip` es el primer nodo fuera de su subárbol, es decir, el primer nodo de la posición `end`. Esos dos índices bastan para recorrer el árbol sin pila:

- **abrir** una celda: `k ← k + 1`;
- **aceptarla**, o terminar una hoja: `k ← skip[k]`.

### Reparto del recorrido entre hilos (CU-1)

Un hilo por partícula, y con `--assign morton` el hilo `t` procesa la `t`-ésima en orden de Morton. El criterio es el de la SPEC:

- hoja: suma directa sin la propia partícula;
- celda que contiene a la partícula: se abre siempre (D5);
- otra celda: se acepta si `size < θ·d`, con `d` la distancia al centro de masa (D4).

- **`thread`:** cada hilo recorre el árbol por su cuenta. Los hilos de un warp toman caminos distintos y la GPU los serializa (divergencia).
- **`warp` (por defecto):** los 32 hilos avanzan juntos por el preorden.
  - Cada hilo guarda `wait`, el primer nodo que vuelve a necesitar.
  - En el nodo `k` participan los hilos con `wait ≤ k`.
  - Si alguno lo abre (`__any_sync`), el warp baja a `k + 1`. Si no, salta a `skip[k]`.
  - Todos leen el mismo nodo a la vez (una sola transacción) y no hay divergencia en el control del recorrido.

En las dos estrategias cada partícula hace exactamente las mismas interacciones y en el mismo orden. Por eso el resultado es idéntico bit a bit con cualquier estrategia, tamaño de bloque y asignación, y hay una prueba que lo comprueba. Esto es distinto del voto de warp clásico (Burtscher), que abre una celda para todo el warp si una sola partícula lo necesita: ese voto cambia los resultados respecto a la referencia.

`--assign input` hace que el hilo `t` procese la partícula `t` del archivo. Sirve para mostrar en la demo cuánto se pierde si el warp no tiene partículas vecinas.

### Precisión (D9)

- **En double:** claves, cubo raíz, centros de masa (sumas prefijas), posiciones, velocidades e integración.
- **En float:** el recorrido y sus acumuladores. Los acumuladores usan suma compensada (Kahan), que son 3 sumas float más por componente.
  - Sin ella, el error máximo frente a Python era 1.25e-5 (N = 2000, θ = 0.5), por encima del criterio de la SPEC. Venía de la partícula con la fuerza neta más pequeña (2 % de la mediana): sus términos casi se cancelan.
  - Con ella, el error máximo es 3.1e-6 y la mediana 8e-8. No costó tiempo: con N = 100000 el recorrido `thread` siguió igual (0.097 → 0.098 s en 20 pasos) y `warp` bajó de 0.095 a 0.067 s. Lo más probable es que el compilador asigne registros de otra forma; no se investigó.
- Las coordenadas del recorrido son relativas al centro del cubo raíz. Así, en la distribución concentrada (un cúmulo de 1e-3 alrededor de 0.5) las diferencias conservan casi toda la precisión del float.
- El potencial de la energía se calcula por suma directa O(N²) en la GPU: cada par en float, bloques de 256 pares sumados en float y el total de cada partícula en double (D10).

## Tiempos (`cudaEvent`)

Cada fase se mide entre dos `cudaEventRecord` del stream por defecto. Como en las otras versiones, no se miden la evaluación inicial (D3), la energía ni la E/S. Las fases del CSV común se agrupan así en las fases que pide el enunciado:

| Enunciado | CSV |
|---|---|
| ordenamiento | `bbox` + `sort` |
| construcción del árbol | `build` + `com` |
| recorrido | `force` |
| integración | `integrate` |

El programa imprime además las interacciones por segundo (`SPEC.md` §8).

## Resultados (Colab, Tesla T4, CUDA 13.0)

Medidos el 2026-12-10, en la sesión guardada en `barnes_hut_cuda.ipynb` (commit `d6473a1`). Distribución uniforme, θ = 0.5, ε = 0.01, `warp`, bloque 128, 100 pasos, mediana de 3 repeticiones. Los tiempos están en segundos:

| N | ordenamiento | construcción | recorrido | integración | total | ms/paso | interacciones/s |
|---|---|---|---|---|---|---|---|
| 20 000 | 0.0192 | 0.0132 | 0.0965 | 0.0017 | 0.131 | 1.31 | 9.2e9 |
| 50 000 | 0.0407 | 0.0192 | 0.188 | 0.0035 | 0.251 | 2.51 | 1.4e10 |
| 100 000 | 0.0507 | 0.0298 | 0.362 | 0.0084 | 0.451 | 4.51 | 1.7e10 |
| 200 000 | 0.0788 | 0.0517 | 0.727 | 0.0169 | 0.873 | 8.73 | 1.9e10 |

- El recorrido es el 74–83 % del total. El ordenamiento y la construcción juntos son el 15–25 %.
- Entre las cinco sesiones del 2026-12-10, el total con N = 200 000 fue 0.877, 0.838, 0.917, 0.873 y 0.838 s (la última, commit `d87ec62`). La GPU de Colab varía en torno a ±5 % de una sesión a otra, así que diferencias menores que eso no significan nada.

**Estrategias** (N = 100 000, recorrido en 100 pasos, mediana de 5 rondas alternadas, misma sesión):

| Estrategia | Bloque | Asignación | Recorrido (s) | Mín – máx | ms/paso | Frente a `thread` |
|---|---|---|---|---|---|---|
| warp | 128 | morton | 0.366 | 0.365 – 0.373 | 3.66 | 1.50× |
| warp | 256 | morton | 0.375 | 0.371 – 0.378 | 3.75 | 1.46× |
| warp | 32 | morton | 0.501 | 0.498 – 0.508 | 5.01 | 1.10× |
| thread | 128 | morton | 0.549 | 0.541 – 0.558 | 5.49 | 1.00× |
| thread | 128 | input | 1.208 | 1.17 – 1.22 | 12.08 | 0.45× |
| warp | 128 | input | 2.686 | 2.66 – 2.72 | 26.86 | 0.20× |

- **`warp` es 1.5 veces más rápido que `thread`** cuando el warp tiene partículas vecinas (orden de Morton). Las 32 partículas necesitan casi los mismos nodos, así que el warp los lee una vez y avanza sin divergir.
- **Sin orden de Morton** (`input`), la relación se invierte. `warp` es 7.3 veces más lento que con `morton`, porque recorre la unión de los árboles de 32 partículas dispersas. `thread` es 2.2 veces más lento: pierde la coherencia de memoria, pero no recorre nodos de más. Es el ejemplo para la demo de por qué se ordena.
- **Bloque de 32:** un bloque de 32 hilos es un solo warp, y el número de bloques residentes por SM tiene límite, así que hay pocos warps para ocultar la latencia de memoria. Con 128 y 256 da lo mismo.
- **Variación:** el rango entre la ronda más rápida y la más lenta es < 4 % en todas las configuraciones, y la sesión anterior (commit `5cdbdea`) dio las mismas proporciones (1.50×, 7.3 y 2.2 veces). Antes se medía con una sola corrida de 20 pasos, y dos sesiones dieron `warp` 1.5 veces más rápido en una e igual a `thread` en la otra. Por eso se cambió el método.

**θ** (error frente a la suma directa con N = 5000; recorrido con N = 100 000, 100 pasos, mediana de 3):

| θ | Error mediano | p99 | Máximo | Recorrido (s) | Interacciones/s |
|---|---|---|---|---|---|
| 0.3 | 7.3e-4 | 3.8e-3 | 0.015 | 1.036 | 2.0e10 |
| 0.5 | 3.1e-3 | 1.6e-2 | 0.079 | 0.373 | 1.6e10 |
| 0.7 | 8.0e-3 | 4.0e-2 | 0.132 | 0.173 | 1.5e10 |
| 1.0 | 2.3e-2 | 0.125 | 0.88 | 0.094 | 1.1e10 |

Pasar de θ = 0.5 a 0.3 hace el recorrido 2.8 veces más lento y baja el error mediano 4 veces.

Es el error de la aproximación, no el del float: frente al Barnes–Hut de Python con el mismo θ (T5), el error máximo es 3.1e-6.

**Correctitud:**
- T5 (N = 2000), T3 (θ = 0, N = 500) y T8 (concentrada con 50 duplicadas): error máximo entre 3.2e-7 y 3.1e-6, por debajo de 1e-5.
- T6 (energía, 100 pasos): max |E − E₀| / |E₀| = 4.8e-6 con N = 5000 y 6.5e-6 con N = 20 000, por debajo de 1e-3 y prácticamente igual que en las versiones de CPU.
- Las 8 pruebas de `tests/test_cuda.py` pasan.
- Todas las combinaciones de estrategia, bloque y asignación dan el mismo archivo.

**`compute-sanitizer`:** memcheck, racecheck, initcheck y synccheck, con las dos estrategias y las dos distribuciones: 0 errores en las 16 ejecuciones.

## `compute-sanitizer` (T9)

Viene con el CUDA Toolkit de Colab (`/usr/local/cuda/bin/compute-sanitizer`). No hace falta `nsys` ni `ncu`. La imagen de Colab del 2026-12-10 también los traía, pero el notebook solo los detecta y no los usa. Con el binario de `make cuda-debug`:

```
compute-sanitizer --tool memcheck --leak-check full --error-exitcode 99 ./bin/bh_cuda_dbg --input data/uniform_1000.txt --steps 2 --energy-every 1
compute-sanitizer --tool racecheck --error-exitcode 99 ./bin/bh_cuda_dbg --input data/uniform_1000.txt --steps 2 --energy-every 1
compute-sanitizer --tool initcheck --error-exitcode 99 ./bin/bh_cuda_dbg --input data/uniform_1000.txt --steps 2 --energy-every 1
compute-sanitizer --tool synccheck --error-exitcode 99 ./bin/bh_cuda_dbg --input data/uniform_1000.txt --steps 2 --energy-every 1
```

`--energy-every 1` hace que también corra el kernel del potencial, el único con memoria compartida y `__syncthreads`. El notebook ejecuta las cuatro herramientas con las dos estrategias, en la distribución uniforme y en la concentrada con duplicadas.

## Limitaciones y riesgos

- **Precisión float:** el criterio de la SPEC para CUDA es error relativo < 1e-5, y hoy se cumple con margen de 3× gracias a Kahan. Quedan dos riesgos:
  - Una partícula con fuerza neta aún más cancelada puede pasar de 1e-5 con otra semilla u otro N.
  - Si `s/d` queda a menos de ~1e-7 de θ, la decisión de abrir puede salir distinta que en double. El error de esa partícula sube entonces al de la aproximación (~1e-3). Es raro, pero posible con N grande.
  - Si pasa, la propuesta es medir el criterio de D11 con el error normalizado por la mediana de |a|, no cambiar la SPEC sin acuerdo.
- **Ejecución del notebook fuera de Colab:** `nbconvert` ejecuta desde la carpeta del notebook. Para correrlo así hay que copiarlo primero a la carpeta que contiene el repositorio.
- **Memoria:** el número de nodos está acotado por 22·N (cadenas de nodos internos con un solo hijo, en distribuciones muy concentradas). Lo normal es ~1.5·N. Se reserva lo necesario en cada paso y solo crece.
- **Energía O(N²):** con N = 200k y `--energy-every 10` añade tiempo, aunque no entra en las fases medidas. Para medir se usa `--energy-every 0`.
- **Desbalance entre warps:** cada warp tarda lo que su partícula más cara. Con `--strategy warp`, además, recorre la unión de los nodos de sus 32 partículas. Las partículas vecinas en Morton necesitan casi los mismos nodos, así que la unión es apenas mayor. Con `--assign input` deja de serlo.
- **Una sola GPU** y la entrada se lee en la CPU (como en las otras versiones).
