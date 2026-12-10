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

Medidos el 2026-12-10 ejecutando el notebook completo (`jupyter nbconvert --execute`, 2 min). Distribución uniforme, θ = 0.5, ε = 0.01, `warp`, bloque 128, 100 pasos, mediana de 3 repeticiones. Los tiempos están en segundos:

| N | ordenamiento | construcción | recorrido | integración | total | ms/paso | interacciones/s |
|---|---|---|---|---|---|---|---|
| 20 000 | 0.0189 | 0.0128 | 0.0960 | 0.0017 | 0.129 | 1.29 | 9.3e9 |
| 50 000 | 0.0408 | 0.0186 | 0.186 | 0.0034 | 0.248 | 2.48 | 1.5e10 |
| 100 000 | 0.0512 | 0.0296 | 0.357 | 0.0085 | 0.448 | 4.48 | 1.7e10 |
| 200 000 | 0.0864 | 0.0528 | 0.723 | 0.0173 | 0.877 | 8.77 | 1.9e10 |

El recorrido es el 75–82 % del total. El ordenamiento y la construcción juntos son el 15–25 %.

**Estrategias** (N = 100 000, recorrido en 20 pasos, **una sola corrida por configuración**, provisional):

| Estrategia | Bloque | Asignación | Corrida 1 (s) | Corrida 2 (s) |
|---|---|---|---|---|
| warp | 128 | morton | 0.070 | 0.099 |
| warp | 256 | morton | 0.071 | 0.067 |
| warp | 32 | morton | 0.097 | 0.100 |
| thread | 128 | morton | 0.105 | 0.095 |
| thread | 128 | input | 0.228 | 0.211 |
| warp | 128 | input | 0.520 | 0.500 |

Las dos corridas son del 2026-12-10 en Colab T4: la primera la ejecuté yo; la segunda es la sesión guardada en el notebook. Con una sola corrida corta, el reloj variable de la GPU pesa tanto como la diferencia entre estrategias. Por eso `warp` con bloque 128 salió 1.5 veces más rápido que `thread` en la primera y algo más lento en la segunda.

El notebook ahora mide 5 rondas alternadas de 100 pasos por configuración y reporta la mediana, el mínimo y el máximo (sección 8). Esta tabla se reemplaza con esa medición. Hasta entonces:
- **Se sostiene en las dos corridas:** sin orden de Morton (`input`), `warp` es el peor, unas 5 veces más lento que con `morton`, porque recorre la unión de los árboles de 32 partículas dispersas. Es el ejemplo para la demo de por qué se ordena.
- **Está por confirmar:** cuánto gana `warp` frente a `thread` con partículas vecinas, y el efecto del tamaño de bloque.

**θ** (error frente a la suma directa con N = 5000; recorrido con N = 100 000 y 20 pasos, una corrida; el notebook ahora usa 100 pasos y la mediana de 3):

| θ | Error mediano | p99 | Máximo | Recorrido (s) |
|---|---|---|---|---|
| 0.3 | 7.3e-4 | 3.8e-3 | 0.015 | 0.208 |
| 0.5 | 3.1e-3 | 1.6e-2 | 0.079 | 0.068 |
| 0.7 | 8.0e-3 | 4.0e-2 | 0.132 | 0.031 |
| 1.0 | 2.3e-2 | 0.125 | 0.88 | 0.022 |

Es el error de la aproximación, no el del float: frente al Barnes–Hut de Python con el mismo θ (T5), el error máximo es 3.1e-6.

**Correctitud:**
- T5 (N = 2000), T3 (θ = 0, N = 500) y T8 (concentrada con 50 duplicadas): error máximo entre 3.2e-7 y 3.1e-6, por debajo de 1e-5.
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
