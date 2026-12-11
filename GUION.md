# Guion de estudio para la sustentación

Para estudiar los dos. La sustentación dura unos 25 minutos, sin internet ni IA, y las preguntas van a una persona específica: **cada uno tiene que poder explicar las cuatro versiones**, no solo las suyas.

Cómo está organizado:

1. Presentación con las diapositivas (`report/diapositivas.pdf`), con lo que se dice en cada una.
2. El algoritmo en un minuto.
3. Cada versión: qué dificultad pedía el enunciado, qué hicimos, qué descartamos y el número que lo respalda.
4. Correctitud.
5. Escalado y por qué se aplana.
6. GPU.
7. Predicciones (primera parte de la sustentación), con la respuesta y el porqué.
8. Preguntas de diseño probables (tercera parte), con respuestas cortas.
9. Lista para comprobar que uno se lo sabe.

La segunda parte (encontrar un deadlock o una condición de carrera en papel) está en [SUSTENTACION.md](SUSTENTACION.md). La demo, en [DEMO.md](DEMO.md). Los comandos, en [COMANDOS.md](COMANDOS.md).

Regla para responder: **primero la respuesta en una frase, después el número que la respalda, después el porqué**. Ejemplo: "No llega a ×2: pasar de 4 a 8 da ×1.3–1.4. Es el hardware: ocho copias independientes de un hilo ya se frenan 2.1 veces".

---

## 1. Presentación (5 minutos, 9 diapositivas)

| # | Diapositiva | Qué decir (idea central) |
|---|---|---|
| 1 | Título | Barnes–Hut en cuatro versiones con el mismo contrato; todas verificadas contra la suma directa. |
| 2 | Problema y contrato | N cuerpos con gravedad: la suma directa es O(N²). Barnes–Hut agrupa las partículas lejanas en un octree y baja a O(N log N). θ = 0.5, ε = 0.01, dt = 1e-3, 100 pasos de leapfrog. Las cuatro versiones hacen exactamente el mismo trabajo: 445.7 interacciones por partícula con N = 20 000. |
| 3 | Diseño | Una fila por versión: Python comparte el árbol en memoria compartida; OpenMP construye el árbol sin candados desde el orden de Morton y reparte dinámico; MPI parte la curva de Morton por costo y cada proceso recibe solo el árbol que necesita; CUDA aplana el árbol en preorden y recorre sin pila, un warp a la vez. |
| 4 | Correctitud | θ = 0 coincide con la directa; las versiones coinciden entre sí (< 1e-10 en double; OpenMP y MPI, byte a byte); la energía se conserva (5e-6 a 7e-6 en 100 pasos); 0 errores en compute-sanitizer. 98 pruebas. |
| 5 | Escalado | Con 8 workers: OpenMP 3.3–3.8, MPI 3.7, Python 2.9–3.1. De 12 a 16 no se gana nada. |
| 6 | Por qué se aplana | No es el código: el desbalance es 1.00 y lo que no es recorrido es el 5 %. Es la máquina: frecuencia, núcleos E e hyperthreading, y memoria. k copias independientes ya se frenan; MPI queda a 2–3 % de ese máximo. |
| 7 | GPU | 1.3 ms por paso con 20 000 y 8.7 ms con 200 000, de 50 a 110 veces más rápido que un núcleo. El recorrido es el 74–83 %. `warp` 1.5 veces más rápido que `thread`, pero sin orden de Morton 7 veces más lento. |
| 8 | Distribuciones adversas | Repartimos partículas en orden de Morton, no regiones: el desbalance queda en 1.00–1.14. Un reparto por regiones iguales con un cúmulo en una esquina da 7.9. |
| 9 | Conclusiones | La predicción: de 4 a 8, ×1.4 como mucho; de 8 a 16, nada. En una máquina con 8 núcleos iguales, el mismo código escalaría mejor. |

Reparto sugerido: Esteban presenta 1–3 y 8–9; Juan David, 4–7. En la sustentación pueden pedirle cualquier diapositiva a cualquiera.

---

## 2. El algoritmo en un minuto

- **Fuerza:** a_i = Σ_j m_j r_ij / (r_ij² + ε²)^{3/2}, con G = 1. **ε = 0.01** evita fuerzas infinitas cuando dos partículas se acercan (con N = 200 000 la separación media es 0.017).
- **Octree:** un cubo que contiene todo se divide en 8 hasta que cada hoja tiene una partícula (máximo 21 niveles; las partículas repetidas comparten la hoja más profunda). Cada celda guarda masa y centro de masa.
- **Criterio de apertura:** una celda de lado s a distancia d (al centro de masa) se trata como una sola partícula si **s < θ·d**. θ = 0 es la suma directa. La celda que contiene a la propia partícula **se abre siempre** (con θ > 0.577 podría aceptarse y la partícula se atraería a sí misma).
- **Integrador leapfrog KDK:** medio *kick* (velocidad), *drift* (posición), nuevo árbol y fuerzas, medio *kick*. Es simpléctico, de segundo orden y hace una evaluación de fuerzas por paso.
- **Curva de Morton:** se intercalan los bits de x, y, z (21 bits cada uno, 63 en total). Ordenar por esa clave deja juntas a las partículas cercanas, y **cada celda del octree es un tramo contiguo** del arreglo ordenado. Las cuatro versiones se apoyan en eso.

---

## 3. Cada versión

### Python con multiprocessing (`python_mp/`)

- **Lo que pedía el enunciado:** compartir o reconstruir el árbol entre procesos y justificarlo con mediciones.
- **Lo que hicimos:** un `Pool` persistente. El padre construye el árbol y copia sus arreglos planos a `shared_memory` (`shared`); los workers calculan las fuerzas de trozos contiguos con el mismo costo (*costzones*: interacciones de la evaluación anterior).
- **Lo que medimos y descartamos** (speedup de una evaluación, N = 20 000, otra sesión):

  | Workers | `shared` | `rebuild` | `pickle` |
  |---|---|---|---|
  | 4 | 3.19 | 3.30 | 2.79 |
  | 8 | 4.37 | 2.77 | 4.16 |
  | 12 | 4.69 | 1.19 | 4.80 |

  - `rebuild` (cada worker reconstruye el árbol): empeora desde 8 workers, porque las construcciones simultáneas compiten por núcleos y memoria.
  - `pickle` (se envía el árbol con cada tarea): ~30 MB por worker y paso con N = 200 000.
  - `shared`: copia el árbol una vez por paso (~1 ms) y la memoria no crece con los workers.
- **El costo de `shared`:** la construcción queda en serie en el padre: 0.8 s por paso con N = 50 000, el 5 % del paso con un worker y el 17 % con ocho. Es la única versión con una fracción secuencial que se nota.
- **Números:** 4.7 s por paso con N = 20 000 y un worker (unas 70 veces más que C); speedup 2.9–3.1 con 8 workers.

### C con OpenMP (`c/core/`, `c/openmp/`)

- **Lo que pedía:** construcción paralela del árbol (con candados o desde Morton) y balanceo entre hilos.
- **Construcción sin candados:**
  1. Cubo raíz con una reducción min/max; clave de Morton por partícula.
  2. *Merge sort* paralelo con tareas, desempatando por índice (así el orden no depende de los hilos).
  3. Una pasada con tareas cuenta los nodos para reservar la memoria exacta.
  4. La misma recursión construye el árbol; los hijos se encuentran con búsquedas binarias en el tramo de la celda.
  - Cada campo de cada nodo tiene **un solo escritor**: el padre reserva el bloque de sus hijos con `atomic capture`; la masa y el centro de masa se suman después de `taskwait`.
- **Descartado:** inserción con candados. Contención en los niveles altos (todos los hilos pasan por la raíz), peor justo con datos concentrados, y el árbol dependería del orden de inserción.
- **Balanceo:** `schedule(dynamic,64)` sobre el orden de Morton. Bloques de 64 partículas vecinas: aprovechan la caché y se reparten solos aunque los núcleos tengan distinta velocidad (P y E).
  - Cúmulo gaussiano, 8 hilos: desbalance **1.56 static, 1.11 costzones, 1.00 dynamic**.
- **Resultado idéntico byte a byte** con cualquier número de hilos.
- **Números:** 67 ms por paso con N = 20 000 y 961 ms con 200 000 (un hilo); speedup 3.3–3.8 con 8 hilos.

### MPI (`c/mpi/`)

- **Lo que pedía:** particionar el espacio (Morton o bisección recursiva) y que cada proceso reciba solo las partes remotas del árbol que necesita, sin replicarlo.
- **Partición:** en cada paso, la curva de Morton se corta en P tramos del mismo **costo** (interacciones del paso anterior). Cada corte se busca por **bisección sobre el valor de la clave**: 64 vueltas, cada una con un `MPI_Allreduce` de P−1 sumas enteras. Nadie tiene que ordenar todas las claves. Las partículas migran con `MPI_Alltoallv`.
  - Cúmulo gaussiano, 8 procesos: desbalance **1.56 con `count`, 1.09 con `cost`**.
- **Árbol esencial local (LET):**
  1. Cada proceso construye el árbol de sus partículas dentro del cubo global.
  2. Identifica sus **ramas**: las celdas más grandes cuyas partículas son todas suyas. Con las ramas de todos se arma el árbol superior.
  3. Para cada destino, envía solo lo necesario: si una celda se acepta para **cualquier punto de las cajas envolventes** del destino, solo su masa y centro de masa; si no, la abre; de las hojas envía las partículas.
  - La prueba usa la **distancia mínima** a las cajas: es exacta, y las fuerzas salen **idénticas byte a byte a OpenMP**.
  - N = 100 000, 8 procesos: cada proceso recorre el **20 %** del árbol y recibe **0.7 MB** por paso, frente a 9 MB por proceso para replicarlo.
- **Sin deadlocks:** solo colectivas, todas llamadas por todos los procesos en el mismo orden (también los que no tienen partículas); los tamaños de cada `Alltoallv` se intercambian antes; los errores de lectura se difunden con `MPI_Bcast`.
- **Números:** 64 ms por paso con N = 20 000 y 904 ms con 200 000 (un proceso); speedup 3.7 con 8; la comunicación es el 1 % con un proceso y el 4 % con ocho.

### CUDA (`cuda/`)

- **Lo que pedía:** aplanar el árbol, ordenar las partículas, recorrer sin recursión y minimizar la divergencia dentro de cada warp. Tiempos por fase con `cudaEvent` y errores con `compute-sanitizer`.
- **Cada paso, todo en la GPU:**
  1. Caja envolvente (reducción de Thrust) y claves de Morton.
  2. `sort_by_key` (radix sort); las partículas quedan guardadas en orden de Morton entre pasos.
  3. Árbol en **preorden**, construido en paralelo y sin candados: el número de niveles comunes entre claves vecinas (`__clzll`) dice qué nodos empiezan en cada posición. Un conteo, un `exclusive_scan` y una escritura: cada hilo escribe sus nodos en una posición única.
  4. Masas y centros de masa con **sumas prefijas** (cada nodo es un tramo [inicio, fin)): ningún nodo espera a otro.
  5. Recorrido **sin recursión ni pila**: en preorden, abrir la celda k es ir a k+1, y aceptarla es saltar a `skip[k]`.
- **Estrategia `warp`:** los 32 hilos avanzan juntos por el preorden. En el nodo k trabaja quien lo necesita; si alguno lo abre (`__any_sync`), el warp baja; si no, salta. No hay divergencia en el control y todos leen el mismo nodo a la vez. Cada partícula hace exactamente sus interacciones: **mismo resultado que `thread`**.
- **Precisión:** recorrido en `float` con **suma de Kahan**; lo demás en double. Sin Kahan, T5 llegaba a 1.25e-5; con Kahan, 3.1e-6.
- **Sin `atomic`:** ningún kernel necesita operaciones atómicas.

---

## 4. Correctitud

| Prueba | Qué comprueba | Resultado |
|---|---|---|
| T3 | θ = 0 frente a la suma directa | Python 4.5e-14; C y MPI < 1e-10; CUDA 1.9e-6 (float) |
| T4 | Error con θ = 0.5, N = 5000 | mediana 3.1e-3, p99 1.6e-2, máximo 7.9e-2. Igual en todas las versiones |
| T5 | Cada versión frente al Barnes–Hut serial de Python | < 1e-10 en double; 3.1e-6 en CUDA |
| T6 | Energía en 100 pasos | 4.8e-6 (N = 5000) y 6.5e-6 (N = 20 000), las cuatro versiones |
| T7 | Mismo resultado con 1, 2, 4 y 8 workers | Bit a bit |
| T8 | Datos concentrados y partículas duplicadas | Pasa |
| T9 | `compute-sanitizer`: memcheck, racecheck, initcheck, synccheck | 0 errores |

- **Umbral de T4 (D11):** p99 < 2e-2 con θ = 0.5. La especificación decía que se fijaba después de medir; se midió 1.6e-2. El error es el mismo en todas las versiones, así que viene del monopolo, no de un error del código. θ = 0.3 daría p99 3.8e-3, pero con 2.8 veces más interacciones.
- **Energía con la colisión (N = 20 000, 100 pasos):** 3.5e-2. No baja al reducir dt (3.9e-2, 4.0e-2), pero con θ = 0 sí baja 4 veces cada vez que dt se reduce a la mitad (1.5e-2, 3.7e-3, 9.4e-4). Conclusión: **el integrador está bien (segundo orden); la deriva viene de θ**. La fuerza de Barnes–Hut no es exactamente conservativa (la celda aceptada cambia de un paso a otro) y con velocidades altas ese error se acumula.

---

## 5. Escalado y por qué se aplana

**Lo medido** (speedup respecto a la misma versión con un worker; mediana de 3 repeticiones):

| Workers | OpenMP 20k | OpenMP 200k | MPI 20k | MPI 200k | Python 20k | Python 50k |
|---|---|---|---|---|---|---|
| 2 | 1.73 | 1.68 | 1.79 | 1.74 | 1.53 | 1.58 |
| 4 | 2.65 | 2.49 | 2.69 | 2.58 | 2.12 | 2.17 |
| 8 | 3.81 | 3.29 | 3.73 | 3.69 | 2.93 | 3.07 |
| 12 | 3.53 | 3.70 | 3.16 | 3.78 | 3.45 | 3.67 |
| 16 | 3.53 | 3.65 | 3.51 | 4.06 | 3.39 | 3.60 |

**La máquina:** i5-13420H = 4 núcleos P con hyperthreading + 4 núcleos E = **8 físicos, 12 lógicos**. Portátil con límite de potencia.

**Argumento en cuatro pasos (el corazón de la sustentación):**

1. **No es la fracción secuencial.** En C, lo que no es recorrido es el 5 % con un hilo. Si ese 5 % fuera secuencial, Amdahl permitiría 5.9 con 8 hilos, y medimos 3.3. Karp–Flatt, e = (1/S − 1/p)/(1 − 1/p), da 0.15–0.20 **ya con 2 workers y casi constante hasta 16**: si fuera un resto en serie, e sería pequeño con pocos workers; aquí el trabajo paralelo mismo se hace más lento.
2. **No es el desbalance.** OpenMP 1.000–1.007; MPI 1.02 con 8 procesos.
3. **Es que cada núcleo va más lento cuando los demás trabajan.** Experimento: k copias **independientes** de OpenMP con un hilo, sin comunicación. Cada copia se frena 1.13 (k = 2), 1.37 (4), 1.92 (8) y 2.51 (12) con N = 20 000. Speedup máximo que permite el hardware = k / ralentización: 1.77, 2.93, 4.17, 4.78. **MPI queda a un 2–3 % de ese máximo**; OpenMP a un 7–13 %.
4. **Tres efectos de hardware:**
   - **Frecuencia:** con un núcleo activo el turbo sube más; con varios, el límite de potencia reparte menos por núcleo. Por eso hay pérdida desde k = 2. El portátil caliente es más lento (la ronda de 4 copias tardó 2.2 veces más después de correr 12): por eso alternamos las repeticiones.
   - **Núcleos físicos frente a virtuales:** después de 4 workers entran los núcleos E (más lentos); después de 8, dos hilos comparten un núcleo físico (hyperthreading: comparten unidades de cálculo y caché) y ganan poco; después de 12 (los lógicos que ve WSL) los workers se turnan: 16 no aporta y la variación entre repeticiones sube hasta 27 %.
   - **Memoria:** con N = 200 000, 8 copias se frenan 2.12 frente a 1.92 con N = 20 000: el árbol y las partículas no caben en la L3 de 12 MB y los núcleos compiten por el ancho de banda. Por eso OpenMP escala peor con N grande (3.81 con 20k, 3.29 con 200k), y MPI menos: cada proceso recorre un árbol esencial más pequeño, propio.

**Python** sí tiene fracción secuencial (la construcción en el padre: del 5 % al 17 % del paso), y se suma al hardware: 3.1 con 8 workers frente a 3.5 de su fase de fuerzas sola.

**Más procesos que núcleos** (12 y 16): con 12 se gana poco sobre 8 (hyperthreading); con 16 nada, porque solo hay 12 hilos lógicos y los procesos se turnan; aumenta la variación.

---

## 6. GPU (Tesla T4 de Colab, 40 SM)

| N | ms por paso | Recorrido | Interacciones/s |
|---|---|---|---|
| 20 000 | 1.31 | 74 % | 9.2e9 |
| 50 000 | 2.51 | | |
| 100 000 | 4.51 | | |
| 200 000 | 8.73 | 83 % | 1.9e10 |

- **El recorrido crece** del 74 al 83 % del paso: ordenar y construir es casi lineal; recorrer es O(N log N).
- **El rendimiento sube con N** porque con 20 000 partículas hay pocos warps para llenar los 40 SM.
- **Estrategias** (N = 100 000, recorrido en 100 pasos, mediana de 5 rondas): `warp` bloque 128 **0.366 s**; bloque 256 0.375; bloque 32 0.501; `thread` 0.549; `thread` sin Morton 1.208; `warp` sin Morton **2.686**.
  - `warp` gana 1.5 veces con partículas vecinas en cada warp: necesitan casi los mismos nodos.
  - Sin orden de Morton se invierte: `warp` recorre la **unión** de los árboles de 32 partículas dispersas (7.3 veces más lento); `thread` pierde la coherencia de memoria (2.2 veces).
  - Bloque de 32: pocos warps por SM para ocultar la latencia de memoria.
- **Colisión, N = 100 000:** 1398 interacciones por partícula (612 con la uniforme), 7.7 ms por paso (4.4), `warp` 2.0 veces más rápido que `thread` (1.5 con la uniforme).
- **Comparar con la CPU solo por tiempo por paso, nunca como speedup** (son máquinas distintas): de 50 a 110 veces menos que un núcleo de la CPU.

---

## 7. Predicciones (se responden antes de ejecutar)

| Pregunta | Respuesta | Por qué |
|---|---|---|
| ¿Qué pasa de 4 a 8 procesos? | ×1.3–1.4, no ×2 (OpenMP 200k: 2.49 → 3.29; MPI: 2.58 → 3.69) | Los núcleos 5–8 son E, el turbo baja con más núcleos activos y la memoria se comparte; 8 copias independientes ya se frenan 2.1 veces |
| ¿Y de 8 a 16? | Casi nada (MPI 200k: 3.69 → 4.06; OpenMP 3.29 → 3.65) | Solo 12 hilos lógicos; más allá los procesos se turnan |
| ¿MPI o OpenMP con 8? | Parecidos; MPI un poco mejor con N grande | MPI: árbol esencial propio, más pequeño (mejor caché); comunica solo 1–4 % |
| θ de 0.5 a 0.3 | Recorrido ~2.8 veces más lento; error ~4 veces menor (p99 1.6e-2 → 3.8e-3) | Se abren más celdas |
| θ de 0.5 a 1.0 | ~4 veces más rápido; error ~8 veces mayor (p99 0.125) | Se aceptan celdas más grandes |
| N de 20 000 a 200 000 | Unas 14 veces más tiempo (OpenMP 67 → 961 ms) | N log N daría ~12; el resto es caché |
| Distribución concentrada | Más interacciones (983 frente a 446 por partícula), árbol más profundo | Más vecinos cercanos que no se pueden agrupar |
| Concentrada con OpenMP `static` | Desbalance ~1.1–1.2; `dynamic` lo deja en 1.00 | Unas partículas cuestan más que otras |
| Cúmulo en una esquina, MPI repartiendo regiones iguales | Un proceso con casi todo: desbalance 7.9 | El cúmulo cae en una región (ensayo R3) |
| El mismo cúmulo con nuestro reparto | 1.07 (`cost`) | Repartimos partículas en orden de Morton por costo, no regiones |
| Distribución densa en MPI | Se envía más (Plummer 17.9 MB por paso frente a 5.2 MB) | Las celdas cercanas al borde de cada tramo no se pueden podar |
| CUDA sin orden de Morton | `warp` 7 veces más lento, `thread` 2.2 | Warps con partículas dispersas |
| dt a la mitad con θ = 0 | Error de energía 4 veces menor | Leapfrog es de segundo orden |
| dt a la mitad con θ = 0.5 y la colisión | Casi igual (3.5e-2 → 3.9e-2) | El error viene de θ, no de dt |
| Python con 16 workers | Igual que con 12 (3.67 → 3.60) | 12 hilos lógicos; la construcción en el padre no baja |

---

## 8. Preguntas de diseño probables

**Generales**
- *¿Por qué el mismo contrato para las cuatro?* Para poder comparar: mismo árbol, mismo criterio, mismo integrador, mismo formato. Así las fuerzas se comparan bit a bit y las interacciones coinciden (445.7).
- *¿Por qué el speedup respecto a la misma versión con un worker y no a la serial?* Porque mide el paralelismo de cada versión sin mezclarlo con diferencias de lenguaje (Python es ~70 veces más lento que C).
- *¿Por qué la mediana de 3 y repeticiones alternadas?* El portátil cambia de velocidad al calentarse; alternar reparte ese efecto entre todos los casos.
- *¿Por qué no se mide la evaluación inicial ni la energía?* La inicial no es un paso; la energía es O(N²) y no es parte de la simulación.
- *¿Por qué 10 pasos en Python (D13)?* 4.7 s por paso con 20 000; 100 pasos con todos los workers serían horas. Se compara tiempo por paso.

**Python**
- *¿Por qué `shared` y no `rebuild`?* `rebuild` paraleliza la construcción pero las construcciones simultáneas compiten por memoria: 1.19 con 12 workers frente a 4.69.
- *¿Por qué `spawn`?* Es el único arranque en Windows; por eso el Pool es persistente (crear procesos cuesta).
- *¿Dónde está la fracción secuencial?* La construcción en el padre: 0.8 s por paso con 50 000.

**OpenMP**
- *¿Por qué Morton y no candados?* Contención en la raíz y niveles altos, y el árbol dependería del orden. Con Morton cada celda es un tramo contiguo y cada nodo tiene un solo escritor.
- *¿Por qué `dynamic,64` y no `static`?* Las partículas cuestan distinto (densidad) y los núcleos van a distinta velocidad (P/E): `dynamic` se adapta. 64 vecinas en Morton aprovechan la caché. 1.56 → 1.00 con un cúmulo.
- *¿Por qué no `costzones` en OpenMP?* Supone que todos los hilos van igual de rápido; con núcleos P y E no (1.11).
- *¿Por qué el resultado no cambia con los hilos?* Cada partícula suma sus interacciones en el mismo orden (el del recorrido), sin reducciones compartidas; el sort desempata por índice.

**MPI**
- *¿Por qué Morton y no bisección recursiva ortogonal (ORB)?* Morton da tramos contiguos que siguen la densidad y se cortan con una bisección sobre claves enteras; reutiliza el árbol de C.
- *¿Por qué por costo y no por cantidad?* Las partículas en zonas densas hacen más interacciones; `cost` iguala el trabajo (1.09 frente a 1.56).
- *¿Qué es una rama?* La celda más grande cuyas partículas son todas de un proceso. Las ramas de todos forman el árbol superior.
- *¿Cómo sabe un proceso qué enviar?* Usa las cajas envolventes del destino: si una celda se acepta desde el punto más cercano de esas cajas, se acepta para todas sus partículas.
- *¿Por qué es exacto?* Porque prueba con la distancia mínima; las fuerzas son iguales byte a byte a OpenMP.
- *¿Por qué no `Send`/`Recv`?* Con colectivas no hay ciclos de espera posibles; todos llaman lo mismo en el mismo orden.
- *¿Cuánto se comunica?* 0.7 MB por proceso y paso con 100 000 y 8 procesos (frente a 9 MB replicando el árbol); 4 % del tiempo con 8 procesos.

**CUDA**
- *¿Por qué preorden con `skip`?* Recorrer sin pila: abrir = k+1, aceptar = `skip[k]`. Sin pila no hay memoria local por hilo ni recursión.
- *¿Por qué ordenar por Morton?* Hilos vecinos con partículas vecinas recorren casi el mismo árbol: menos divergencia y lecturas coalescentes. Sin orden, 7 veces más lento en `warp`.
- *¿Cómo se minimiza la divergencia?* Estrategia `warp`: todo el warp decide junto con `__any_sync`; los hilos que no necesitan un nodo esperan sin divergir el control.
- *¿Por qué `float`?* La T4 tiene mucho más rendimiento en float que en double. Kahan compensa la suma.
- *¿Por qué no hay `atomic`?* Cada hilo escribe posiciones únicas (sumas prefijas); los centros de masa salen de sumas prefijas.
- *¿Cómo se mide?* Con `cudaEvent` alrededor de cada fase, como pide el enunciado, y la mediana de 3 corridas. Los errores, con `compute-sanitizer` y cuatro herramientas.
- *¿Qué pasa si Colab no conecta el día de la demo?* Se explica con el desglose guardado en el notebook y en `cuda/README.md`.

**Correctitud**
- *¿Por qué p99 < 2e-2 y no 1e-2?* Ver sección 4: es el error propio del monopolo con θ = 0.5, igual en todas las versiones.
- *¿Por qué la celda propia se abre siempre?* Con θ > 0.577, una celda que contiene a la partícula podría aceptarse y la partícula se atraería a sí misma.

---

## 9. ¿Me lo sé?

Cada uno, sin mirar:

- [ ] Explico Barnes–Hut, θ, ε y leapfrog KDK en un minuto.
- [ ] Explico por qué ordenar por Morton deja cada celda como un tramo contiguo.
- [ ] Explico `shared` frente a `rebuild` y `pickle`, con un número.
- [ ] Explico cómo OpenMP construye el árbol sin candados.
- [ ] Explico por qué `dynamic` y no `static`, con un número.
- [ ] Explico la partición por costo de MPI y la bisección.
- [ ] Explico el árbol esencial local: ramas, árbol superior, qué se envía y por qué es exacto.
- [ ] Explico por qué nuestro MPI no se puede bloquear.
- [ ] Explico el recorrido sin pila en preorden y la estrategia `warp`.
- [ ] Explico por qué sin orden de Morton `warp` es 7 veces más lento.
- [ ] Doy el argumento completo de por qué se aplanan las curvas (sección 5, cuatro pasos).
- [ ] Respondo de memoria las predicciones de la sección 7.
- [ ] Resuelvo en papel los 15 ejercicios de `SUSTENTACION.md`.
- [ ] Hago una modificación de `DEMO.md` (R1–R6) en menos de 10 minutos.
