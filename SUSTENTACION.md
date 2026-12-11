# Guía de la sustentación: deadlocks y condiciones de carrera

En la segunda parte de la sustentación entregan un fragmento de MPI o de CUDA con un deadlock o una condición de carrera. Hay que encontrarlo leyendo, con papel y lápiz, sin internet ni IA. Esta guía tiene:

1. un método para leer el fragmento;
2. 15 ejercicios (7 de MPI y 8 de CUDA) parecidos a nuestro código, **sin las respuestas**;
3. las soluciones, al final, con el arreglo y dónde lo evita nuestro código;
4. preguntas orales cortas sobre por qué nuestro código no tiene estos errores.

Cómo practicar: lean cada fragmento, escriban la respuesta en papel y después miren la solución. Pregúntense entre ustedes; en la sustentación preguntan a una persona específica.

Los ejercicios de MPI se ejecutaron con Open MPI 5 en WSL y 4 procesos; lo que dice cada solución es lo que pasó. Los de CUDA no se ejecutaron (no hay GPU en el portátil); sus soluciones son el comportamiento documentado de CUDA.

---

## 1. Método

### Cómo responder en voz alta

1. **Qué falla:** deadlock (alguien espera algo que nunca llega) o condición de carrera (el resultado depende del orden en que corren los hilos o procesos).
2. **Escenario concreto:** "el rank 0 está en X esperando a Y, y el rank 3 está en Z". O "el hilo 5 escribe `tile[5]` mientras el hilo 70 todavía lee `tile[5]`".
3. **Por qué a veces funciona:** mensajes pequeños, N pequeño, suerte en el orden, warps que casualmente van juntos.
4. **Arreglo mínimo:** una línea si se puede.
5. **Cómo se detectaría:** el programa se cuelga (tiempo límite en las pruebas), resultados distintos entre corridas, `compute-sanitizer`.

### MPI: cinco preguntas

1. **¿Todos los ranks llaman las mismas colectivas, en el mismo orden?** Busquen colectivas dentro de un `if` que depende del rank o de datos locales, dentro de bucles cuyo número de vueltas depende de datos locales, y después de un `return`, `continue` o `break` local.
2. **¿Las colectivas se emparejan por orden, no por nombre de variable?** Dos `MPI_Bcast` en distinto orden no se cuelgan: intercambian los valores.
3. **¿Cada `Send` bloqueante tiene su `Recv`, sin formar un ciclo?** `MPI_Send` puede esperar a que el otro llame a `Recv`. Con mensajes pequeños no espera (los copia en un búfer interno, protocolo *eager*), así que el error solo aparece con N grande.
4. **¿Se reutiliza un búfer antes del `Wait`?** Con `MPI_Isend`/`MPI_Irecv`, el búfer no se puede tocar hasta `MPI_Wait`. Es una condición de carrera, no un deadlock.
5. **¿Un rank puede salir solo?** Un `return` o `exit` en un solo rank deja a los demás esperando en la siguiente colectiva. Para errores: difundir el error a todos, o `MPI_Abort`.

Bonus: tamaños que no coinciden (`count` del receptor menor que lo enviado) dan `MPI_ERR_TRUNCATE` y abortan; no es deadlock.

### CUDA: seis preguntas

1. **¿Dos hilos escriben la misma dirección, o uno escribe y otro lee, sin sincronizar?** El caso típico es `*total += x` en memoria global. Arreglo: `atomicAdd`, o mejor una reducción por bloque.
2. **Memoria compartida (`__shared__`):** ¿hay `__syncthreads()` entre escribir y leer? ¿Y otro antes de volver a escribir en la siguiente vuelta del bucle?
3. **¿Algún `__syncthreads()` está dentro de un `if`, de un bucle o después de un `return` que no toman todos los hilos del bloque?** Comportamiento indefinido: cuelgue o resultados erróneos.
4. **Operaciones de warp (`__shfl_sync`, `__any_sync`, `__ballot_sync`):** ¿todos los hilos de la máscara llegan a la llamada? Desde Volta (la T4 es Turing, posterior) los hilos de un warp ya no avanzan juntos por garantía: hace falta `__syncwarp()` o una operación `_sync` para comunicarse dentro del warp.
5. **¿Un bloque espera a otro dentro del mismo kernel** (bandera, candado, *spin*)? No hay garantía de que el otro bloque esté corriendo: puede colgarse. Si el bucle lee la bandera sin `volatile`, el compilador puede leerla una sola vez.
6. **Host y GPU:** ¿el host lee un resultado de una copia asíncrona (`cudaMemcpyAsync`) sin `cudaStreamSynchronize`?

Qué detecta `compute-sanitizer`:
- `racecheck`: carreras en **memoria compartida**. No detecta las de memoria global.
- `synccheck`: `__syncthreads()` o `__syncwarp()` mal usados (divergentes, máscara inválida).
- `memcheck`: accesos fuera de rango. `initcheck`: lecturas de memoria sin inicializar.

---

## 2. Ejercicios de MPI

En todos: `me` es el rank, `P` el número de procesos y `comm` es `MPI_COMM_WORLD`.

### M1. Intercambio con los vecinos

```c
/* cada rank manda sus n partículas de frontera al vecino derecho
   y recibe las del izquierdo (anillo) */
int right = (me + 1) % P, left = (me - 1 + P) % P;
MPI_Send(mine,   n, MPI_DOUBLE, right, 0, comm);
MPI_Recv(theirs, n, MPI_DOUBLE, left,  0, comm, MPI_STATUS_IGNORE);
```

Con n = 100 funciona. ¿Y con n = 1 000 000? ¿Por qué?

### M2. Caja envolvente

```c
double local[6], g[6];
if (n_local > 0) {
    caja_local(p, n_local, local);
    MPI_Allreduce(local, g, 6, MPI_DOUBLE, MPI_MIN, comm);
}
cubo_raiz(g, &cubo);
```

### M3. Bisección con atajo

```c
/* busca la clave de corte: la mitad del peso queda debajo */
long long lo = 0, hi = KEY_END;
while (hi - lo > 1) {
    long long mid = lo + (hi - lo) / 2;
    long long below_local = peso_debajo(claves, n_local, mid), below;
    if (below_local == 0) {   /* atajo: no tengo nada debajo */
        lo = mid;
        continue;
    }
    MPI_Allreduce(&below_local, &below, 1, MPI_LONG_LONG, MPI_SUM, comm);
    if (below >= objetivo) hi = mid; else lo = mid;
}
```

### M4. Envío de cajas a cada rank

```c
double *buf = malloc(max_doubles * sizeof(double));
MPI_Request req[P];
int nreq = 0;
for (int r = 0; r < P; r++) {
    if (r == me) continue;
    int cnt = empacar_celdas_para(r, buf);   /* llena buf con lo que necesita r */
    MPI_Isend(buf, cnt, MPI_DOUBLE, r, 0, comm, &req[nreq++]);
}
MPI_Waitall(nreq, req, MPI_STATUSES_IGNORE);
```

¿Es un deadlock? ¿Qué recibe cada rank?

### M5. Error al leer el archivo

```c
long long N;
if (me == 0) {
    if (leer_particulas(ruta, &todas) != 0) {
        fprintf(stderr, "no se puede leer %s\n", ruta);
        MPI_Finalize();
        return 1;
    }
    N = todas.n;
}
MPI_Bcast(&N, 1, MPI_LONG_LONG, 0, comm);
```

### M6. Recolectar las partículas al final

```c
/* el rank 0 junta todo para escribir el archivo de salida;
   al principio se repartieron N/P partículas a cada rank */
int count[P], displ[P];
for (int r = 0; r < P; r++) { count[r] = (N / P) * 7; displ[r] = r * (N / P) * 7; }
MPI_Gatherv(buf, n_local * 7, MPI_DOUBLE, todas, count, displ, MPI_DOUBLE, 0, comm);
```

Pista: entre el principio y el final, la partición por Morton movió partículas entre ranks.

### M7. Parámetros

```c
if (me == 0) {
    leer_opciones(argc, argv, &theta, &dt);
    MPI_Bcast(&theta, 1, MPI_DOUBLE, 0, comm);
    MPI_Bcast(&dt,    1, MPI_DOUBLE, 0, comm);
} else {
    MPI_Bcast(&dt,    1, MPI_DOUBLE, 0, comm);
    MPI_Bcast(&theta, 1, MPI_DOUBLE, 0, comm);
}
```

¿Se cuelga?

---

## 3. Ejercicios de CUDA

En todos: `i = blockIdx.x * blockDim.x + threadIdx.x`, bloques de `THREADS` hilos y `n` que no es múltiplo de `THREADS`.

### C1. Energía cinética

```cuda
__global__ void cinetica(int n, const double *m, const double *vx,
                         const double *vy, const double *vz, double *K)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        *K += 0.5 * m[i] * (vx[i]*vx[i] + vy[i]*vy[i] + vz[i]*vz[i]);
}
```

¿Lo detecta `compute-sanitizer --tool racecheck`?

### C2. Potencial por bloques (tile)

```cuda
__shared__ float4 tile[THREADS];
float phi = 0.f;
for (int base = 0; base < n; base += THREADS) {
    int j = base + threadIdx.x;
    tile[threadIdx.x] = j < n ? pos[j] : make_float4(0, 0, 0, 0);
    __syncthreads();
    for (int q = 0; q < THREADS; q++)
        phi += potencial_par(pi, tile[q], eps2);
}
```

### C3. Salida temprana

```cuda
__global__ void k(int n, const float4 *pos, float *out)
{
    __shared__ float4 tile[THREADS];
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    tile[threadIdx.x] = pos[i];
    __syncthreads();
    out[i] = usar(tile);
}
```

### C4. Reducción en el bloque

```cuda
__shared__ double s[THREADS];
s[threadIdx.x] = valor;
__syncthreads();
for (int stride = THREADS / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride)
        s[threadIdx.x] += s[threadIdx.x + stride];
}
__syncthreads();
if (threadIdx.x == 0) parcial[blockIdx.x] = s[0];
```

### C5. Centros de masa de abajo hacia arriba

```cuda
/* un hilo por nodo interno: espera a que sus hijos estén listos */
__global__ void centros(int n_nodos, const int *hijo, int *listo, Nodo *nodo)
{
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n_nodos || es_hoja(k)) return;
    for (int c = 0; c < 8; c++)
        if (hijo[8*k + c] >= 0)
            while (listo[hijo[8*k + c]] == 0) { }   /* espera */
    nodo[k] = sumar_hijos(k, hijo, nodo);
    listo[k] = 1;
}
```

### C6. Recorrido por warps con salida temprana

```cuda
__global__ void fuerza_warp(int n, ...)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    int k = 0;
    while (k < n_nodos) {
        bool abrir = !acepta(k, i);
        /* ... interacción si se acepta ... */
        k = __any_sync(0xffffffff, abrir) ? k + 1 : skip[k];
    }
}
```

### C7. Copiar la energía al host

```cuda
cinetica_por_bloques<<<grid, THREADS, 0, stream>>>(n, d_m, d_vx, d_vy, d_vz, d_K);
cudaMemcpyAsync(&K, d_K, sizeof(double), cudaMemcpyDeviceToHost, stream);
printf("K = %g\n", K);
```

### C8. Pila compartida por warp

```cuda
/* estrategia warp con pila: el hilo 0 del warp empuja, todos leen */
__shared__ int pila[WARPS_POR_BLOQUE][64];
__shared__ int tope[WARPS_POR_BLOQUE];
int w = threadIdx.x / 32, lane = threadIdx.x % 32;
...
if (lane == 0) {
    pila[w][tope[w]] = hijo;
    tope[w]++;
}
int nodo = pila[w][tope[w] - 1];   /* todos los hilos del warp */
```

---

## 4. Soluciones

### MPI

**M1. Deadlock (ciclo de `Send`).** Todos los ranks llaman primero a `MPI_Send`. Con mensajes pequeños, Open MPI los copia en un búfer interno (*eager*) y `Send` vuelve enseguida: funciona. Con mensajes grandes, `Send` espera a que el otro llame a `Recv` (*rendezvous*); como todos están en `Send`, nadie llega a `Recv`. Comprobado: con n = 100 terminó; con n = 1 000 000 (8 MB) se colgó. Es el peor tipo de error: pasa las pruebas con N pequeño y se cuelga en la demo.
- Arreglo: `MPI_Sendrecv(mine, n, ..., right, 0, theirs, n, ..., left, 0, comm, ...)`, o `MPI_Isend` + `MPI_Irecv` + `MPI_Waitall`, o que los ranks pares envíen primero y los impares reciban primero.
- Nuestro código: no usa `Send`/`Recv`, solo colectivas (`c/mpi/README.md`, sección Bloqueos).

**M2. Deadlock (colectiva dentro de un `if`).** Un rank sin partículas no llama a `MPI_Allreduce` y los demás lo esperan para siempre. Comprobado: se cuelga. Con la demo es realista: con más procesos que partículas en algún tramo, o con datos muy concentrados.
- Arreglo: todos llaman a la colectiva; el rank vacío aporta valores neutros (`+INFINITY` para un mínimo).
- Nuestro código: `global_root_cube` en `c/mpi/decomp.c:79` inicializa con `INFINITY` y la llaman todos. Lo prueba `test_mas_procesos_que_particulas` (`tests/test_c_mpi.py:115`, 5 partículas y 8 procesos).

**M3. Deadlock y resultado incorrecto.** El rank que no tiene claves debajo de `mid` hace `continue` sin llamar a `MPI_Allreduce`: los ranks llaman la colectiva un número distinto de veces. Además, `lo` y `hi` ya no son iguales en todos los ranks. Comprobado: el rank 0 terminó solo, con un corte incorrecto (20 vueltas sin comunicar), y los demás se colgaron. Si hubiera suerte y los conteos coincidieran, sería peor: cada rank tendría un corte distinto.
- Arreglo: todos llaman a la colectiva en cada vuelta, y las decisiones dependen solo del resultado global.
- Nuestro código: `find_splitters` en `c/mpi/decomp.c:160-174`: 64 vueltas fijas, `MPI_Allreduce` en todas, y `lo`/`hi` dependen solo de sumas enteras que todos reciben iguales.
- Pregunta trampa: nuestra bisección también tiene un `continue` (`decomp.c:168`). No es el mismo error porque está **después** de la colectiva y depende de `lo` y `hi`, que son iguales en todos los ranks.

**M4. Condición de carrera (no deadlock).** `MPI_Isend` no copia el búfer: lo lee "más tarde", hasta `MPI_Wait`. La siguiente vuelta del bucle sobrescribe `buf` con las celdas de otro rank. Comprobado: con mensajes pequeños cada rank recibió lo suyo (el *eager* copia enseguida); con 8 MB, el rank 1 recibió los datos del rank 2, sin ningún error. Con el árbol esencial, eso son fuerzas incorrectas en silencio.
- Arreglo: un búfer por destino (o un búfer grande con desplazamientos), o `MPI_Wait` antes de reutilizarlo.
- Nuestro código: `c/mpi/let.c:577-586` empaca todo en un solo búfer con un desplazamiento por destino (`sdispl`) y usa `MPI_Alltoallv`, después de intercambiar los tamaños con `MPI_Alltoall`.

**M5. Deadlock (un rank sale solo).** El rank 0 llama a `MPI_Finalize` y sale; los demás esperan en `MPI_Bcast`. Comprobado: se cuelga todo, incluido el rank 0 dentro de `MPI_Finalize`, que también espera a los demás.
- Arreglo: el rank 0 difunde el error (`N = -1`) y todos salen juntos; o `MPI_Abort(comm, 1)`, que termina a todos.
- Nuestro código: `c/mpi/main.c:353` difunde `N` siempre y todos salen si es negativo. Lo prueba `test_error_de_lectura_termina_sin_bloquearse` (`tests/test_c_mpi.py:152`).

**M6. Error de tamaños (no deadlock).** El rank 0 supone que cada rank tiene N/P partículas, pero la partición por Morton cambió las cantidades. Si un rank envía más de lo que el rank 0 espera, MPI aborta con `MPI_ERR_TRUNCATE` (comprobado). Si envía menos, no hay error: quedan huecos con basura en el archivo de salida.
- Arreglo: recolectar primero los tamaños con `MPI_Gather` y calcular los desplazamientos.
- Nuestro código: `c/mpi/main.c:282-291` (`MPI_Gather` de los tamaños y después `MPI_Gatherv`).

**M7. No se cuelga: intercambia los valores.** Las colectivas se emparejan por orden de llamada en el comunicador, no por variable. El primer `Bcast` del rank 0 (θ) llega al primer `Bcast` de los demás (en `dt`). Comprobado: en el rank 1 quedaron θ = 0.001 y dt = 0.5. La simulación corre, pero con otros parámetros en los ranks 1 a P−1.
- Arreglo: el mismo orden en todos (sacar los `Bcast` del `if`), o empacar los dos valores en un arreglo y un solo `Bcast`.
- Nuestro código: las opciones las leen todos los ranks por igual desde `argv`, sin difundirlas.

### CUDA

**C1. Condición de carrera en memoria global.** `*K += x` es leer, sumar y escribir. Dos hilos leen el mismo valor viejo y uno de los dos aportes se pierde. El resultado es menor que el correcto y cambia de una corrida a otra.
- `racecheck` **no** lo detecta: solo revisa memoria compartida.
- Arreglo: `atomicAdd(K, x)` (para `double` existe desde cc 6.0; la T4 es 7.5). Es lento con millones de hilos sobre la misma dirección: es mejor una reducción por bloque en memoria compartida y un `atomicAdd` (o una escritura en `parcial[blockIdx.x]`) por bloque.
- Nuestro código: `potential_kernel` (`cuda/bh_cuda.cu:560`) reduce en el bloque y escribe `partial[blockIdx.x]` (línea 591); la suma final se hace aparte. No hay ningún `atomic` en `bh_cuda.cu`.

**C2. Condición de carrera en memoria compartida (falta el segundo `__syncthreads`).** Un hilo rápido termina su bucle interno, pasa a la siguiente vuelta y sobrescribe `tile[threadIdx.x]` mientras un hilo lento todavía lee el `tile` de la vuelta anterior (escritura después de lectura). `racecheck` lo detecta.
- Arreglo: `__syncthreads()` al final de cada vuelta del bucle externo.
- Nuestro código: `cuda/bh_cuda.cu:570` (después de escribir) y `:581` (antes de la siguiente vuelta).
- Detalle: el bucle interno va hasta `THREADS` aunque el último tile esté incompleto; aquí no falla porque se rellenó con masa 0, pero hay que verlo.

**C3. `__syncthreads()` después de un `return` divergente.** En el último bloque, los hilos con `i >= n` salen y no llegan a `__syncthreads()`. Todos los hilos del bloque deben llegar; si no, el comportamiento es indefinido (puede colgarse o pasar de largo con datos sin escribir). `synccheck` lo detecta. Además, `usar(tile)` leería posiciones de `tile` que nadie escribió.
- Arreglo: no salir; los hilos sobrantes escriben un valor neutro (`make_float4(0,0,0,0)`, masa 0) y siguen hasta el final; solo la escritura de `out[i]` va con `if (i < n)`.
- Nuestro código: `potential_kernel` (`cuda/bh_cuda.cu:565` y `:569`) no tiene `return`: los hilos sobrantes cargan ceros y participan en todos los `__syncthreads()`.

**C4. Falta `__syncthreads()` dentro del bucle.** En cada nivel, un hilo lee `s[threadIdx.x + stride]`, que otro hilo pudo no haber terminado de escribir en el nivel anterior (lectura antes de escritura). `racecheck` lo detecta. El `__syncthreads()` de después del bucle no sirve.
- Arreglo: `__syncthreads()` al final de cada vuelta, fuera del `if` (lo deben alcanzar todos los hilos).
- Nuestro código: `cuda/bh_cuda.cu:585-589`.
- Variante que preguntan mucho: "los últimos 32 sin sincronizar porque un warp va junto". Desde Volta no es cierto; hace falta `__syncwarp()` o `__shfl_down_sync`.

**C5. Deadlock entre bloques (y una lectura que se puede quedar en caché).** Un hilo espera a hijos que procesa otro bloque. CUDA no garantiza que ese bloque esté corriendo: si todos los bloques residentes esperan a bloques que no han empezado, el kernel no termina. Además, sin `volatile` el compilador puede leer `listo[...]` una sola vez y repetir el bucle para siempre. Y aunque el hijo marque `listo`, sin `__threadfence()` antes, otro bloque puede ver `listo = 1` antes que los datos de `nodo`.
- Arreglo general: no esperar dentro del kernel; procesar por niveles con un kernel por nivel, o con contadores atómicos donde el último hijo que termina procesa al padre (sin esperas).
- Nuestro código lo evita de raíz: `com_kernel` (`cuda/bh_cuda.cu:326`) calcula la masa y el centro de masa de cada nodo con sumas prefijas sobre las partículas ordenadas por Morton: cada nodo es un tramo [inicio, fin) y su masa es `prefijo[fin] − prefijo[inicio]`. Ningún nodo espera a otro.

**C6. Máscara de warp con hilos que ya salieron.** En el último warp, los hilos con `i >= n` salieron, pero `__any_sync(0xffffffff, ...)` dice que participan los 32. Es comportamiento indefinido: puede colgarse o dar basura. `synccheck` puede detectarlo.
- Arreglo: no salir por hilo; marcar los hilos sobrantes como inactivos y que sigan en el bucle sin trabajar. Solo puede salir el warp entero.
- Nuestro código: `force_warp_kernel` (`cuda/bh_cuda.cu:458-463`): `valid = tid < n`, sale solo si ningún hilo del warp es válido (`!__any_sync(FULL, valid)`), y los sobrantes tienen `wait = INT_MAX`, así que nunca trabajan pero siguen en cada `__any_sync`.

**C7. Carrera entre el host y la GPU.** `cudaMemcpyAsync` vuelve antes de copiar; `printf` lee `K` antes de que llegue el valor. A veces imprime el valor viejo.
- Arreglo: `cudaStreamSynchronize(stream)` antes de usar `K`, o `cudaMemcpy` síncrono. Para que la copia asíncrona sea realmente asíncrona, además, la memoria del host debe ser *pinned* (`cudaMallocHost`).
- Nuestro código: usa `thrust::device_vector`, cuyas copias al host son síncronas.

**C8. Dos errores.**
- Falta `__syncwarp()` entre la escritura del hilo 0 y la lectura de los demás: desde Volta, los otros hilos pueden leer `pila` y `tope` antes de que el hilo 0 escriba.
- `tope[w]++` lo hace solo el hilo 0, pero los demás leen `tope[w]` en la misma instrucción siguiente sin garantía de ver el valor nuevo: pueden leer `tope - 1` viejo y tomar otro nodo.
- Arreglo: `__syncwarp()` después del `if (lane == 0) {...}`. O que el tope viva en un registro igual en todo el warp y se difunda con `__shfl_sync(0xffffffff, valor, 0)`.
- Nuestro código no usa pila: recorre el árbol en preorden con `skip` (el siguiente nodo fuera del subárbol), y todo el warp decide con `__any_sync`, así que no hay memoria compartida que sincronizar (`cuda/bh_cuda.cu:452-483`).

---

## 5. Preguntas orales cortas

- **¿Por qué nuestro MPI no se puede bloquear?** Solo colectivas, todas llamadas por todos los ranks en el mismo orden; los `if (n > 0)` protegen solo cálculo local; la bisección tiene 64 vueltas fijas; los tamaños de `Alltoallv`/`Gatherv` se intercambian antes; los errores se difunden o usan `MPI_Abort`.
- **¿Hay `atomic` en nuestro CUDA?** No. La construcción del árbol escribe cada nodo en una posición única (`offset[s]`, de una suma prefija de cuántos nodos empiezan en cada partícula; `nodes_kernel`, `cuda/bh_cuda.cu:278`). Los centros de masa salen de sumas prefijas (`com_kernel`). Cada hilo de fuerza escribe solo su partícula.
- **¿Por qué `warp` da exactamente lo mismo que `thread`?** Cada hilo hace las mismas interacciones en el mismo orden; `warp` solo hace que el warp lea el mismo nodo a la vez. Lo comprueba la celda de estrategias del notebook ("mismo resultado: True").
- **¿Qué detecta `racecheck` y qué no?** Solo carreras en memoria compartida. Nuestro único kernel con memoria compartida es `potential_kernel`; `racecheck` dio 0 errores (T9).
- **¿Por qué M1 pasa las pruebas y falla en la demo?** Por el protocolo *eager*: los mensajes pequeños no esperan al receptor. La distribución de la demo, más grande o más concentrada, produce mensajes más grandes.
- **¿Qué cambia en OpenMP?** Los mismos errores, con otro nombre: `+=` compartido sin `reduction` o `atomic` (carrera), y una barrera implícita dentro de un `if` que no toman todos los hilos. Nuestro OpenMP construye el árbol desde las claves Morton ordenadas, sin candados (OMP-1).

Para repetir un ejercicio de MPI: copiar el fragmento en un `main` con `MPI_Init`/`MPI_Finalize`, compilar con `mpicc` y correr `timeout 10 mpirun --oversubscribe -np 4 ./prueba` en WSL. Un código de salida 124 significa que se colgó.
