# Guía de la demostración

Para el día de la demo: sin internet (salvo Colab) y sin asistentes. Todo lo de aquí funciona sin conexión en el portátil de Esteban. Las líneas citadas son las del commit en que se escribió esta guía; si el código cambia, buscar por el nombre de la función.

Para la sustentación (encontrar un deadlock o una condición de carrera en papel), ver [SUSTENTACION.md](SUSTENTACION.md).

## 1. Antes del día

- [ ] `htop` en WSL: `wsl -d Ubuntu -- sudo apt-get install -y htop` (necesita internet y la contraseña).
- [ ] Compilado: en WSL, `make c mpi`. Pruebas en Windows: `py -m unittest` (los 8 de CUDA se omiten).
- [ ] Datos de ensayo generados (sección 2).
- [ ] Portátil enchufado, plan de energía **Máximo rendimiento**, sin otras cargas.
- [ ] Colab: el notebook abre desde GitHub y la sección 9 corre. Si Colab no conecta, el desglose por fase está en la sesión guardada del notebook y en `cuda/README.md`.
- [ ] Dos terminales abiertas: PowerShell en la raíz del repo y WSL (`wsl -d Ubuntu`, `cd` a la raíz).

## 2. Al recibir la distribución

Copiarla a `data/demo.txt` y describirla **antes** de ejecutar nada:

```powershell
py -m tools.inspect_particles data/demo.txt
```

| Línea | Qué indica |
|---|---|
| `celda mas llena (rejilla 16^3)` | Uniforme: 0.0002 (~1/4096). > 0.05: hay cúmulos. El árbol será profundo ahí, y repartir por regiones del espacio dejaría a un worker con casi todo el trabajo |
| `celdas vacias` | > 0.5: la caja está casi vacía (cúmulos lejanos o cola larga) |
| `lado del cubo raiz` | Mucho mayor que el cúmulo: pocas partículas lejanas agrandan el cubo y el árbol gana niveles |
| `posiciones repetidas` | > 0: comparten hoja a profundidad máxima (D8). En MPI no se pueden separar entre procesos |
| `rapidez rms` | Velocidades altas (cúmulos en colisión): el error de θ se acumula como trabajo espurio (sección 4) |
| `dt sugerido` | t_ff / 50 de la celda más densa. Si es menor que 1e-3, usar `--dt` con ese valor (orientativo) |

Ensayar con las distribuciones adversas de `SPEC.md` §7:

```powershell
py -m tools.gen_concentrated --n 100000 --out data/concentrated_100000.txt
py -m tools.gen_plummer --n 100000 --out data/plummer_100000.txt
py -m tools.gen_plummer --n 100000 --collision --out data/collision_100000.txt
py -m tools.gen_concentrated --n 100000 --center 0.8 0.8 0.8 --out data/corner_100000.txt
```

El cúmulo centrado en (0.5, 0.5, 0.5) cae por igual en los 8 octantes del cubo raíz; el de la esquina (`--center 0.8 0.8 0.8`) cae casi entero en uno. Es el que castiga un reparto por regiones (R3).

## 3. Ejecutar cada versión con monitoreo

Monitoreo: `htop` en otra terminal de WSL (C, MPI) o el Administrador de tareas, pestaña Rendimiento, vista de procesadores lógicos (Python). En Colab, `!nvidia-smi`.

| Versión | Comando | Tiempo con N = 100 000 |
|---|---|---|
| OpenMP (WSL) | `./bin/bh_omp --input data/demo.txt --workers 8 --energy-every 10 --out out/demo_omp` | ~0.15–0.3 s/paso |
| MPI (WSL) | `mpirun --oversubscribe -np 8 ./bin/bh_mpi --input data/demo.txt --energy-every 10 --out out/demo_mpi` | ~0.12–0.25 s/paso |
| Python (Windows) | `py -m python_mp.sim_mp --input data/demo.txt --workers 12 --steps 3 --energy-every 0 --out out/demo_py` | ~10–20 s/paso: **usar pocos pasos** (D13) |
| CUDA (Colab) | Notebook, sección 9: `DEMO_FILE = "data/demo.txt"` | 4.4 ms/paso uniforme; 7.7 ms/paso con la colisión |

- La energía es O(N²): con N ≥ 100 000 usar `--energy-every 20` o más, o `0` si solo se mide tiempo.
- Python con N = 200 000 y 12 workers tarda 22 s por paso (100 pasos = 36 min). Para la energía en Python, usar N ≤ 20 000.
- Cada programa imprime al final: tiempo por fase, interacciones por partícula, desbalance (OpenMP: hilo más lento / medio; MPI: también interacciones y KB enviados) y `max |E - E0| / |E0|`.

Qué se ve en `htop`:
- OpenMP: un proceso al 800 %. Si una barra queda baja durante el recorrido, hay desbalance (`--schedule static` con datos concentrados).
- MPI: 8 procesos al 100 %, incluso esperando en una colectiva (Open MPI espera activamente).
- Python: 12 procesos `python`; entre pasos solo el padre trabaja (construcción del árbol en serie).

## 4. Diagnóstico

| Síntoma | Causa probable | Cómo comprobarlo |
|---|---|---|
| `max \|E - E0\| / \|E0\|` > 1e-3 | dt grande para la densidad, o error de θ acumulado | Repetir con `--theta 0` (N ≤ 20 000) y `--dt` a la mitad. Si el error baja ~4 veces, el integrador está bien (segundo orden) y el resto viene de θ |
| La deriva no baja con dt | Error de la fuerza aproximada (θ), no del integrador | Bajar θ: con la colisión, θ = 0.5 → 4e-2, θ = 0.3 → 1.5e-2 |
| Desbalance OpenMP > 1.1 | Reparto estático o costzones con núcleos de distinta velocidad | `--schedule dynamic` (por defecto) lo deja en 1.00 |
| Desbalance MPI de fuerza > 1.1 con interacciones ≈ 1.00 | Núcleos P/E o memoria, no el reparto | El reparto por costo ya igualó las interacciones |
| Desbalance MPI de interacciones > 1.1 | Partículas repetidas (no se pueden separar) o costo del paso anterior desactualizado | `posiciones repetidas` en el paso 2; `--balance count` frente a `cost` |
| MPI envía mucho más que con la uniforme | Núcleo denso: las celdas cercanas al borde de cada tramo no se pueden podar | Plummer con N = 100 000 y 8 procesos: 18 MB por paso frente a 5 MB con la uniforme |
| Speedup bajo con 8 o más workers | Hardware: turbo, núcleos E, hyperthreading, memoria (informe, sección 5) | `bench/throughput.sh`: k copias independientes ya se frenan 2.1 veces con k = 8 |
| CUDA `warp` más lento que `thread` | Warps sin partículas vecinas | `--assign input` lo reproduce: 7 veces más lento |
| Programa colgado en MPI | Algún rank no llega a una colectiva | No debería pasar: solo hay colectivas y todas las llaman todos los ranks (`c/mpi/README.md`, Bloqueos) |

Resultados de referencia con las distribuciones adversas (N = 100 000, 8 workers, 5 pasos):

| Distribución | Interacciones/partícula (N = 20 000) | OpenMP force: static / costzones / dynamic (s) | Desbalance static → dynamic | MPI enviado por paso |
|---|---|---|---|---|
| Uniforme | 446 | 0.64 / 0.60 / 0.53 | 1.11 → 1.00 | 5.2 MB |
| Concentrada | 983 | 1.16 / 1.19 / 1.07 | 1.10 → 1.00 | 5.9 MB |
| Plummer | 1144 | 1.47 / 1.49 / 1.38 | 1.09 → 1.00 | 17.9 MB |
| Colisión | 1059 | 1.44 / 1.42 / 1.27 | 1.14 → 1.00 | 11.7 MB |

Por qué estas distribuciones no castigan mucho nuestro reparto: todas las versiones reparten **partículas** contiguas en orden de Morton (por cantidad o por costo), no **regiones** del espacio. Un reparto por regiones iguales (sección 5, R3) sí colapsa con datos concentrados.

Energía con las distribuciones adversas (N = 20 000, t = 0.1, OpenMP):

| Distribución | dt = 1e-3 | 5e-4 | 2.5e-4 |
|---|---|---|---|
| Plummer, θ = 0.5 | 3.6e-5 | 4.0e-5 | 4.0e-5 |
| Colisión, θ = 0.5 | 3.5e-2 | 3.9e-2 | 4.0e-2 |
| Colisión, θ = 0 | 1.5e-2 | 3.7e-3 | 9.4e-4 |
| Concentrada (colapso frío), θ = 0.5 | 8.1e-2 | 2.2e-3 | 1.8e-2 |

CUDA con la colisión (`data/collision_100000.txt`, N = 100 000, θ = 0.5, 100 pasos, Tesla T4; sección 9 de la sesión guardada en el commit `d87ec62`), frente a la uniforme de la misma sesión:

| | Uniforme | Colisión |
|---|---|---|
| Interacciones por partícula | 612 | 1398 |
| ms por paso | 4.4 | 7.7 |
| Recorrido / paso | 77 % | 86 % |
| Interacciones por segundo | 1.79e10 | 2.11e10 |
| `warp` frente a `thread` | 1.47× | 1.99× |
| Orden del archivo: `thread` / `warp` frente a `thread` con Morton | 0.46 / 0.20 | 0.71 / 0.43 |
| `max \|E - E0\| / \|E0\|` | 6.5e-6 (N = 20 000) | 3.5e-2 |

- El paso tarda 1.7 veces más con 2.3 veces más interacciones: cada warp tiene más trabajo útil por nodo leído, así que la GPU rinde más (2.11e10 interacciones/s).
- `warp` gana más que con la uniforme porque, en un cúmulo denso, las 32 partículas vecinas de un warp abren casi los mismos nodos.
- Sin orden de Morton se pierde menos que con la uniforme: el archivo trae primero un cúmulo y luego el otro, y cada cúmulo es pequeño, así que 32 partículas seguidas del archivo ya están relativamente cerca.
- La deriva de energía es la misma que en OpenMP con N = 20 000 (3.5e-2): viene de θ, no de la GPU (sección 4).
- La comparación de estrategias de la sección 9 es una sola corrida de 20 pasos; las cifras de la uniforme son la mediana de 5 rondas de 100 pasos.

## 5. Modificaciones en vivo

Antes de tocar nada: `git stash list` vacío y `git status` limpio, para poder volver con `git checkout -- .`. Después de cada cambio: compilar (`make c mpi`) y correr las pruebas de la versión.

### R1. Cambiar θ (todas, sin recompilar)

`--theta X` en todas las versiones. En CUDA también `THETA_DEFAULT` (`cuda/bh_cuda.cu:80`) y `THETA` en la primera celda del notebook. θ menor: más interacciones y menos error (tabla T4 en el informe).

### R2. Cambiar el criterio de apertura

El criterio `s < θ·d` (lado de la celda frente a la distancia al centro de masa) está en **cinco** lugares, que deben cambiar juntos:

| Versión | Lugar |
|---|---|
| Python (referencia de T5) | `python_mp/bh_serial.py:106` (`accelerations_for`) |
| OpenMP | `c/core/force.c:51` (`accelerate_one`) |
| MPI, recorrido | `c/mpi/let.c:679` |
| MPI, **poda al exportar** | `c/mpi/let.c:233` (`accepted_by_box`) |
| CUDA | `cuda/bh_cuda.cu:404` (`accept`) |

**Trampa de MPI:** `accepted_by_box` decide qué celdas se envían solo como monopolo (sin hijos). Si el recorrido se vuelve más exigente y la poda no, el destino recibe una celda podada que ahora querría abrir, y las fuerzas salen mal **sin ningún error**. La poda debe usar el mismo criterio con la distancia mínima a la caja del destino.

Ejemplo ensayado: usar la diagonal de la celda (√3·s) en lugar del lado. En los cinco lugares, `size` pasa a `1.7320508075688772 * size` (en CUDA, `1.7320508f * t.size[k]`). Las pruebas de C y MPI comparan con Python, así que también hay que cambiar Python. Comprobar con:

```powershell
wsl -d Ubuntu -- make c mpi
py -m unittest tests.test_bh_serial tests.test_c_openmp tests.test_c_mpi
```

Falla una sola prueba, y es esperado: `test_celda_propia_no_se_aproxima` usa θ = 1.5 suponiendo el criterio con el lado (con la diagonal, la raíz ya no se acepta y el caso que quiere provocar no ocurre). Las demás pasan. Equivale a usar θ/√3 con el criterio original.

Las celdas no guardan su centro geométrico. Un criterio con el centro de la celda necesita un campo nuevo en el octree (`c/core/octree.c`, `python_mp/octree.py` ya lo tiene como `center`).

### R3. Cambiar el particionado de MPI

- Sin tocar código: `--balance count` (mismo número de partículas por proceso) o `--balance cost` (mismas interacciones del paso anterior, por defecto).
- El reparto se decide en `find_splitters` (`c/mpi/decomp.c:125`). Cada corte `split[j]` es una clave de Morton: el rank r recibe las claves de `[split[r], split[r+1])`.
- **Reparto ingenuo por regiones** (tramos de la curva de Morton de igual tamaño, es decir, volúmenes iguales): al final de `find_splitters`, cambiar `split[j + 1] = lo[j];` por `split[j + 1] = (KEY_END / P) * (j + 1);`. Con 8 procesos, cada tramo es un octante del cubo raíz. Con el cúmulo de la esquina, un proceso recibe casi todo (sección 6). Con el cúmulo centrado **no** se nota, porque cae por igual en los 8 octantes.
- Otra curva o bisección recursiva (ORB): cambiar `find_splitters` y `migrate` (mismo archivo); el árbol esencial (`let.c`) no depende de cómo se repartió, solo de que cada rank tenga un tramo contiguo de claves. Una ORB rompería esa suposición (las ramas se buscan por tramos de claves): es un cambio grande.

### R4. Cambiar el reparto de OpenMP

- Sin tocar código: `--schedule static|costzones|dynamic`.
- En el código: `accelerations` en `c/core/force.c:128–145`. Por ejemplo, cambiar el bloque de `schedule(dynamic, 64)`: bloques más grandes aprovechan mejor la caché y balancean peor.

### R5. Cambiar el reparto de Python

`python_mp/bh_mp.py:259`: `split_by_cost(self.costs, self.workers)` corta por costo. Reparto ingenuo por cantidad: `np.array_split(np.arange(len(self.costs)), self.workers)`. El desbalance se imprime al final (`desbalance medio (max/medio de w_force)`).

### R6. Cambiar la asignación de partículas a warps (CUDA)

- Sin recompilar: `--strategy warp|thread`, `--block 32|128|256`, `--assign morton|input`.
- En el código: `force()` en `cuda/bh_cuda.cu:715`. `tgt` dice qué partícula procesa cada hilo (`NULL` = la t-ésima en orden de Morton). `input_order_kernel` construye el orden del archivo; otro orden se arma igual, con otro kernel que llene `target`.
- `warp` necesita que las 32 partículas del warp sean vecinas: con cualquier asignación que no lo garantice, es peor que `thread`.

## 6. Ensayos

Ensayados el 2026-12-10 sobre el commit de esta guía (después se revirtieron).

| Cambio | Archivos | Compilar + probar | Resultado |
|---|---|---|---|
| R3: MPI por regiones iguales | 1 línea de `decomp.c` | 2 s | Cúmulo en la esquina, N = 100 000, 8 procesos: un proceso con 95 606 partículas y otro con 605. Desbalance 7.9 y fuerzas 6.9 veces más lentas (2.69 s frente a 0.39 s en 3 pasos). Con `--balance cost`: desbalance 1.07; `count`: 1.08 |
| R2: criterio con la diagonal | 5 líneas en 4 archivos | ~2 min (32 pruebas) | Pasan todas menos la prueba de la celda propia (esperado, ver R2) |
| R2 con la trampa: sin cambiar `accepted_by_box` | 4 líneas | ~1 min | MPI con 1 proceso bien; con 2, 4 y 8, T5 y T7 fallan: fuerzas incorrectas sin ningún aviso del programa |

Con el cúmulo de la esquina, OpenMP `static` da desbalance 1.16 y `dynamic` 1.00: `static` reparte partículas contiguas en orden de Morton, no regiones, así que el cúmulo ya queda repartido.

## 7. Predicciones típicas

- **De 4 a 8 procesos:** ×1.3–1.4, no ×2. Los núcleos 5–8 son E (más lentos) y con más núcleos activos baja el turbo; k copias independientes ya se frenan 1.4 veces con k = 4 y 2.1 con k = 8.
- **De 8 a 16:** casi nada. WSL2 ve 12 hilos lógicos; más allá, los procesos se turnan.
- **MPI frente a OpenMP:** parecidos; MPI escala un poco mejor con N grande porque cada proceso recorre un árbol propio más pequeño (mejor caché), aunque comunica 1–6 % del tiempo.
- **θ de 0.5 a 0.3:** el recorrido 2.8 veces más lento y el error 4 veces menor.
- **Con datos concentrados:** más interacciones por partícula (983 frente a 446), árbol más profundo; el reparto por costo o `dynamic` mantiene el balance; MPI envía más.
- **CUDA sin orden de Morton:** `warp` 7 veces más lento; `thread` 2.2 veces (con la colisión, 4.6 y 1.4 veces, porque el archivo ya agrupa cada cúmulo).
- **CUDA con la colisión:** 1.7 veces más lento por paso que la uniforme con 2.3 veces más interacciones; `warp` sobre `thread` sube de 1.5× a 2×.
