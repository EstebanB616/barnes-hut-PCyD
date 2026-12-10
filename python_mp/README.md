# python_mp/: versión Python

Contiene la versión **serial** de Barnes–Hut, que es la referencia para comparar las demás versiones (T5 de [SPEC.md](../SPEC.md)), y la versión con **multiprocessing** (H5).

| Archivo | Qué hace |
|---|---|
| `octree.py` | Construye el octree en arreglos planos: cubo raíz, subdivisión por octantes, masa y centro de masa |
| `bh_serial.py` | Recorre el árbol con una pila explícita y calcula las aceleraciones (`accelerations_for` recorre solo un subconjunto de partículas) |
| `leapfrog.py` | Integrador leapfrog KDK y registro de energía; no depende de cómo se calculan las fuerzas |
| `sim_serial.py` | Simulación completa (Barnes–Hut o directa + leapfrog) con los parámetros y salidas de la SPEC |
| `bh_mp.py` | Fuerzas en paralelo: Pool persistente, memoria compartida y tres estrategias para el árbol |
| `sim_mp.py` | Simulación con multiprocessing; misma interfaz que `sim_serial` más `--workers` y `--strategy` |
| `bench_strategies.py` | Mide las tres estrategias por fase para decidir PY-1 |

## Octree (`octree.py`)

- **Cubo raíz** (D6): centro de la caja envolvente; lado = mayor extensión × (1 + 1e-6).
- **Octante**: `(bx << 2) | (by << 1) | bz`, con b = 1 si la coordenada es ≥ que la del centro de la celda.
- **Hojas**: como máximo 1 partícula; a profundidad 21 (D7) se admiten varias, para que las partículas coincidentes no produzcan una recursión infinita (D8).
- **Arreglos planos** (CORE-1): `center`, `size`, `mass`, `com`, `start`, `end`, `first_child`, `n_children`, `depth`. Los hijos de un nodo son contiguos.
- **Permutación**: `order[p]` es la partícula que ocupa la posición p; las partículas de un nodo son `order[start:end]`. `rank[i]` es la posición de la partícula i, y con ella se sabe en O(1) si un nodo contiene a i: `start <= rank[i] < end`.

## Recorrido (`bh_serial.py`)

Para cada partícula i, desde la raíz:

1. **Hoja**: suma directa con sus partículas, excepto i.
2. **Celda propia** (contiene a i): se abre siempre (D5). Si se aceptara, su centro de masa incluiría a la propia i.
3. **Otra celda**: se acepta como una sola partícula si `s / d < θ` (s = lado, d = distancia de i al centro de masa, D4). Se evalúa como `s < θ·d`, para no dividir cuando d = 0.

Devuelve las aceleraciones **en el orden original** y el número de interacciones por partícula, que es el costo que usará el balanceo de carga (OMP-2, MPI-1).

## Integrador (`leapfrog.py`)

Leapfrog KDK, en el orden exacto de SPEC §5:

```
a_0 = A(x_0)
para cada paso:
    v = v + a · dt/2      # kick
    x = x + v · dt        # drift
    a = A(x)              # se reconstruye el árbol
    v = v + a · dt/2      # kick
```

- Son `steps + 1` evaluaciones de fuerza.
- La energía se registra en pasos enteros (x y v en el mismo instante): el paso 0, cada `--energy-every` pasos y el último.
- U se calcula con la suma directa O(N²), así que el registro de energía solo es viable para N de verificación (hasta ~20k). Para N grande está pendiente la D10.
- El integrador recibe una función `accel(pos)`: la misma rutina sirve con Barnes–Hut y con la directa.

## Uso

Todos los comandos se ejecutan desde la raíz del repositorio. Los archivos de `data/` no se versionan: **primero hay que generarlos**, porque si no, los comandos fallan con `FileNotFoundError`:

```powershell
py -m tools.gen_uniform --n 1000 --out data/uniform_1000.txt
```

```powershell
py -m tools.gen_uniform --n 5000 --out data/uniform_5000.txt
```

Solo fuerzas (un instante):

```powershell
py -m python_mp.bh_serial --input data/uniform_5000.txt --theta 0.5 --out data/bh_5000_acc.txt
```

Simulación con los parámetros de la SPEC (100 pasos, dt = 1e-3, ε = 0.01, θ = 0.5):

```powershell
py -m python_mp.sim_serial --input data/uniform_1000.txt --out out/bh_1000
```

La misma simulación con la suma directa, como referencia (`--direct` no está en la SPEC; solo existe en esta versión):

```powershell
py -m python_mp.sim_serial --input data/uniform_1000.txt --direct --out out/direct_1000
```

Salidas: `out/bh_1000_final.txt`, `out/bh_1000_energy.csv` (`step,t,K,U,E,px,py,pz`), `out/bh_1000_timing.csv` (formato común de `SPEC.md` §8) y, con `--dump-acc`, `out/bh_1000_acc.txt`. La carpeta `out/` no se versiona.

El CSV de tiempos no incluye la evaluación inicial (D3) ni la energía. `--machine` y `--rep` solo se escriben en ese CSV.

| Fase | `sim_serial` | `sim_mp` |
|---|---|---|
| `build` | construcción del árbol | árbol en el padre + apertura (o construcción, con `rebuild`) en el worker más lento |
| `comm` | — | el resto de la evaluación: memoria compartida, envío y recogida del `Pool`, espera |
| `force` | recorrido | recorrido del worker más lento |
| `integrate` | kicks y drift | kicks y drift |
| `total` | suma | suma (= pared de las fuerzas + integración) |

Con `--direct`, `sim_serial` solo escribe `force` e `integrate`. Ver `bench/PROTOCOLO.md`.

Para comparar fuerzas con la suma directa, ver [tools/README.md](../tools/README.md) (`compare_forces` y `theta_sweep`).

Simulación con multiprocessing (mismos parámetros y salidas, más `--workers` y `--strategy`; `--strategy` no está en la SPEC):

```powershell
py -m python_mp.sim_mp --input data/uniform_5000.txt --workers 4 --out out/mp_5000
```

Medir las estrategias:

```powershell
py -m python_mp.bench_strategies --n 5000 20000 --workers 1 2 4 8 12 --csv bench/results/py_strategies.csv --machine nombre
```

## Multiprocessing (`bh_mp.py`)

Cada worker ejecuta **el mismo** `accelerations_for` que la versión serial sobre su trozo de partículas, con el árbol completo. Fórmula, θ, ε e integrador no cambian, y el resultado es **idéntico bit a bit** al serial (lo comprueban las pruebas).

- **Pool persistente** con arranque `spawn` (igual en Windows y Linux): se crea una vez por simulación, no por paso.
- **Posiciones y masas en memoria compartida**: el padre escribe las posiciones nuevas antes de cada evaluación; los workers las leen sin copiarlas.
- **Reparto por costo** (costzones): trozos contiguos de índices con el mismo número total de interacciones de la evaluación anterior. En la primera evaluación todas las partículas cuentan igual. Con N = 20000 el desbalance (máx/medio) queda entre 1.00 y 1.08.

### Opciones para el árbol (PY-1)

| Estrategia | Cómo llega el árbol | Costo por paso | Riesgo |
|---|---|---|---|
| `shared` | El padre lo construye y copia sus arreglos planos a `shared_memory`; los workers los leen sin copiar | 1 construcción en serie + 1 copia O(nodos) (≈ 1 ms con N = 20000) | La construcción es fracción secuencial: los workers esperan mientras el padre construye |
| `rebuild` | Cada worker reconstruye el árbol a partir de las posiciones compartidas | p construcciones simultáneas; no hay transferencia | Trabajo y memoria repetidos p veces; compiten por núcleos y memoria |
| `pickle` | El padre lo construye y lo envía como argumento de cada tarea | 1 construcción + p serializaciones del árbol por la tubería | El envío crece con N y con p (≈ 30 MB por worker y paso con N = 200k) |

### Mediciones (portátil de Esteban: i5-13420H, 4 núcleos P con HT + 4 E = 8 físicos / 12 lógicos)

Una evaluación de fuerzas, θ = 0.5, mediana de 3 tras 1 de calentamiento. `total` es lo que tarda la evaluación para el integrador; `speedup` es respecto a la misma estrategia con 1 worker (D17).

N = 20000 (serial: construcción 0.92 s + recorrido 13.86 s = 14.78 s):

| workers | shared total | speedup | rebuild total | speedup | pickle total | speedup |
|---|---|---|---|---|---|---|
| 1 | 14.16 | 1.00 | 14.83 | 1.00 | 14.75 | 1.00 |
| 2 | 7.55 | 1.88 | 7.77 | 1.91 | 12.22* | 1.21 |
| 4 | 4.44 | 3.19 | 4.50 | 3.30 | 5.29 | 2.79 |
| 8 | 3.24 | 4.37 | 5.35 | 2.77 | 3.55 | 4.16 |
| 12 | 3.02 | 4.69 | 12.42 | 1.19 | 3.07 | 4.80 |

\* Medición anómala (construcción y recorrido más lentos de lo normal en ese caso): ruido del equipo; hay que repetirla.

N = 5000: con 12 workers, shared 0.63 s (4.23×), pickle 0.70 s (3.80×), rebuild 0.92 s (3.04×).

### Decisión: `shared`

- Es la más rápida o empatada en todos los casos con 8 y 12 workers, que es donde se mide el escalado.
- `rebuild` es competitiva hasta 4 workers (la construcción se hace en paralelo en cada worker en vez de en serie en el padre), pero **empeora desde 8**: con 12 workers y N = 20000 cada construcción tarda 6.5 s en vez de 0.9 s, porque 12 construcciones simultáneas compiten por 8 núcleos físicos y por el ancho de banda de memoria. Además necesita p copias del árbol.
- `pickle` empata con 12 workers en N = 20000, pero su costo de envío crece con p y con N (overhead 0.03 s con 1 worker y 0.09–0.11 s con 8–12); con N = 200k serían ≈ 30 MB por worker y paso.
- `shared` copia el árbol una sola vez (≈ 1 ms) y su memoria no crece con p.

### Por qué la curva se aplana

Con `shared`, N = 20000 y 12 workers, de 3.02 s por evaluación 0.90 s son la construcción en serie del padre (30 %). Es la fracción secuencial de Amdahl: aunque el recorrido escalara perfecto, la evaluación no bajaría de 0.9 s. Además, el recorrido pasa de 13.3 s (1 worker) a 2.3 s con 8 (eficiencia 71 %) y a 2.1 s con 12: los 4 núcleos E son más lentos que los P y, por encima de 8 procesos, los hilos de HT comparten núcleo físico.

## Rendimiento (portátil de Esteban, N = 5000, θ = 0.5)

Construcción 0.3 s y fuerzas 2.8 s por evaluación (≈ 318 interacciones por partícula). El recorrido es Python puro, así que con N = 200k una evaluación serial tardaría del orden de minutos; con multiprocessing baja unas 4–5 veces, insuficiente para 100 pasos con 200k sin resolver la D13.

Simulación de 100 pasos con N = 1000: Barnes–Hut 40 s, directa (numpy) 11 s. Con N tan pequeño, la suma directa vectorizada es más rápida que el recorrido en Python puro.
