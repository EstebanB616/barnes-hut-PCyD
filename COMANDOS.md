# Comandos del proyecto

Todos los comandos para compilar, generar datos, correr las cuatro versiones, verificar y medir. Las salidas de ejemplo son de corridas reales en el portátil de Esteban.

Dónde corre cada cosa:

| Qué | Dónde | Terminal |
|---|---|---|
| Python (serial y multiprocessing), herramientas, pruebas | Windows | PowerShell, en la raíz del repo |
| C con OpenMP y MPI | WSL2 (Ubuntu) | `wsl -d Ubuntu`, en la raíz del repo |
| CUDA | Google Colab (GPU T4) | Notebook `cuda/barnes_hut_cuda.ipynb` |

En Windows se usa `py`, no `python`. Los comandos de WSL están en bloques `bash`; los de Windows, en bloques `powershell`.

---

## 0. Instalar (una sola vez)

WSL (necesita internet y la contraseña de Ubuntu):

```bash
sudo apt-get install -y build-essential openmpi-bin libopenmpi-dev htop
```

Windows (Python 3 con numpy; matplotlib solo para las figuras del informe):

```powershell
py -m pip install numpy matplotlib
```

Informe: MiKTeX (`pdflatex`).

## 1. Abrir las terminales

PowerShell, en la raíz del repo:

```powershell
cd C:\Users\esteb\OneDrive\Escritorio\PCyD\barnes-hut-PCyD
```

WSL, en la misma carpeta:

```powershell
wsl -d Ubuntu
```

```bash
cd /mnt/c/Users/esteb/OneDrive/Escritorio/PCyD/barnes-hut-PCyD
```

## 2. Compilar (WSL)

```bash
make c mpi        # bin/bh_omp y bin/bh_mpi
make clean        # borra bin/ y build/
```

CUDA se compila en Colab (`make cuda cuda-debug`); lo hace la sección 3 del notebook.

## 3. Generar datos (Windows)

Todos escriben el formato común: N filas `x y z vx vy vz m`. La semilla por defecto es N, así que el mismo comando da siempre el mismo archivo.

```powershell
py -m tools.gen_uniform --n 20000 --out data/uniform_20000.txt
py -m tools.gen_concentrated --n 100000 --out data/concentrated_100000.txt
py -m tools.gen_concentrated --n 100000 --center 0.8 0.8 0.8 --out data/corner_100000.txt
py -m tools.gen_plummer --n 100000 --out data/plummer_100000.txt
py -m tools.gen_plummer --n 100000 --collision --out data/collision_100000.txt
```

| Generador | Opciones útiles |
|---|---|
| `gen_uniform` | `--n`, `--seed`, `--out` |
| `gen_concentrated` | `--fraction` (0.95 en el cúmulo), `--side` (0.1), `--center x y z` (0.5 0.5 0.5) |
| `gen_plummer` | `--a` (radio de escala), `--rmax`, `--cold` (sin velocidades: colapso), `--collision`, `--separation` (0.4), `--impact` (0.05), `--vrel` (4) |

Tamaños de las mediciones del informe: 20 000, 50 000, 100 000 y 200 000 (uniformes); 5000 para las pruebas de energía y θ.

## 4. Describir una distribución (Windows)

Antes de correr nada con una distribución desconocida:

```powershell
py -m tools.inspect_particles data/demo.txt
```

Imprime: N, masa total, caja envolvente, lado del cubo raíz, centro de masa, percentiles del radio, rapidez rms, fracción en la celda más llena (rejilla 16³), celdas vacías, posiciones repetidas y un dt sugerido. Cómo leerlo: `DEMO.md`, sección 2.

## 5. Correr cada versión

Opciones comunes a las cuatro versiones:

| Opción | Por defecto | Qué hace |
|---|---|---|
| `--input ARCHIVO` | (obligatoria) | Partículas de entrada |
| `--steps N` | 100 | Pasos de tiempo |
| `--dt X` | 1e-3 | Paso de tiempo |
| `--eps X` | 0.01 | Suavizado |
| `--theta X` | 0.5 | Criterio de apertura (0 = suma directa) |
| `--energy-every K` | 10 | Energía cada K pasos (es O(N²); 0 la desactiva) |
| `--dump-acc` | no | Escribe las aceleraciones del paso 0 |
| `--out PREFIJO` | `out/run` | Prefijo de las salidas |
| `--machine`, `--rep` | | Etiquetas para el CSV de tiempos |

### Python serial (Windows)

```powershell
py -m python_mp.sim_serial --input data/uniform_5000.txt --steps 10 --out out/serial
py -m python_mp.sim_serial --input data/uniform_5000.txt --steps 0 --direct --dump-acc --out out/directa
```

`--direct` usa la suma directa en lugar de Barnes–Hut (referencia).

### Python con multiprocessing (Windows)

```powershell
py -m python_mp.sim_mp --input data/uniform_20000.txt --workers 8 --steps 10 --out out/py
```

- `--workers N`: procesos del Pool (1 por defecto).
- `--strategy shared|rebuild|pickle`: cómo llega el árbol a los workers (`shared` por defecto).
- Es lento: ~4.7 s por paso con N = 20 000 y 1 worker. Con N = 100 000 usar 3–10 pasos.

Comparar las tres estrategias del árbol:

```powershell
py -m python_mp.bench_strategies --n 20000 --workers 1 4 8 12 --strategies shared rebuild pickle
```

### C con OpenMP (WSL)

```bash
./bin/bh_omp --input data/uniform_20000.txt --workers 8
./bin/bh_omp --input data/concentrated_100000.txt --workers 8 --schedule static --steps 5 --energy-every 0
```

- `--workers N`: hilos (1 por defecto).
- `--schedule dynamic|costzones|static`: reparto del recorrido (`dynamic` por defecto).

Salida de ejemplo (N = 5000, 4 hilos, 20 pasos):

```
hilos = 4, schedule = dynamic, nodos = 7390, interacciones por particula = 318.1
tiempo por fase (sin la evaluacion inicial): bbox 0.000 s, sort 0.007 s, build 0.007 s, force 0.061 s, integrate 0.001 s
desbalance medio de la fase force (max/medio): 1.016
max |E - E0| / |E0| = 2.221e-07
```

### MPI (WSL)

```bash
mpirun --oversubscribe -np 8 ./bin/bh_mpi --input data/uniform_20000.txt
mpirun --oversubscribe -np 8 ./bin/bh_mpi --input data/corner_100000.txt --balance count --steps 5 --energy-every 0
```

- El número de procesos lo fija `-np`. `--oversubscribe` hace falta porque WSL informa menos núcleos de los que hay.
- `--balance cost|count`: peso de cada partícula al repartir la curva de Morton (`cost` = interacciones del paso anterior).

Salida de ejemplo (N = 5000, 4 procesos, 20 pasos):

```
procesos = 4, balance = cost, particulas por proceso al final: min 1220, max 1274
tiempo por fase (max entre ranks, sin la evaluacion inicial): bbox 0.001 s, sort 0.003 s, comm 0.004 s, build 0.006 s, force 0.064 s, integrate 0.000 s
desbalance (max/medio): fuerza 1.037, interacciones 1.000
enviado por paso: total 505.2 KB, max por rank 139.7 KB
nodos del arbol esencial por rank (media por paso): max 4093, medio 3817
```

### CUDA (Colab)

1. Abrir `cuda/barnes_hut_cuda.ipynb` desde GitHub en Colab (enlace al principio del notebook) con GPU T4: **Entorno de ejecución → Cambiar tipo de entorno → T4 GPU**.
2. Si el entorno ya se usó antes: **Entorno de ejecución → Desconectar y borrar el entorno**.
3. **Entorno de ejecución → Ejecutar todas**. La celda de la sección 3 debe mostrar el último commit.
4. Para guardar la sesión probada: **Archivo → Guardar una copia en GitHub**, mismo repositorio y ruta `cuda/barnes_hut_cuda.ipynb`.

Secciones: 1 parámetros, 2 GPU, 3 compilación, 4 correctitud (T3, T5, T8, T6), 5 pruebas, 6 `compute-sanitizer` (T9), 7 tiempos por fase, 8 estrategias y θ, 9 demo con una distribución nueva.

Dentro del notebook, el programa se llama así (las opciones comunes más estas):

```bash
!./bin/bh_cuda --input data/collision_100000.txt --strategy warp --block 128 --assign morton --out out/nb/demo
```

- `--strategy warp|thread`: `warp` = los 32 hilos recorren el árbol juntos; `thread` = cada hilo por su cuenta.
- `--block N`: hilos por bloque, múltiplo de 32 (128).
- `--assign morton|input`: qué partícula toma cada hilo (orden de Morton o del archivo).

Para la demo: subir el archivo con el panel **Archivos** a `barnes-hut-PCyD/data/`, poner `DEMO_FILE = "data/<archivo>"` en la sección 9 y ejecutar solo las secciones 1–4 y 9.

## 6. Salidas

Cada corrida escribe, con el prefijo de `--out`:

| Archivo | Contenido |
|---|---|
| `<prefijo>_final.txt` | Partículas al final (mismo formato que la entrada) |
| `<prefijo>_timing.csv` | Tiempos por fase (formato común de `SPEC.md` §8) |
| `<prefijo>_energy.csv` | Energía cada K pasos (si `--energy-every` > 0) |
| `<prefijo>_acc.txt` | Aceleraciones del paso 0 (con `--dump-acc`), en el orden del archivo de entrada |

Resumir un CSV de tiempos (mediana por fase, speedup y eficiencia):

```powershell
py -m tools.summarize_timing out/run_timing.csv
```

## 7. Verificar la correctitud

Todas las pruebas (desde Windows; las de C y MPI llaman a WSL, y las 8 de CUDA se omiten fuera de Colab):

```powershell
py -m unittest -v
py -m unittest tests.test_c_mpi -v
```

Fuerzas frente a la suma directa (T3/T4):

```powershell
py -m tools.direct_sum --input data/uniform_5000.txt --out data/uniform_5000_acc.txt
```

```bash
./bin/bh_omp --input data/uniform_5000.txt --steps 0 --theta 0 --dump-acc --out out/t0
```

```powershell
py -m tools.compare_forces --test out/t0_acc.txt --ref data/uniform_5000_acc.txt
```

Imprime la mediana, el p99 y el máximo del error relativo. Con θ = 0 debe quedar por debajo de 1e-10 (da mediana 2e-15 y máximo 5e-14); con θ = 0.5, p99 < 2e-2 (D11).

Entre versiones (T5): comparar el `_acc.txt` de dos versiones con el mismo θ; en double debe dar < 1e-10.

Barrido de θ:

```powershell
py -m tools.theta_sweep --n 5000 --thetas 0.3 0.5 0.7 1.0
```

Energía (T6): la última línea de cada corrida, `max |E - E0| / |E0|`; con 100 pasos y la uniforme de 5000 o 20 000 debe ser < 1e-3 (da ~5e-6).

## 8. Monitoreo

| Versión | Herramienta |
|---|---|
| OpenMP y MPI | `htop` en otra terminal de WSL (`F2` → columnas; `t` vista de árbol) |
| Python | Administrador de tareas → Rendimiento → CPU → clic derecho → Cambiar gráfico a → Procesadores lógicos |
| CUDA | `!nvidia-smi` en una celda de Colab |

## 9. Mediciones

Batería de C y MPI (WSL; ~50 min con los valores por defecto):

```bash
bash bench/run_battery.sh
NS="20000" WORKERS="1 2 4 8" REPS=1 bash bench/run_battery.sh     # versión corta
```

Batería de Python (Windows; ~35 min):

```powershell
py bench/run_battery_py.py                        # N = 20k y 50k; 1–16 workers; 3 repeticiones de 10 pasos
```

Copias independientes de 1 hilo (cuánto se frena cada núcleo con los demás ocupados):

```bash
KS="1 2 4 8 12" bash bench/throughput.sh
```

Escalado rápido de una sola versión:

```bash
bash c/openmp/bench.sh data/uniform_20000.txt
bash c/mpi/bench.sh data/uniform_20000.txt
```

Los resultados quedan en `bench/results/` (CSV, resúmenes y el estado del entorno). El protocolo está en `bench/PROTOCOLO.md`.

## 10. Informe (Windows)

```powershell
py report/make_figures.py
cd report
pdflatex main.tex
pdflatex main.tex
```

Se compila dos veces para que salgan bien las referencias. Resultado: `report/main.pdf`.

## 11. Día de la demo: secuencia corta

```powershell
py -m tools.inspect_particles data/demo.txt
```

```bash
htop                                   # en una segunda terminal de WSL
./bin/bh_omp --input data/demo.txt --workers 8 --energy-every 20 --out out/demo_omp
mpirun --oversubscribe -np 8 ./bin/bh_mpi --input data/demo.txt --energy-every 20 --out out/demo_mpi
```

```powershell
py -m python_mp.sim_mp --input data/demo.txt --workers 12 --steps 3 --energy-every 0 --out out/demo_py
```

Y en Colab, la sección 9 con `DEMO_FILE = "data/demo.txt"`. Diagnóstico y modificaciones: `DEMO.md`, secciones 4 y 5.

## 12. Problemas comunes

| Problema | Solución |
|---|---|
| `python` no existe en Windows | Usar `py` |
| `UnicodeEncodeError` al imprimir θ | `$env:PYTHONIOENCODING = "utf-8"` en PowerShell |
| `mpirun` no deja lanzar 8 o más procesos | Agregar `--oversubscribe` |
| Las pruebas de numpy fallan en WSL | WSL no tiene numpy: correr las pruebas desde Windows con `py` |
| Leer o escribir 200 000 partículas en `/mnt/c` tarda mucho | Es OneDrive desde WSL: copiar los datos a `$HOME` (la batería ya lo hace) |
| La energía tarda mucho con N grande | Es O(N²): `--energy-every 0` o 20 |
| El notebook usa código viejo | Desconectar y borrar el entorno de Colab, y volver a ejecutar |
