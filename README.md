# barnes-hut-PCyD

Simulación gravitacional de N cuerpos con el algoritmo de Barnes–Hut, paralelizada en cuatro versiones:
Python con `multiprocessing`, MPI, C con OpenMP y CUDA (Google Colab).
Proyecto final de PCyD.

La especificación común (formato, parámetros, fuerza, criterio de apertura, integrador, pruebas y mediciones) está en [SPEC.md](SPEC.md); el registro de lo acordado, en [DECISIONS.md](DECISIONS.md).

## Estructura

```
tools/        Herramientas comunes (Python + numpy): generadores, lector, suma directa O(N²), comparación de fuerzas, energía
python_mp/    Versión Python con multiprocessing
c/core/       Núcleo C compartido: E/S, Morton, árbol, fuerza, leapfrog, temporizador
c/openmp/     Versión C con OpenMP
c/mpi/        Versión MPI (partición por Morton + árbol esencial local)
cuda/         Versión CUDA y notebook de Colab
tests/        Casos pequeños y scripts de verificación
bench/        Scripts de escalado; bench/results/ guarda los CSV resumidos
data/         Distribuciones generadas (no se versionan)
report/       Informe (máx. 6 páginas) y diapositivas de la sustentación
DEMO.md       Guía de la demostración: comandos, diagnóstico y modificaciones ensayadas
SUSTENTACION.md  Práctica de la sustentación: deadlocks y condiciones de carrera en MPI y CUDA
GUION.md      Guion de estudio: diseño, números, predicciones y preguntas probables
COMANDOS.md   Todos los comandos: compilar, generar datos, correr, verificar y medir
```

## Formato de entrada

Archivo de texto con N filas y 7 columnas: `x y z vx vy vz m` (separadas por espacios o comas).
El detalle de la entrada y de las salidas está en [tools/README.md](tools/README.md).

## Pruebas de referencia

Desde la raíz del repositorio (en Windows, `py` en lugar de `python`):

```
python -m unittest -v
```

## Plan de hitos

| Hito | Contenido | Verificación | Estado |
|---|---|---|---|
| H0 | Esqueleto, `.gitignore`, `DECISIONS.md` | Estructura creada | ✅ |
| H1 | Generadores + lector/escritor | Forma N×7, Σm = 1, misma semilla → mismo hash | ✅ |
| H2 | Suma directa O(N²) + energía | Dos cuerpos analítico, Σ m·a ≈ 0 | ✅ |
| H3 | Barnes–Hut serial en Python | θ = 0 ≡ directa; tabla de error vs θ | ✅ |
| H4 | Leapfrog + bucle | \|ΔE/E₀\| < tolerancia | ✅ |
| H5 | Python multiprocessing (estrategias A y B) | Fuerzas = H3; tiempos que justifiquen la elección | ✅ |
| H6 | Núcleo C serial | Fuerzas vs directa | ✅ |
| H7 | OpenMP: árbol paralelo + balanceo | Fuerzas; escalado 1–16 hilos | ✅ |
| H8a | MPI: partición Morton por costo | Fuerzas (árbol aún replicado) | ✅ |
| H8b | MPI: árbol esencial local | Fuerzas; bytes enviados por rank | ✅ |
| H9a–e | CUDA: directa → Morton/sort → árbol plano → recorrido → tiempos por fase + compute-sanitizer | Fuerzas en cada sub-hito | ✅ |
| H10 | Benchmarks + distribuciones adversariales | CSV y gráficas | ✅ |
| H11 | Informe + ensayo de modificaciones en vivo | Cambios en < 10 min | ✅ |

## Entorno

- C y MPI: WSL2 (Ubuntu), gcc con OpenMP y OpenMPI (D14). Instalar con `sudo apt-get install -y build-essential openmpi-bin libopenmpi-dev`.
- CUDA: Google Colab (GPU T4), tiempos con `cudaEvent`, errores con `compute-sanitizer`.
- Python: 3.x con numpy.
