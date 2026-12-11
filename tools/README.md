# tools/: herramientas comunes

Herramientas en Python + numpy que comparten las cuatro versiones: generan las entradas y calculan la referencia contra la que se verifica Barnes–Hut. Siguen [SPEC.md](../SPEC.md).

| Archivo | Qué hace |
|---|---|
| `particles_io.py` | Lee y escribe archivos de partículas y de vectores por partícula |
| `gen_uniform.py` | Genera la distribución uniforme del enunciado, con semilla fija |
| `gen_concentrated.py` | Distribución concentrada (SPEC §7): 95 % de las partículas en un cubo de volumen 1e-3; para medir el desbalance. `--center` lo saca del centro |
| `gen_plummer.py` | Esfera de Plummer en equilibrio y, con `--collision`, dos esferas en colisión (SPEC §7) |
| `inspect_particles.py` | Describe un archivo antes de simularlo: caja, concentración, repetidas y un dt sugerido (`DEMO.md`) |
| `summarize_timing.py` | Resume un CSV de tiempos (SPEC §8): mediana por fase, speedup y eficiencia |
| `direct_sum.py` | Suma directa O(N²) en float64: aceleraciones, potencial y energía |
| `compare_forces.py` | Error relativo por partícula frente a una referencia (mediana, p99, máximo) |
| `theta_sweep.py` | Tabla de error y costo de Barnes–Hut serial frente a la directa para varios θ |

Todos los comandos se ejecutan **desde la raíz del repositorio** y como módulo (`-m`). En Windows, usa `py` si `python` abre la Microsoft Store.

## Formato de entrada (partículas)

Archivo de texto con **N filas y 7 columnas**:

```
x y z vx vy vz m
```

- Separador: espacios, tabuladores o comas.
- Se ignoran las líneas vacías y las que empiezan con `#`.
- Se admite **un** encabezado no numérico (por ejemplo `x,y,z,vx,vy,vz,m`), solo antes de la primera fila de datos.
- N se deduce del número de filas. Todo se lee en float64.
- Validación: cada valor debe ser finito y la masa > 0. Si algo falla, el lector lanza `ParticleFormatError` indicando el archivo y la línea.

Ejemplo:

```
# dos partículas
0.1 0.2 0.3 0 0 0 0.5
0.4,0.5,0.6,0,0,0,0.5
```

## Formato de salida

| Archivo | Contenido | Quién lo escribe |
|---|---|---|
| Partículas | Mismo formato que la entrada, separado por espacios, sin encabezado, con `%.17g` | `gen_uniform.py`; más adelante, el estado final de cada versión |
| Aceleraciones (`*_acc.txt`) | N filas `ax ay az`, con `%.17g`, **en el orden original del archivo de entrada** | `direct_sum.py --out` |

`%.17g` garantiza que un float64 se lee de vuelta exactamente igual, así que la ida y vuelta no pierde precisión.

## Uso

Generar una distribución uniforme (semilla = N si no se indica otra):

```powershell
py -m tools.gen_uniform --n 5000 --out data/uniform_5000.txt
```

Generar la distribución concentrada (mismo convenio de semilla):

```powershell
py -m tools.gen_concentrated --n 50000 --out data/concentrated_50000.txt
```

Calcular la referencia directa y guardar las aceleraciones:

```powershell
py -m tools.direct_sum --input data/uniform_5000.txt --eps 0.01 --out data/uniform_5000_acc.txt
```

Imprime N, K, U, E y la comprobación de la tercera ley (`|sum m*a| / sum m*|a|`, que debe quedar cerca de 1e-16).

Tiempos de referencia en el portátil de Esteban (aceleraciones + potencial): N = 5000 → ~6 s, N = 20000 → ~75 s. Está pensada para N de verificación (hasta ~20k); para N mayores el costo crece como N².

## Comparar Barnes–Hut con la suma directa

Comparar dos archivos de aceleraciones:

```powershell
py -m tools.compare_forces --test data/bh_5000_acc.txt --ref data/uniform_5000_acc.txt
```

Barrido de θ (genera N uniformes o lee un archivo):

```powershell
py -m tools.theta_sweep --n 2000 --thetas 0 0.3 0.5 0.7 1.0
```

## Pruebas

```powershell
py -m unittest -v
```

Usa solo `unittest` de la biblioteca estándar; no hace falta instalar nada además de numpy. Las pruebas de Barnes–Hut serial están en [tests/test_bh_serial.py](../tests/test_bh_serial.py) (ver [python_mp/README.md](../python_mp/README.md)). Las de estas herramientas están en [tests/test_reference.py](../tests/test_reference.py) y cubren:

- **Generador:** reproducibilidad con la misma semilla, semilla por defecto = N, posiciones en [0, 1)³, v = 0, m = 1/N y Σm = 1.
- **Lectura/escritura:** ida y vuelta sin pérdida; comas, comentarios y encabezado; errores con número de línea (columnas, texto, masa ≤ 0, nan).
- **Suma directa:** T1 de SPEC §6 (dos cuerpos, aceleración y potencial analíticos), T2 (tercera ley), exclusión del término j = i, ε = 0 sin divisiones por cero en la diagonal, independencia del tamaño de bloque, invariancia por traslación, energía cinética y momento.
