# python_mp/: versión Python

Por ahora contiene la versión **serial** de Barnes–Hut, que es la referencia para la versión con `multiprocessing` (H5) y para comparar las demás versiones (T5 de [SPEC.md](../SPEC.md)).

| Archivo | Qué hace |
|---|---|
| `octree.py` | Construye el octree en arreglos planos: cubo raíz, subdivisión por octantes, masa y centro de masa |
| `bh_serial.py` | Recorre el árbol con una pila explícita y calcula las aceleraciones |
| `leapfrog.py` | Integrador leapfrog KDK y registro de energía; no depende de cómo se calculan las fuerzas |
| `sim_serial.py` | Simulación completa (Barnes–Hut o directa + leapfrog) con los parámetros y salidas de la SPEC |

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

Salidas: `out/bh_1000_final.txt`, `out/bh_1000_energy.csv` (`step,t,K,U,E,px,py,pz`) y, con `--dump-acc`, `out/bh_1000_acc.txt`. La carpeta `out/` no se versiona.

Para comparar fuerzas con la suma directa, ver [tools/README.md](../tools/README.md) (`compare_forces` y `theta_sweep`).

## Rendimiento (portátil de Esteban, N = 5000, θ = 0.5)

Construcción 0.3 s y fuerzas 2.8 s por evaluación (≈ 318 interacciones por partícula). El recorrido es Python puro, así que con N = 200k una evaluación tardaría del orden de minutos: es lo que hay que resolver en H5 (D13).

Simulación de 100 pasos con N = 1000: Barnes–Hut 40 s, directa (numpy) 11 s. Con N tan pequeño, la suma directa vectorizada es más rápida que el recorrido en Python puro.
