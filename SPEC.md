# Especificación común

Contrato que cumplen las cuatro versiones: Python con `multiprocessing`, MPI, C con OpenMP y CUDA.
Si una versión se aparta de algo de este documento, se anota aquí y en el informe.

Las marcas **[D#]** remiten a las decisiones abiertas de la sección 9. Mientras una decisión esté en estado *propuesta*, se usa el valor propuesto.

Equipo: Esteban y Juancho.

---

## 1. Formato de entrada y salida

**Entrada:** archivo de texto con N filas y 7 columnas: `x y z vx vy vz m`.

- Separador: espacios o comas. Se ignoran las líneas vacías, las que empiezan con `#` y un encabezado no numérico opcional **[D12]**.
- N se deduce del número de filas. Todo se lee en `double`.
- Validación al leer: valores finitos y m > 0. Si algo falla, el programa aborta indicando la línea.

**Salidas** (iguales en todas las versiones):

| Archivo | Contenido |
|---|---|
| `<prefijo>_final.txt` | Estado final en el formato de entrada, con `%.17g` |
| `<prefijo>_acc.txt` | `ax ay az` por partícula del paso 0, solo con `--dump-acc` |
| `<prefijo>_energy.csv` | `step,t,K,U,E,px,py,pz` |
| `<prefijo>_timing.csv` | Ver la sección 8 |

Las salidas por partícula van **en el orden original del archivo**. Las versiones que reordenan (Morton) guardan un arreglo `id` con la posición original de cada partícula.

## 2. Parámetros

Mismos nombres en todas las versiones.

| Parámetro | Por defecto | Nota |
|---|---|---|
| `--input` | — | obligatorio |
| `--steps` | 100 | el enunciado propone 100 para las mediciones |
| `--dt` | 1e-3 | **[D2]** |
| `--eps` | 0.01 | **[D1]** |
| `--theta` | 0.5 | θ = 0 equivale a la suma directa |
| `--workers` | 1 | procesos, hilos o ranks; en CUDA no aplica |
| `--energy-every` | 10 | **[D10]** |
| `--dump-acc` | off | escribe las aceleraciones del paso 0 |
| `--out` | `out/run` | prefijo de las salidas |

G = 1 fijo. Los generadores de `tools/` reciben además `--n` y `--seed`.

## 3. Fuerza con suavizado (Plummer)

```
a_i = G · Σ_{j≠i} m_j (x_j − x_i) / (|x_j − x_i|² + ε²)^{3/2}
Φ_i = −G · Σ_{j≠i} m_j / sqrt(|x_j − x_i|² + ε²)
U   = ½ Σ_i m_i Φ_i        K = ½ Σ_i m_i |v_i|²        E = K + U
```

- **Aceleración:** el término j = i da el vector cero gracias a ε, así que no hace falta excluirlo.
- **Potencial:** el término j = i **sí** se excluye, porque aportaría −m_i/ε.
- **Celda aceptada:** se trata como una partícula de masa `M_cell` situada en `com_cell`, con la misma fórmula. Solo monopolo **[D9]**.

## 4. Árbol y criterio Barnes–Hut

- **Cubo raíz**, recalculado en cada paso: centro = centro de la caja envolvente de las posiciones; lado L = mayor extensión × (1 + 1e-6) **[D6, D7]**.
- **Subdivisión:** octante `oct = (bx<<2) | (by<<1) | bz`, con b = 1 si la coordenada es mayor o igual que el centro de la celda. Es el mismo orden de bits que el código Morton.
- **Hojas:** como máximo 1 partícula. A la profundidad máxima (21 niveles, el límite de Morton con 63 bits) la hoja admite varias partículas, que se suman de forma directa **[D8]**.
- **Criterio de apertura:** la celda se acepta si `s / d < θ` (desigualdad estricta), con s = lado del cubo de la celda y d = distancia de la partícula al **centro de masa** de la celda **[D4]**. Si no se acepta, se examinan sus hijos. Una hoja siempre se calcula de forma directa.
- **Unicidad:** con hojas de una partícula y el cubo raíz definido como arriba, el octree es único. Inserción, Morton, MPI y CUDA construyen el mismo árbol, de modo que las fuerzas coinciden hasta el redondeo.
- **Celda propia:** si la partícula está dentro de la celda, d ≤ s√3, y la celda nunca se acepta con θ < 1/√3 ≈ 0.577. Para θ mayores se aplica la regla **[D5]**.

## 5. Integrador leapfrog (KDK)

```
a_0 = A(x_0)                               # evaluación inicial (árbol incluido)
for n = 0 .. steps-1:
    v_{n+½} = v_n + a_n · dt/2             # kick
    x_{n+1} = x_n + v_{n+½} · dt            # drift
    a_{n+1} = A(x_{n+1})                    # reconstruir el árbol y recorrerlo
    v_{n+1} = v_{n+½} + a_{n+1} · dt/2      # kick
```

Son `steps + 1` evaluaciones de fuerza. La energía se mide en pasos enteros, donde posición y velocidad están sincronizadas **[D3]**.

## 6. Pruebas de correctitud

Referencia: `tools/direct_sum.py`, suma directa O(N²) en float64 con numpy.

| Prueba | Qué comprueba | Criterio |
|---|---|---|
| T1 Dos cuerpos | m = ½ cada uno a distancia r; analítico m·r/(r²+ε²)^{3/2} | error < 1e-14 |
| T2 Tercera ley | Σ m_i a_i ≈ 0 en la suma directa | < 1e-12 · Σ m\|a\| |
| T3 θ = 0 | Barnes–Hut sin aproximación = suma directa | error relativo máximo < 1e-10 |
| T4 Barrido de θ | θ ∈ {0.3, 0.5, 0.7, 1.0}, N = 5000, semilla fija; error_i = \|a_BH − a_dir\| / \|a_dir\|; reportar mediana, p99 y máximo | θ = 0.5: p99 < 2e-2 **[D11]** |
| T5 Entre versiones | Cada versión frente al Barnes–Hut serial de referencia, mismo θ | double: < 1e-10; CUDA float: < 1e-5 **[D9, D11]** |
| T6 Energía | \|E(t) − E₀\| / \|E₀\| durante 100 pasos, N = 5000 y N = 20000 | < 1e-3 **[D11]** |
| T7 Determinismo | Misma entrada con 1, 2, 4 y 8 workers | igual que T5 |
| T8 Casos adversos | Cúmulo concentrado, partículas duplicadas, dos cúmulos en colisión | termina sin colgarse y pasa T4 |
| T9 CUDA | `compute-sanitizer` con memcheck, racecheck, initcheck y synccheck, N pequeño | 0 errores |

Ninguna versión se mide (sección 8) hasta pasar T3–T7.

## 7. Distribuciones de prueba

- **Uniforme** (la del enunciado): posiciones al azar en el cubo unitario, v = 0, m = 1/N, semilla fija.
- **Adversarias**, para preparar la demo: Plummer, dos cúmulos en colisión y 95 % de la masa concentrada en un volumen de 1e-3.
- Convenio de semillas: semilla = N, salvo que se indique otra.

## 8. Mediciones

- **Configuraciones:** N ∈ {20k, 50k, 100k, 200k}, θ = 0.5, 100 pasos. Workers ∈ {1, 2, 4, 8}, más {12, 16} para medir el efecto de usar más procesos que núcleos.
- **Qué se mide:** solo el bucle de simulación, sin E/S. Se descarta el paso de calentamiento y se toma la mediana de 3 a 5 repeticiones.
- **Fases comunes:** `bbox`, `sort` (Morton), `build`, `com`, `force`, `integrate`, `comm` (MPI, o comunicación entre procesos en Python).
- **CUDA:** reporta como mínimo las fases del enunciado: construcción del árbol, ordenamiento, recorrido e integración.

| Versión | Temporizador |
|---|---|
| Python | `time.perf_counter` |
| C | `omp_get_wtime` o `clock_gettime(CLOCK_MONOTONIC)` |
| MPI | `MPI_Wtime`, con `MPI_Barrier` antes de cada fase y el máximo entre ranks |
| CUDA | `cudaEvent` |

**CSV común:**

```
version,variant,machine,N,theta,eps,dt,workers,rep,phase,seconds_total,steps
```

**Métricas derivadas:** tiempo por paso, speedup **[D17]**, eficiencia, interacciones medias por partícula, desbalance de carga (max/mean), bytes enviados (MPI), interacciones por segundo (CUDA).

**Entorno registrado con cada medición:** CPU, núcleos físicos y lógicos, compilador y flags, `OMP_PLACES` y `OMP_PROC_BIND`.

## 9. Decisiones abiertas

Estado: *propuesta* (se usa mientras no se acuerde otra cosa) o *acordada* (anotar fecha en `DECISIONS.md`).

| # | Decisión | Propuesta | Estado |
|---|---|---|---|
| D1 | Valor de ε, ¿fijo o dependiente de N? (con N = 200k la separación media es 0.017) | 0.01 fijo | propuesta |
| D2 | dt (la distribución concentrada de la demo tiene un t_ff mucho menor que la uniforme, ≈ 0.54) | 1e-3 por defecto, ajustable | propuesta |
| D3 | Variante del leapfrog y si la evaluación inicial entra en la medición | KDK; la inicial no se mide | propuesta |
| D4 | "Distancia a la partícula": ¿al centro de masa o al centro geométrico? ¿Lado o diagonal? | Centro de masa y lado | propuesta |
| D5 | Regla para la celda propia cuando θ > 0.577 | Abrir siempre una celda que contenga a la partícula | propuesta |
| D6 | Definición del cubo raíz | Sección 4 | propuesta |
| D7 | Margen del cubo raíz y bits de Morton | 1e-6 y 21 bits por eje | propuesta |
| D8 | Hoja de 1 partícula con bucket a profundidad máxima | Sí | propuesta |
| D9 | Precisión en CUDA y si se añade cuadrupolo | Float en recorrido y acumuladores; solo monopolo | propuesta |
| D10 | Energía con N grande (la suma directa con 200k son 2·10¹⁰ pares) | Directa con N ≤ 20k; potencial por árbol con N grande | propuesta |
| D11 | Umbrales de error T4–T6 | Fijados tras medir la referencia: T4 p99 < 2e-2 con θ = 0.5 (medido 1.6e-2; el propuesto 1e-2 exige θ = 0.3, 2.8 veces más interacciones); T5 y T6 sin cambios | acordada |
| D12 | Formato exacto del archivo de la demo | Lector tolerante (sección 1) | propuesta |
| D13 | ¿Se permite Numba? ¿Python corre 100 pasos con 200k? | Sin Numba (solo numpy). Python se mide con 10 pasos y se compara por tiempo por paso; documentado en el informe | acordada |
| D14 | MPI en C o mpi4py; OpenMPI o MPICH | C + OpenMPI, reutilizando `c/core/` | propuesta |
| D15 | OpenMP o pthreads | OpenMP | propuesta |
| D16 | Máquina de referencia para las mediciones | Portátil de Esteban (i5-13420H: 8 núcleos físicos, 12 lógicos), conectado a la corriente; CUDA en la T4 de Colab | acordada |
| D17 | Base del speedup | Misma versión con 1 worker; la serial como referencia adicional | propuesta |
| D18 | Flags de compilación | `-O3 -march=native`, sin `-ffast-math` | propuesta |
| D19 | Árbol en CUDA y asignación de partículas a warps | Karras + orden Morton (se puede posponer al H9) | propuesta |
| D20 | Reparto del trabajo y flujo de git | Esteban: especificación, referencia, Python multiprocessing, MPI, mediciones, informe y demo. Juancho: leapfrog y simulación serial, OpenMP y CUDA. Commits directos a `main`, sin pull requests | acordada |
