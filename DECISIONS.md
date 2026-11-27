# Decisiones técnicas

Registro de decisiones que deben ser iguales en todas las versiones (Python, C/OpenMP, MPI, CUDA).
Cada decisión tiene un estado:

- **Fijada**: se usa así hasta que una medición justifique cambiarla (anotar el cambio abajo, con fecha).
- **Propuesta**: valor por defecto razonable, falta confirmarlo con una medición o con el profesor.
- **Pendiente**: hay que decidir antes del hito indicado.

Máquina de desarrollo: Intel i5-13420H, 4 núcleos P (con HT) + 4 núcleos E = 8 físicos / 12 lógicos, 23.6 GB RAM, WSL2 Ubuntu.
GPU: Colab, normalmente T4.

---

## Física y números

| # | Decisión | Valor | Estado | Hito |
|---|---|---|---|---|
| D1 | Constante gravitacional | G = 1 (lo fija el enunciado) | Fijada | — |
| D2 | Suavizado | Plummer: **a_i = Σ m_j r_ij / (r_ij² + ε²)^{3/2}**, potencial **Φ = −Σ m_i m_j / √(r_ij² + ε²)** (pares i<j). ε = 0.01 | Propuesta (ε) | H2 |
| D3 | Paso de tiempo | dt = 1e-3. Con ρ = 1, t_ff ≈ 0.54, así que 100 pasos (t = 0.1) no llegan al colapso | Propuesta | H4 |
| D4 | Integrador | Leapfrog KDK. Se calcula a(t₀) antes del bucle; cada paso = 1 evaluación de fuerzas | Propuesta | H4 |
| D5 | Criterio de apertura | Celda aceptada si **s / d < θ**, s = lado del cubo de la celda, d = distancia de la partícula al centro de masa de la celda. θ por defecto = 0.5, parámetro de línea de comandos | Fijada | H3 |
| D6 | Correctitud de fuerzas | N de verificación = 2000–5000. Error relativo por partícula \|a_BH − a_dir\| / \|a_dir\|; reportar mediana y percentil 99 por θ. Umbral para θ = 0.5: p99 < 1e-2 (ajustar con la tabla de H3) | Propuesta | H3 |
| D7 | Conservación de energía | \|ΔE / E₀\| < 1e-3 en 100 pasos | Propuesta | H4 |

## Árbol

| # | Decisión | Valor | Estado | Hito |
|---|---|---|---|---|
| D8 | Cubo raíz | Recalculado cada paso: min/max de posiciones, cubo con el lado mayor (+ pequeño margen) | Fijada | H3 |
| D9 | Construcción | Por claves de Morton de 63 bits (21 bits por eje), partículas ordenadas por clave. Python puede empezar con inserción simple en H3 | Propuesta | H6 |
| D10 | Partículas coincidentes / muy concentradas | Profundidad máxima = 21 niveles; si se alcanza, la hoja guarda varias partículas (bucket) y se suman directo. Evita recursión infinita | Propuesta | H3 |
| D11 | Disposición en memoria | Arreglos planos SoA: `first_child`, `n_children` (o `child[8]`), `mass`, `com_x/y/z`, `size`, `next` (para recorrido sin pila), `first_particle`, `n_particles`. Mismo diseño en Python (shared memory) y CUDA | Propuesta | H3 |

## Por versión

| # | Decisión | Opciones | Estado | Hito |
|---|---|---|---|---|
| D12 | ¿Se permite Numba en Python? | Sí → recorrido compilado. No → recorrido vectorizado con numpy | **Pendiente: preguntar al profesor** | H5 |
| D13 | Estrategia Python | A: árbol construido por el padre en `shared_memory`; B: cada worker reconstruye. Medir ambas. Pool persistente (arranque `spawn` en Windows) | Pendiente (se decide midiendo) | H5 |
| D14 | Balanceo de carga | Costo por partícula = nº de interacciones del paso anterior (costzones). OpenMP: corte por costo o `schedule(dynamic, chunk)`; MPI: corte de la curva de Morton por costo acumulado | Propuesta | H7 |
| D15 | Lenguaje MPI | C reutilizando `c/core/` (recomendado) o mpi4py | Pendiente | H8 |
| D16 | Implementación MPI | OpenMPI o MPICH en WSL2 | Pendiente | H8 |
| D17 | Intercambio del árbol en MPI | Árbol esencial local (LET): cada rank recorre su árbol local frente a la caja del rank destino, abre las celdas que no cumplen el criterio respecto a cualquier punto de esa caja y envía solo las celdas resultantes; `MPI_Alltoallv` (colectivo, sin deadlock por orden de send/recv) | Propuesta | H8b |
| D18 | Precisión CUDA | float32 en el recorrido (fp64 en T4 es ~1/32 del rendimiento). Tolerancias de D6 se revisan para float | Propuesta | H9 |
| D19 | Árbol en CUDA | Construcción tipo Karras (árbol radix sobre claves Morton) + centros de masa de abajo hacia arriba con contadores atómicos | Propuesta | H9c |
| D20 | Recorrido en CUDA | Iterativo con pila por hilo; partículas ordenadas por Morton para que un warp tenga caminos parecidos. Variante: voto de warp (abrir si algún lane lo necesita) | Propuesta | H9d |

## Medición y entorno

| # | Decisión | Valor | Estado | Hito |
|---|---|---|---|---|
| D21 | Qué se mide | Solo el bucle de simulación (sin E/S). 1 paso de calentamiento, mediana de 3–5 corridas | Fijada | H10 |
| D22 | Hilos / procesos | 1, 2, 4, 8 (enunciado) + 12 y 16 (más que núcleos). `OMP_PLACES=cores`, `OMP_PROC_BIND=close` y anotar qué núcleos (P/E) se usan | Propuesta | H7 |
| D23 | Formato de entrada | N filas × 7 columnas: x y z vx vy vz m. Lector que acepte comas o espacios y un encabezado opcional | Fijada | H1 |
| D24 | Formato de tiempos | CSV común: `version,N,theta,workers,step,phase,seconds`. Fases: `bbox`, `sort`, `build`, `com`, `force`, `integrate`, `comm` | Propuesta | H5 |
| D25 | Ubicación del repo | Está en OneDrive. Para compilar en WSL conviene clonarlo en `~/` (el acceso a `/mnt/c` es lento y OneDrive sincroniza binarios) | Pendiente | H6 |
| D26 | Git | Una rama por hito (`hN-nombre`), merge a `main` al verificar, tag `hN` | Fijada | — |

---

## Registro de cambios

| Fecha | Decisión | Cambio | Motivo / medición |
|---|---|---|---|
| 2026-11-27 | — | Documento creado (Hito 0) | — |
