"""Integrador leapfrog KDK (kick-drift-kick), exactamente como en SPEC.md §5.

    a_0 = A(x_0)                               # evaluación inicial
    for n = 0 .. steps-1:
        v_{n+½} = v_n + a_n · dt/2             # kick
        x_{n+1} = x_n + v_{n+½} · dt            # drift
        a_{n+1} = A(x_{n+1})                    # reconstruir el árbol y recorrerlo
        v_{n+1} = v_{n+½} + a_{n+1} · dt/2      # kick

Son steps + 1 evaluaciones de fuerza. Al final de cada paso, x y v están en el
mismo instante t = (n+1)·dt, y ahí se mide la energía (D3).

El integrador no sabe cómo se calculan las fuerzas: recibe una función
`accel(pos) -> acc`. Así la misma rutina sirve con Barnes–Hut y con la suma
directa de referencia, y la comparación entre ambas solo cambia la fuerza.
"""

import time
from dataclasses import dataclass, field

import numpy as np

from tools.direct_sum import kinetic_energy, potential_energy, total_momentum

ENERGY_COLUMNS = ["step", "t", "K", "U", "E", "px", "py", "pz"]


def energy_row(step, dt, pos, vel, mass, eps):
    """Fila del registro de energía (SPEC.md §1): step, t, K, U, E, px, py, pz.

    U se calcula con la suma directa O(N²): válido para N de verificación
    (hasta ~20k). Para N grande queda pendiente la D10 (potencial por árbol).
    """
    kin = kinetic_energy(vel, mass)
    pot = potential_energy(pos, mass, eps)
    px, py, pz = total_momentum(vel, mass)
    return {"step": step, "t": step * dt, "K": kin, "U": pot, "E": kin + pot,
            "px": px, "py": py, "pz": pz}


@dataclass
class LeapfrogResult:
    pos: np.ndarray                 # posiciones finales
    vel: np.ndarray                 # velocidades finales
    acc0: np.ndarray                # aceleraciones del paso 0 (para --dump-acc)
    energy: list = field(default_factory=list)   # filas de energy_row
    force_evaluations: int = 0
    seconds_force: float = 0.0      # sin contar la evaluación inicial (D3)
    seconds_integrate: float = 0.0


def run_leapfrog(pos, vel, mass, accel, dt, steps, eps, energy_every=10):
    """Integra `steps` pasos con leapfrog KDK.

    accel         función pos -> acc (N, 3); se llama steps + 1 veces
    eps           suavizado, solo para el potencial del registro de energía
    energy_every  cada cuántos pasos se registra la energía; siempre se
                  registran el paso 0 y el último. 0 desactiva el registro.
    """
    pos = np.array(pos, dtype=np.float64)   # copias: no se modifican las entradas
    vel = np.array(vel, dtype=np.float64)
    mass = np.asarray(mass, dtype=np.float64)
    if dt <= 0:
        raise ValueError(f"dt debe ser > 0 y es {dt}")
    if steps < 0:
        raise ValueError(f"steps debe ser >= 0 y es {steps}")

    acc = accel(pos)                        # a_0
    result = LeapfrogResult(pos=pos, vel=vel, acc0=acc.copy(), force_evaluations=1)
    if energy_every > 0:
        result.energy.append(energy_row(0, dt, pos, vel, mass, eps))

    half_dt = 0.5 * dt
    for n in range(steps):
        t0 = time.perf_counter()
        vel += half_dt * acc                # kick:  v_{n+½} = v_n + a_n·dt/2
        pos += dt * vel                     # drift: x_{n+1} = x_n + v_{n+½}·dt
        t1 = time.perf_counter()
        acc = accel(pos)                    # a_{n+1} = A(x_{n+1})
        t2 = time.perf_counter()
        vel += half_dt * acc                # kick:  v_{n+1} = v_{n+½} + a_{n+1}·dt/2
        t3 = time.perf_counter()

        result.force_evaluations += 1
        result.seconds_force += t2 - t1
        result.seconds_integrate += (t1 - t0) + (t3 - t2)

        step = n + 1
        if energy_every > 0 and (step % energy_every == 0 or step == steps):
            result.energy.append(energy_row(step, dt, pos, vel, mass, eps))

    return result


def relative_energy_drift(energy_rows):
    """max_t |E(t) − E_0| / |E_0| sobre las filas registradas (prueba T6)."""
    e0 = energy_rows[0]["E"]
    return max(abs(row["E"] - e0) for row in energy_rows) / abs(e0)


def write_energy_csv(path, energy_rows):
    """Escribe el registro de energía con el formato de SPEC.md §1."""
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(",".join(ENERGY_COLUMNS) + "\n")
        for row in energy_rows:
            values = [str(row["step"])] + [f"{row[c]:.17g}" for c in ENERGY_COLUMNS[1:]]
            f.write(",".join(values) + "\n")
