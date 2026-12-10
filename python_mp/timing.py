"""CSV de tiempos con el formato común de SPEC.md §8, igual al de C, MPI y CUDA.

    version,variant,machine,N,theta,eps,dt,workers,rep,phase,seconds_total,steps

Una fila por fase con el tiempo acumulado de todos los pasos, sin la
evaluación inicial (D3), más una fila `total` con la suma de las fases.
"""

TIMING_HEADER = "version,variant,machine,N,theta,eps,dt,workers,rep,phase,seconds_total,steps"


def write_timing_csv(path, version, variant, machine, n, theta, eps, dt, workers, rep, steps, phases):
    """Escribe el CSV. `phases` es un dict fase -> segundos, en el orden de salida."""
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(TIMING_HEADER + "\n")
        rows = list(phases.items()) + [("total", sum(phases.values()))]
        for phase, seconds in rows:
            f.write(f"{version},{variant},{machine},{n},{theta:g},{eps:g},{dt:g},{workers},{rep},"
                    f"{phase},{seconds:.6f},{steps}\n")
