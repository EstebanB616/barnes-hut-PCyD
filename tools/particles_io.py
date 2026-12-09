"""Lectura y escritura de archivos de partículas (SPEC.md §1).

Formato: N filas y 7 columnas  x y z vx vy vz m.
- Separador: espacios, tabuladores o comas.
- Se ignoran las líneas vacías y las que empiezan con '#'.
- Se admite un encabezado no numérico, solo antes de la primera fila de datos.
- Cada valor debe ser finito y la masa debe ser > 0.

Las partículas se devuelven como tres arreglos float64:
    pos  (N, 3)   vel  (N, 3)   mass  (N,)
"""

import math

import numpy as np

N_COLUMNS = 7


class ParticleFormatError(ValueError):
    """Error de formato en un archivo de partículas; el mensaje indica la línea."""


def parse_particles(lines, source="<entrada>"):
    """Convierte las líneas de texto en (pos, vel, mass).

    Recibe cualquier iterable de cadenas, de modo que se puede probar sin archivos.
    """
    rows = []
    header_seen = False

    for line_number, raw_line in enumerate(lines, start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue

        fields = line.replace(",", " ").split()
        try:
            values = [float(field) for field in fields]
        except ValueError:
            # Un único encabezado no numérico, y solo antes de los datos.
            if not rows and not header_seen:
                header_seen = True
                continue
            raise ParticleFormatError(
                f"{source}, línea {line_number}: valor no numérico: {line!r}"
            ) from None

        if len(values) != N_COLUMNS:
            raise ParticleFormatError(
                f"{source}, línea {line_number}: se esperaban {N_COLUMNS} columnas "
                f"(x y z vx vy vz m) y hay {len(values)}"
            )
        if not all(math.isfinite(v) for v in values):
            raise ParticleFormatError(
                f"{source}, línea {line_number}: hay un valor no finito (nan o inf)"
            )
        if values[6] <= 0.0:
            raise ParticleFormatError(
                f"{source}, línea {line_number}: la masa debe ser > 0 y es {values[6]}"
            )
        rows.append(values)

    if not rows:
        raise ParticleFormatError(f"{source}: no contiene partículas")

    data = np.array(rows, dtype=np.float64)
    pos = data[:, 0:3].copy()
    vel = data[:, 3:6].copy()
    mass = data[:, 6].copy()
    return pos, vel, mass


def read_particles(path):
    """Lee un archivo de partículas y devuelve (pos, vel, mass)."""
    with open(path, "r", encoding="utf-8") as f:
        return parse_particles(f, source=str(path))


def write_particles(path, pos, vel, mass):
    """Escribe las partículas en el formato de entrada.

    Usa %.17g, que basta para que un float64 se lea de vuelta sin pérdida.
    """
    data = np.column_stack([pos, vel, mass])
    np.savetxt(path, data, fmt="%.17g", delimiter=" ")


def write_vectors(path, vectors):
    """Escribe un vector 3D por partícula (por ejemplo, las aceleraciones: ax ay az)."""
    np.savetxt(path, np.asarray(vectors, dtype=np.float64), fmt="%.17g", delimiter=" ")


def read_vectors(path):
    """Lee un archivo escrito con write_vectors y devuelve un arreglo (N, 3)."""
    return np.loadtxt(path, dtype=np.float64, ndmin=2)
