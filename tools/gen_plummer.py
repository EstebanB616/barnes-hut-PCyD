"""Esfera de Plummer y dos esferas en colisión, adversarias para la demo (SPEC.md §7).

Esfera de Plummer de masa total M y radio de escala a:
- Densidad ρ(r) ∝ (1 + r²/a²)^(-5/2): un núcleo denso y una cola larga.
- Radio por la inversa de la masa acumulada, M(<r)/M = r³ / (r² + a²)^(3/2):
  r = a / sqrt(u^(-2/3) − 1) con u uniforme. Se descartan los radios > r_max
  (por defecto 10a), para que unas pocas partículas lejanas no agranden el
  cubo raíz.
- Velocidades de equilibrio con G = 1 (método de Aarseth, Hénon y Wielen 1974):
  la rapidez es q · v_esc(r), con v_esc = sqrt(2GM) (r² + a²)^(-1/4) y q
  muestreada por rechazo de g(q) = q² (1 − q²)^(7/2). Con `cold=True`, v = 0
  y la esfera colapsa.
- Masas iguales; con varias esferas, la masa total del archivo es 1.

Dos cúmulos en colisión: dos esferas de N/2 partículas y radio a, centradas en
0.5 ± separación/2 en x y desplazadas ± parámetro de impacto/2 en y, que se
acercan con velocidad ± v_rel/2 en x. Con los valores por defecto (a = 0.05,
separación 0.4, v_rel = 4) los núcleos se cruzan hacia t = 0.1, es decir, dentro
de 100 pasos con dt = 1e-3.

Semilla fija: por convenio, semilla = N si no se indica otra.

Uso:
    python -m tools.gen_plummer --n 50000 --out data/plummer_50000.txt
    python -m tools.gen_plummer --n 50000 --collision --out data/collision_50000.txt
"""

import argparse

import numpy as np

from tools.particles_io import write_particles


def _plummer(rng, n, mass_total, a, r_max, cold):
    """n partículas de una esfera de Plummer centrada en el origen, en reposo."""
    radii = np.empty(0)
    while radii.size < n:  # muestreo por rechazo de los radios > r_max
        u = rng.random(2 * (n - radii.size) + 16)
        u = u[u > 0]
        r = a / np.sqrt(u ** (-2.0 / 3.0) - 1.0)
        radii = np.concatenate([radii, r[r <= r_max]])
    r = radii[:n]

    def directions(k):
        z = rng.uniform(-1.0, 1.0, k)
        phi = rng.uniform(0.0, 2.0 * np.pi, k)
        s = np.sqrt(1.0 - z * z)
        return np.column_stack([s * np.cos(phi), s * np.sin(phi), z])

    pos = r[:, None] * directions(n)
    if cold:
        return pos, np.zeros((n, 3))

    q = np.empty(0)
    while q.size < n:  # g(q) = q² (1 − q²)^(7/2) <= 0.1 en [0, 1]
        x = rng.random(2 * (n - q.size) + 16)
        y = 0.1 * rng.random(x.size)
        q = np.concatenate([q, x[y < x * x * (1.0 - x * x) ** 3.5]])
    v_esc = np.sqrt(2.0 * mass_total) * (r * r + a * a) ** -0.25
    vel = (q[:n] * v_esc)[:, None] * directions(n)
    return pos, vel


def generate_plummer(n, seed=None, a=0.1, r_max_factor=10.0, cold=False, center=(0.5, 0.5, 0.5)):
    """Devuelve (pos, vel, mass) de una esfera de Plummer de masa 1."""
    if n < 1:
        raise ValueError(f"n debe ser >= 1 y es {n}")
    if a <= 0 or r_max_factor <= 0:
        raise ValueError("a y r_max_factor deben ser > 0")
    if seed is None:
        seed = n
    rng = np.random.default_rng(seed)
    pos, vel = _plummer(rng, n, 1.0, a, r_max_factor * a, cold)
    pos += np.asarray(center)
    vel -= vel.mean(axis=0)  # momento total nulo
    return pos, vel, np.full(n, 1.0 / n)


def generate_collision(n, seed=None, a=0.05, separation=0.4, impact=0.05, v_rel=4.0,
                       r_max_factor=10.0, cold=False):
    """Devuelve (pos, vel, mass) de dos esferas de Plummer de masa 1/2 que se acercan en x."""
    if n < 2:
        raise ValueError(f"n debe ser >= 2 y es {n}")
    if a <= 0 or r_max_factor <= 0 or separation < 0:
        raise ValueError("a y r_max_factor deben ser > 0 y separation >= 0")
    if seed is None:
        seed = n
    rng = np.random.default_rng(seed)
    n1 = n // 2
    parts = []
    for k, sign in ((n1, -1.0), (n - n1, 1.0)):
        pos, vel = _plummer(rng, k, 0.5, a, r_max_factor * a, cold)
        vel -= vel.mean(axis=0)
        pos += np.array([0.5 + sign * separation / 2, 0.5 + sign * impact / 2, 0.5])
        vel += np.array([-sign * v_rel / 2, 0.0, 0.0])
        parts.append((pos, vel))
    pos = np.vstack([p for p, _ in parts])
    vel = np.vstack([v for _, v in parts])
    vel -= vel.mean(axis=0)  # con N impar las esferas no tienen la misma masa
    return pos, vel, np.full(n, 1.0 / n)


def main():
    parser = argparse.ArgumentParser(description="Esfera de Plummer o dos esferas en colision.")
    parser.add_argument("--n", type=int, required=True, help="numero de particulas")
    parser.add_argument("--seed", type=int, default=None, help="semilla (por defecto, N)")
    parser.add_argument("--collision", action="store_true", help="dos esferas de N/2 en colision")
    parser.add_argument("--a", type=float, default=None,
                        help="radio de escala (0.1 una esfera; 0.05 cada esfera en colision)")
    parser.add_argument("--rmax", type=float, default=10.0, help="radio maximo, en unidades de a (10)")
    parser.add_argument("--cold", action="store_true", help="velocidades internas nulas (colapso)")
    parser.add_argument("--separation", type=float, default=0.4, help="distancia entre centros (0.4)")
    parser.add_argument("--impact", type=float, default=0.05, help="parametro de impacto en y (0.05)")
    parser.add_argument("--vrel", type=float, default=4.0, help="velocidad relativa en x (4)")
    parser.add_argument("--out", required=True, help="archivo de salida")
    args = parser.parse_args()

    if args.collision:
        a = 0.05 if args.a is None else args.a
        pos, vel, mass = generate_collision(args.n, args.seed, a, args.separation, args.impact,
                                            args.vrel, args.rmax, args.cold)
        what = f"dos esferas de Plummer (a = {a}) a {args.separation}, v_rel = {args.vrel}"
    else:
        a = 0.1 if args.a is None else args.a
        pos, vel, mass = generate_plummer(args.n, args.seed, a, args.rmax, args.cold)
        what = f"esfera de Plummer (a = {a})"
    write_particles(args.out, pos, vel, mass)
    seed = args.n if args.seed is None else args.seed
    print(f"{args.n} particulas (semilla {seed}, {what}{', en reposo' if args.cold else ''}) "
          f"escritas en {args.out}")


if __name__ == "__main__":
    main()
