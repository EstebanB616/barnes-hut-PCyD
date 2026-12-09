"""Pruebas del integrador leapfrog KDK (SPEC.md §5) y de la energía (T6 de §6).

Desde la raíz del repo:

    python -m unittest -v
"""

import math
import os
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from python_mp.leapfrog import relative_energy_drift, run_leapfrog, write_energy_csv
from python_mp.sim_serial import make_accel
from tools.gen_uniform import generate_uniform

# Parámetros por defecto de SPEC.md §2. Las pruebas que usan otros lo indican.
DT = 1e-3
STEPS = 100
EPS = 0.01
THETA = 0.5

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def harmonic(pos):
    """a(x) = −x: oscilador armónico, con solución conocida para probar el orden."""
    return -pos


class TestOrdenKDK(unittest.TestCase):
    def test_un_paso_a_mano(self):
        # x0 = 1, v0 = 0.5, a(x) = −x, dt = 0.1 (dt elegido para que los números sean simples).
        # a0 = −1
        # v½ = 0.5 + (−1)(0.05)       = 0.45
        # x1 = 1 + 0.45 · 0.1          = 1.045
        # a1 = −1.045
        # v1 = 0.45 + (−1.045)(0.05)   = 0.39775
        pos = np.array([[1.0, 0.0, 0.0]])
        vel = np.array([[0.5, 0.0, 0.0]])
        r = run_leapfrog(pos, vel, np.ones(1), harmonic, dt=0.1, steps=1, eps=EPS, energy_every=0)
        self.assertAlmostEqual(r.pos[0, 0], 1.045, places=15)
        self.assertAlmostEqual(r.vel[0, 0], 0.39775, places=15)

    def test_fuerza_evaluada_en_las_posiciones_correctas(self):
        # A(x) debe llamarse con x_0, x_1, ..., x_steps: steps + 1 veces.
        calls = []

        def recording(pos):
            calls.append(pos[0, 0])
            return harmonic(pos)

        pos = np.array([[1.0, 0.0, 0.0]])
        vel = np.array([[0.5, 0.0, 0.0]])
        r = run_leapfrog(pos, vel, np.ones(1), recording, dt=0.1, steps=3, eps=EPS, energy_every=0)
        self.assertEqual(r.force_evaluations, 4)
        self.assertEqual(len(calls), 4)
        self.assertEqual(calls[0], 1.0)
        self.assertAlmostEqual(calls[1], 1.045, places=15)

    def test_reversible_en_el_tiempo(self):
        # KDK es simétrico: n pasos, invertir v, n pasos -> vuelve al inicio.
        pos, _, mass = generate_uniform(30)
        vel = np.zeros_like(pos)
        accel = make_accel(mass, EPS, THETA, direct=True)

        fwd = run_leapfrog(pos, vel, mass, accel, DT, 50, EPS, energy_every=0)
        back = run_leapfrog(fwd.pos, -fwd.vel, mass, accel, DT, 50, EPS, energy_every=0)
        np.testing.assert_allclose(back.pos, pos, rtol=0, atol=1e-12)
        np.testing.assert_allclose(back.vel, -vel, rtol=0, atol=1e-10)

    def test_no_modifica_las_entradas(self):
        pos, vel, mass = generate_uniform(10)
        pos_copy, vel_copy = pos.copy(), vel.copy()
        run_leapfrog(pos, vel, mass, make_accel(mass, EPS, THETA), DT, 5, EPS, energy_every=0)
        np.testing.assert_array_equal(pos, pos_copy)
        np.testing.assert_array_equal(vel, vel_copy)

    def test_parametros_invalidos(self):
        pos, vel, mass = generate_uniform(5)
        with self.assertRaises(ValueError):
            run_leapfrog(pos, vel, mass, harmonic, dt=0.0, steps=1, eps=EPS)
        with self.assertRaises(ValueError):
            run_leapfrog(pos, vel, mass, harmonic, dt=DT, steps=-1, eps=EPS)


class TestEnergia(unittest.TestCase):
    def test_pasos_registrados(self):
        pos, vel, mass = generate_uniform(5)
        r = run_leapfrog(pos, vel, mass, harmonic, DT, steps=25, eps=EPS, energy_every=10)
        self.assertEqual([row["step"] for row in r.energy], [0, 10, 20, 25])
        self.assertAlmostEqual(r.energy[-1]["t"], 25 * DT)

    def test_orbita_circular_de_dos_cuerpos(self):
        # Dos masas de ½ a distancia r en órbita circular con suavizado:
        # a = m·r/(r²+ε²)^{3/2}, cada una a r/2 del centro, v = sqrt(a·r/2).
        # Se integra un periodo completo con dt = 1e-3 (el de la SPEC).
        r_sep, m = 0.2, 0.5
        a = m * r_sep / (r_sep**2 + EPS**2) ** 1.5
        v = math.sqrt(a * r_sep / 2)
        period = 2 * math.pi * (r_sep / 2) / v
        steps = int(round(period / DT))

        pos = np.array([[-r_sep / 2, 0, 0], [r_sep / 2, 0, 0]])
        vel = np.array([[0, -v, 0], [0, v, 0]])
        mass = np.array([m, m])
        for direct in (True, False):
            with self.subTest(direct=direct):
                r = run_leapfrog(pos, vel, mass, make_accel(mass, EPS, THETA, direct),
                                 DT, steps, EPS, energy_every=1)
                self.assertLess(relative_energy_drift(r.energy), 1e-6)
                # Tras un periodo vuelve cerca del inicio (el error es de fase).
                self.assertLess(np.abs(r.pos - pos).max(), 1e-3)

    def test_T6_barnes_hut_frente_a_la_directa(self):
        # Parámetros de la SPEC: dt = 1e-3, 100 pasos, ε = 0.01, θ = 0.5. N = 100.
        pos, vel, mass = generate_uniform(100)
        direct = run_leapfrog(pos, vel, mass, make_accel(mass, EPS, THETA, direct=True),
                              DT, STEPS, EPS, energy_every=10)
        bh = run_leapfrog(pos, vel, mass, make_accel(mass, EPS, THETA),
                          DT, STEPS, EPS, energy_every=10)

        # Tolerancia propuesta en SPEC §6 (D11, por acordar): 1e-3.
        self.assertLess(relative_energy_drift(direct.energy), 1e-3)
        self.assertLess(relative_energy_drift(bh.energy), 1e-3)

        # La energía de Barnes–Hut sigue a la de la directa en cada instante.
        e0 = abs(direct.energy[0]["E"])
        for row_bh, row_dir in zip(bh.energy, direct.energy):
            self.assertEqual(row_bh["step"], row_dir["step"])
            self.assertLess(abs(row_bh["E"] - row_dir["E"]) / e0, 1e-3)

        # Y las posiciones finales casi coinciden.
        self.assertLess(np.abs(bh.pos - direct.pos).max(), 1e-3)

    def test_csv_de_energia(self):
        pos, vel, mass = generate_uniform(5)
        r = run_leapfrog(pos, vel, mass, harmonic, DT, steps=3, eps=EPS, energy_every=1)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "e.csv")
            write_energy_csv(path, r.energy)
            with open(path, encoding="utf-8") as f:
                lines = f.read().splitlines()
        self.assertEqual(lines[0], "step,t,K,U,E,px,py,pz")
        self.assertEqual(len(lines), 1 + 4)
        self.assertEqual(float(lines[1].split(",")[4]), r.energy[0]["E"])


class TestComandoSimulacion(unittest.TestCase):
    def test_salidas_del_comando(self):
        from tools.particles_io import read_particles, write_particles

        pos, vel, mass = generate_uniform(20)
        with tempfile.TemporaryDirectory() as tmp:
            inp = os.path.join(tmp, "in.txt")
            write_particles(inp, pos, vel, mass)
            prefix = os.path.join(tmp, "res", "run")
            result = subprocess.run(
                [sys.executable, "-m", "python_mp.sim_serial", "--input", inp,
                 "--steps", "5", "--dump-acc", "--out", prefix],
                cwd=REPO_ROOT, capture_output=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr.decode("utf-8", "replace"))
            for suffix in ("_final.txt", "_energy.csv", "_acc.txt"):
                self.assertTrue(os.path.exists(prefix + suffix), suffix)
            _, _, mass_out = read_particles(prefix + "_final.txt")
            np.testing.assert_array_equal(mass_out, mass)


if __name__ == "__main__":
    unittest.main()
