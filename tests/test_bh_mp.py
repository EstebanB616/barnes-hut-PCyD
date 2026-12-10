"""Pruebas de la versión con multiprocessing (T5 y T7 de SPEC.md §6, N pequeño).

La versión paralela ejecuta el mismo recorrido que la serial sobre el mismo
árbol, así que sus aceleraciones deben ser idénticas bit a bit, no solo
parecidas. Desde la raíz del repo:

    python -m unittest -v
"""

import os
import subprocess
import sys
import tempfile
import unittest
from multiprocessing import shared_memory

import numpy as np

from python_mp.bh_mp import STRATEGIES, ParallelForces, split_by_cost
from python_mp.bh_serial import accelerations as serial_accelerations
from python_mp.leapfrog import run_leapfrog
from python_mp.sim_serial import make_accel
from tools.compare_forces import relative_errors
from tools.direct_sum import accelerations as direct_accelerations
from tools.gen_uniform import generate_uniform
from tools.particles_io import read_particles, write_particles

EPS = 0.01
THETA = 0.5
DT = 1e-3
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class TestSplitByCost(unittest.TestCase):
    def assert_partition(self, chunks, n):
        joined = np.concatenate(chunks)
        np.testing.assert_array_equal(joined, np.arange(n))

    def test_costos_iguales_reparte_por_bloques(self):
        chunks = split_by_cost(np.ones(10), 3)
        self.assert_partition(chunks, 10)
        self.assertEqual([len(c) for c in chunks], [4, 3, 3])

    def test_costos_desiguales_igualan_el_costo(self):
        # La primera mitad cuesta 9 veces más: el primer trozo debe tener menos partículas.
        costs = np.array([9.0] * 50 + [1.0] * 50)
        chunks = split_by_cost(costs, 2)
        self.assert_partition(chunks, 100)
        totals = [costs[c].sum() for c in chunks]
        self.assertLess(abs(totals[0] - totals[1]) / sum(totals), 0.1)
        self.assertLess(len(chunks[0]), len(chunks[1]))

    def test_mas_trozos_que_particulas(self):
        chunks = split_by_cost(np.ones(3), 5)
        self.assert_partition(chunks, 3)
        self.assertEqual(len(chunks), 5)


class TestParallelForces(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pos, _, cls.mass = generate_uniform(300)
        cls.serial, cls.serial_inter = serial_accelerations(cls.pos, cls.mass, EPS, THETA)

    def test_T5_T7_identico_al_serial(self):
        # Todas las estrategias y números de workers dan exactamente lo mismo.
        for strategy in STRATEGIES:
            for workers in (1, 3):
                with self.subTest(strategy=strategy, workers=workers):
                    with ParallelForces(self.mass, EPS, THETA, workers, strategy) as forces:
                        first = forces(self.pos)
                        second = forces(self.pos)  # ya con reparto por costo
                        np.testing.assert_array_equal(first, self.serial)
                        np.testing.assert_array_equal(second, self.serial)
                        np.testing.assert_array_equal(forces.last_interactions, self.serial_inter)

    def test_T3_theta_cero_igual_a_la_directa(self):
        ref = direct_accelerations(self.pos, self.mass, EPS)
        with ParallelForces(self.mass, EPS, 0.0, workers=2, strategy="shared") as forces:
            acc = forces(self.pos)
        self.assertLess(relative_errors(acc, ref).max(), 1e-10)

    def test_arbol_que_crece_entre_pasos(self):
        # Segundo paso con parejas casi coincidentes: el árbol tiene muchos más
        # nodos y la memoria compartida debe agrandarse sin romper el resultado.
        rng = np.random.default_rng(1)
        n = len(self.mass)
        half = rng.random((n // 2, 3))
        clustered = np.vstack([half, half + 1e-9])
        expected, _ = serial_accelerations(clustered, self.mass, EPS, THETA)

        with ParallelForces(self.mass, EPS, THETA, workers=2, strategy="shared") as forces:
            forces(self.pos)
            capacity_before = forces._tree.capacity
            acc = forces(clustered)
            self.assertGreater(forces._tree.capacity, capacity_before)
        np.testing.assert_array_equal(acc, expected)

    def test_libera_la_memoria_compartida(self):
        forces = ParallelForces(self.mass, EPS, THETA, workers=1, strategy="shared")
        forces(self.pos)
        names = [forces._pos_block.name, forces._mass_block.name,
                 forces._tree.perm_block.name] + [b.name for b in forces._tree.blocks]
        forces.close()
        for name in names:
            with self.assertRaises(FileNotFoundError, msg=name):
                shared_memory.SharedMemory(name=name)

    def test_parametros_invalidos(self):
        with self.assertRaises(ValueError):
            ParallelForces(self.mass, EPS, THETA, workers=1, strategy="otra")
        with self.assertRaises(ValueError):
            ParallelForces(self.mass, EPS, THETA, workers=0)
        with self.assertRaises(ValueError):
            ParallelForces(self.mass, EPS, -1.0)


class TestSimulacionParalela(unittest.TestCase):
    def test_leapfrog_identico_al_serial(self):
        # Mismo integrador y mismas fuerzas: la trayectoria y la energía coinciden exactamente.
        pos, vel, mass = generate_uniform(100)
        serial = run_leapfrog(pos, vel, mass, make_accel(mass, EPS, THETA), DT, 20, EPS, energy_every=5)
        with ParallelForces(mass, EPS, THETA, workers=2, strategy="shared") as forces:
            parallel = run_leapfrog(pos, vel, mass, forces, DT, 20, EPS, energy_every=5)

        np.testing.assert_array_equal(parallel.pos, serial.pos)
        np.testing.assert_array_equal(parallel.vel, serial.vel)
        self.assertEqual([r["E"] for r in parallel.energy], [r["E"] for r in serial.energy])

    def test_comando_sim_mp(self):
        pos, vel, mass = generate_uniform(40)
        with tempfile.TemporaryDirectory() as tmp:
            inp = os.path.join(tmp, "in.txt")
            write_particles(inp, pos, vel, mass)
            prefix = os.path.join(tmp, "res", "run")
            result = subprocess.run(
                [sys.executable, "-m", "python_mp.sim_mp", "--input", inp, "--steps", "3",
                 "--workers", "2", "--strategy", "rebuild", "--out", prefix],
                cwd=REPO_ROOT, capture_output=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr.decode("utf-8", "replace"))
            final_pos, _, _ = read_particles(prefix + "_final.txt")
            self.assertTrue(os.path.exists(prefix + "_energy.csv"))

        expected = run_leapfrog(pos, vel, mass, make_accel(mass, EPS, THETA), DT, 3, EPS, energy_every=0)
        np.testing.assert_array_equal(final_pos, expected.pos)



def read_timing(path):
    """Filas del CSV de tiempos como dicts, comprobando la cabecera común."""
    import csv
    with open(path, newline="", encoding="utf-8") as f:
        header = f.readline().strip()
        rows = list(csv.DictReader(f, fieldnames=header.split(",")))
    return header, rows


class TestCsvDeTiempos(unittest.TestCase):
    """SPEC.md §8: mismo CSV que C, MPI y CUDA."""

    HEADER = "version,variant,machine,N,theta,eps,dt,workers,rep,phase,seconds_total,steps"

    def run_module(self, module, *extra):
        pos, vel, mass = generate_uniform(60)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        inp = os.path.join(tmp.name, "in.txt")
        write_particles(inp, pos, vel, mass)
        prefix = os.path.join(tmp.name, "run")
        result = subprocess.run(
            [sys.executable, "-m", module, "--input", inp, "--steps", "4", "--energy-every", "0",
             "--machine", "prueba", "--rep", "2", "--out", prefix, *extra],
            cwd=REPO_ROOT, capture_output=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr.decode("utf-8", "replace"))
        return read_timing(prefix + "_timing.csv")

    def check_rows(self, rows, version, variant, workers, phases):
        self.assertEqual([r["phase"] for r in rows], phases + ["total"])
        for r in rows:
            self.assertEqual((r["version"], r["variant"], r["machine"]), (version, variant, "prueba"))
            self.assertEqual((r["N"], r["theta"], r["eps"], r["dt"]), ("60", "0.5", "0.01", "0.001"))
            self.assertEqual((r["workers"], r["rep"], r["steps"]), (str(workers), "2", "4"))
            self.assertGreaterEqual(float(r["seconds_total"]), 0.0)
        seconds = [float(r["seconds_total"]) for r in rows]
        self.assertAlmostEqual(sum(seconds[:-1]), seconds[-1], delta=1e-5)

    def test_sim_mp(self):
        for strategy in ("shared", "rebuild"):
            with self.subTest(strategy=strategy):
                header, rows = self.run_module("python_mp.sim_mp", "--workers", "2", "--strategy", strategy)
                self.assertEqual(header, self.HEADER)
                self.check_rows(rows, "python_mp", strategy, 2, ["build", "comm", "force", "integrate"])

    def test_sim_serial(self):
        header, rows = self.run_module("python_mp.sim_serial")
        self.assertEqual(header, self.HEADER)
        self.check_rows(rows, "python_serial", "bh", 1, ["build", "force", "integrate"])

    def test_sim_serial_directa(self):
        _, rows = self.run_module("python_mp.sim_serial", "--direct")
        self.check_rows(rows, "python_serial", "direct", 1, ["force", "integrate"])


if __name__ == "__main__":
    unittest.main()
