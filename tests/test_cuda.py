"""Pruebas de la versión CUDA contra las referencias de Python (SPEC.md §6).

Necesitan una GPU NVIDIA y el ejecutable `bin/bh_cuda` (`make cuda`, en
Colab). Si no existe, se omiten: en el portátil sin GPU todas salen como
"skipped". El notebook cuda/barnes_hut_cuda.ipynb las ejecuta en Colab.

El recorrido usa float (D9), así que el criterio de T3/T5 es el de CUDA en la
SPEC: error relativo < 1e-5 frente a la referencia en double.

    python -m unittest tests.test_cuda -v
"""

import os
import shlex
import subprocess
import unittest

import numpy as np

from python_mp.bh_serial import accelerations as bh_accelerations
from python_mp.leapfrog import run_leapfrog
from python_mp.sim_serial import make_accel
from tools.compare_forces import relative_errors
from tools.direct_sum import accelerations as direct_accelerations
from tools.gen_concentrated import generate_concentrated
from tools.gen_uniform import generate_uniform
from tools.particles_io import read_particles, read_vectors, write_particles

EPS = 0.01
DT = 1e-3
FLOAT_TOL = 1e-5  # SPEC.md §6, T5 para CUDA (float)
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BINARY = os.path.join(REPO_ROOT, "bin", "bh_cuda")
WORK = "out/test_cuda"
TIMEOUT = 300


def command():
    if os.environ.get("BH_CUDA_CMD"):
        return shlex.split(os.environ["BH_CUDA_CMD"])
    return ["./bin/bh_cuda"]


@unittest.skipUnless(os.path.exists(BINARY), "falta bin/bh_cuda: compilar con `make cuda` en una máquina con GPU")
class TestCuda(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.makedirs(os.path.join(REPO_ROOT, WORK), exist_ok=True)

    def run_cuda(self, *args, check=True):
        result = subprocess.run(command() + list(args), cwd=REPO_ROOT, capture_output=True, timeout=TIMEOUT)
        if check:
            self.assertEqual(result.returncode, 0, result.stderr.decode("utf-8", "replace"))
        return result

    def write_input(self, name, pos, mass, vel=None):
        path = f"{WORK}/{name}.txt"
        vel = np.zeros_like(pos) if vel is None else vel
        write_particles(os.path.join(REPO_ROOT, path), pos, vel, mass)
        return path

    def cuda_acc(self, inp, theta, tag, *extra):
        prefix = f"{WORK}/{tag}"
        self.run_cuda("--input", inp, "--steps", "0", "--theta", str(theta), "--eps", str(EPS),
                      "--energy-every", "0", "--dump-acc", "--out", prefix, *extra)
        return os.path.join(REPO_ROOT, prefix + "_acc.txt")

    def test_T5_frente_a_python_serial(self):
        pos, _, mass = generate_uniform(2000)
        inp = self.write_input("u2000", pos, mass)
        ref, _ = bh_accelerations(pos, mass, EPS, 0.5)
        for strategy in ("warp", "thread"):
            with self.subTest(strategy=strategy):
                acc = read_vectors(self.cuda_acc(inp, 0.5, f"t5_{strategy}", "--strategy", strategy))
                self.assertLess(relative_errors(acc, ref).max(), FLOAT_TOL)

    def test_T3_theta_cero_igual_a_la_directa(self):
        pos, _, mass = generate_uniform(500)
        inp = self.write_input("u500", pos, mass)
        ref = direct_accelerations(pos, mass, EPS)
        acc = read_vectors(self.cuda_acc(inp, 0.0, "t3"))
        self.assertLess(relative_errors(acc, ref).max(), FLOAT_TOL)

    def test_estrategias_y_bloques_dan_el_mismo_resultado(self):
        # Cada partícula hace las mismas interacciones en el mismo orden con
        # cualquier reparto: el archivo de aceleraciones debe ser idéntico.
        pos, _, mass = generate_uniform(20000)
        inp = self.write_input("u20000", pos, mass)
        outputs = set()
        for strategy in ("warp", "thread"):
            for block in ("32", "128", "256"):
                for assign in ("morton", "input"):
                    path = self.cuda_acc(inp, 0.5, f"same_{strategy}_{block}_{assign}", "--strategy", strategy,
                                         "--block", block, "--assign", assign)
                    with open(path, encoding="utf-8") as f:
                        outputs.add(f.read())
        self.assertEqual(len(outputs), 1)

    def test_T8_concentrada_y_duplicadas(self):
        pos, _, mass = generate_concentrated(3000, seed=1)
        pos[:50] = pos[0]  # además, 50 partículas en el mismo punto (hoja de profundidad máxima)
        inp = self.write_input("conc3000", pos, mass)
        ref_bh, _ = bh_accelerations(pos, mass, EPS, 0.5)
        self.assertLess(relative_errors(read_vectors(self.cuda_acc(inp, 0.5, "t8")), ref_bh).max(), FLOAT_TOL)
        ref_dir = direct_accelerations(pos, mass, EPS)
        self.assertLess(relative_errors(read_vectors(self.cuda_acc(inp, 0.0, "t8d")), ref_dir).max(), FLOAT_TOL)

    def test_pocas_particulas(self):
        # N = 1 (la raíz es una hoja) y N = 33 (un warp incompleto).
        for n in (1, 2, 33):
            with self.subTest(n=n):
                pos, _, mass = generate_uniform(n)
                inp = self.write_input(f"u{n}", pos, mass)
                acc = read_vectors(self.cuda_acc(inp, 0.5, f"small{n}"))
                if n == 1:
                    np.testing.assert_array_equal(acc, np.zeros((1, 3)))
                else:
                    ref, _ = bh_accelerations(pos, mass, EPS, 0.5)
                    self.assertLess(relative_errors(acc, ref).max(), FLOAT_TOL)

    def test_leapfrog_y_energia_como_python(self):
        pos, vel, mass = generate_uniform(300)
        inp = self.write_input("u300", pos, mass, vel)
        prefix = f"{WORK}/sim300"
        self.run_cuda("--input", inp, "--steps", "20", "--energy-every", "5", "--out", prefix)

        expected = run_leapfrog(pos, vel, mass, make_accel(mass, EPS, 0.5), DT, 20, EPS, energy_every=5)
        final_pos, final_vel, final_mass = read_particles(os.path.join(REPO_ROOT, prefix + "_final.txt"))
        # Orden original del archivo y masas intactas.
        np.testing.assert_array_equal(final_mass, mass)
        # Las fuerzas en float se integran en double: diferencias del orden de 1e-5 relativo.
        np.testing.assert_allclose(final_vel, expected.vel, rtol=0, atol=1e-5 * np.abs(expected.vel).max())
        np.testing.assert_allclose(final_pos, expected.pos, rtol=0, atol=1e-8)

        rows = np.loadtxt(os.path.join(REPO_ROOT, prefix + "_energy.csv"), delimiter=",", skiprows=1, ndmin=2)
        self.assertEqual(list(rows[:, 0].astype(int)), [r["step"] for r in expected.energy])
        np.testing.assert_allclose(rows[:, 4], [r["E"] for r in expected.energy], rtol=1e-6)

    def test_csv_de_tiempos(self):
        pos, _, mass = generate_uniform(1000)
        inp = self.write_input("u1000", pos, mass)
        prefix = f"{WORK}/timing"
        self.run_cuda("--input", inp, "--steps", "3", "--energy-every", "0", "--out", prefix, "--rep", "2")
        with open(os.path.join(REPO_ROOT, prefix + "_timing.csv"), encoding="utf-8") as f:
            lines = f.read().splitlines()
        self.assertEqual(lines[0], "version,variant,machine,N,theta,eps,dt,workers,rep,phase,seconds_total,steps")
        phases = [line.split(",")[9] for line in lines[1:]]
        self.assertEqual(phases, ["bbox", "sort", "build", "com", "force", "integrate", "total"])
        rows = [line.split(",") for line in lines[1:]]
        self.assertTrue(all(r[0] == "cuda" and r[1] == "warp-b128" and r[8] == "2" for r in rows))
        total = float(rows[-1][10])
        self.assertAlmostEqual(sum(float(r[10]) for r in rows[:-1]), total, delta=1e-5)

    def test_error_de_lectura(self):
        path = os.path.join(REPO_ROOT, WORK, "malo.txt")
        with open(path, "w", encoding="utf-8") as f:
            f.write("0 0 0 0 0 0 1\n0 0 0 0 0 0 -1\n")
        result = self.run_cuda("--input", f"{WORK}/malo.txt", "--out", f"{WORK}/malo", check=False)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("línea 2", result.stderr.decode("utf-8", "replace"))


if __name__ == "__main__":
    unittest.main()
