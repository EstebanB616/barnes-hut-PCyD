"""Pruebas de la versión C con OpenMP contra las referencias de Python (SPEC.md §6).

Necesitan el ejecutable `bin/bh_omp` (se compila en WSL con `make c`). Si no
existe, se omiten. En Windows el ejecutable se lanza con `wsl`; las rutas son
relativas a la raíz del repo, que WSL ve en /mnt/c/... con el mismo
directorio actual. Se puede cambiar el comando con la variable de entorno
BH_OMP_CMD (por ejemplo, "wsl -d Ubuntu -- ./bin/bh_omp").

Desde la raíz del repo:

    py -m unittest -v
"""

import os
import shlex
import shutil
import subprocess
import unittest

import numpy as np

from python_mp.bh_serial import accelerations as bh_accelerations
from python_mp.leapfrog import run_leapfrog
from python_mp.sim_serial import make_accel
from tools.compare_forces import relative_errors
from tools.direct_sum import accelerations as direct_accelerations
from tools.gen_uniform import generate_uniform
from tools.particles_io import read_particles, read_vectors, write_particles

EPS = 0.01
DT = 1e-3
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BINARY = os.path.join(REPO_ROOT, "bin", "bh_omp")
WORK = "out/test_c_openmp"  # relativa a la raíz: sirve igual en Windows y en WSL


def command():
    if os.environ.get("BH_OMP_CMD"):
        return shlex.split(os.environ["BH_OMP_CMD"])
    if os.name == "nt":
        return ["wsl", "--", "./bin/bh_omp"]
    return ["./bin/bh_omp"]


def available():
    return os.path.exists(BINARY) and (os.name != "nt" or shutil.which("wsl"))


def concentrated(n, seed=0):
    rng = np.random.default_rng(seed)
    n_dense = int(0.95 * n)
    dense = 0.5 + 1e-3 * (rng.random((n_dense, 3)) - 0.5)
    return np.vstack([dense, rng.random((n - n_dense, 3))]), np.full(n, 1.0 / n)


@unittest.skipUnless(available(), "falta bin/bh_omp: compilar en WSL con `make c`")
class TestCOpenMP(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.makedirs(os.path.join(REPO_ROOT, WORK), exist_ok=True)

    def run_c(self, *args, check=True):
        result = subprocess.run(command() + list(args), cwd=REPO_ROOT, capture_output=True)
        if check:
            self.assertEqual(result.returncode, 0, result.stderr.decode("utf-8", "replace"))
        return result

    def write_input(self, name, pos, mass, vel=None):
        path = f"{WORK}/{name}.txt"
        vel = np.zeros_like(pos) if vel is None else vel
        write_particles(os.path.join(REPO_ROOT, path), pos, vel, mass)
        return path

    def c_acc(self, inp, theta, workers=1, schedule="costzones", tag="acc"):
        prefix = f"{WORK}/{tag}"
        self.run_c("--input", inp, "--steps", "0", "--theta", str(theta), "--eps", str(EPS),
                   "--workers", str(workers), "--schedule", schedule, "--energy-every", "0",
                   "--dump-acc", "--out", prefix)
        return os.path.join(REPO_ROOT, prefix + "_acc.txt")

    def test_T5_igual_que_python_serial(self):
        pos, _, mass = generate_uniform(2000)
        inp = self.write_input("u2000", pos, mass)
        ref, _ = bh_accelerations(pos, mass, EPS, 0.5)
        acc = read_vectors(self.c_acc(inp, 0.5, workers=4))
        self.assertLess(relative_errors(acc, ref).max(), 1e-10)

    def test_T3_theta_cero_igual_a_la_directa(self):
        pos, _, mass = generate_uniform(500)
        inp = self.write_input("u500", pos, mass)
        ref = direct_accelerations(pos, mass, EPS)
        acc = read_vectors(self.c_acc(inp, 0.0, workers=4))
        self.assertLess(relative_errors(acc, ref).max(), 1e-10)

    def test_T7_mismo_resultado_con_cualquier_numero_de_hilos(self):
        # Mismo árbol y mismo recorrido por partícula: el texto debe ser idéntico.
        # N = 20000 supera los cortes de tareas (2048 en el árbol, 4096 en el
        # ordenamiento), así que de verdad se construye y ordena en paralelo.
        pos, _, mass = generate_uniform(20000)
        inp = self.write_input("u20000", pos, mass)
        outputs = set()
        for workers in (1, 2, 4, 8):
            for schedule in ("costzones", "dynamic", "static"):
                path = self.c_acc(inp, 0.5, workers, schedule, tag=f"t7_{workers}_{schedule}")
                with open(path, encoding="utf-8") as f:
                    outputs.add(f.read())
        self.assertEqual(len(outputs), 1)

    def test_T8_distribucion_concentrada_y_duplicadas(self):
        pos, mass = concentrated(400)
        pos[:5] = pos[0]  # además, 5 partículas exactamente en el mismo punto
        inp = self.write_input("conc400", pos, mass)
        ref = direct_accelerations(pos, mass, EPS)
        acc = read_vectors(self.c_acc(inp, 0.0, workers=4))
        self.assertLess(relative_errors(acc, ref).max(), 1e-10)
        approx = read_vectors(self.c_acc(inp, 0.5, workers=4))
        py_bh, _ = bh_accelerations(pos, mass, EPS, 0.5)
        self.assertLess(relative_errors(approx, py_bh).max(), 1e-10)

    def test_leapfrog_y_energia_como_python(self):
        pos, vel, mass = generate_uniform(300)
        inp = self.write_input("u300", pos, mass, vel)
        prefix = f"{WORK}/sim300"
        self.run_c("--input", inp, "--steps", "20", "--workers", "4", "--energy-every", "5",
                   "--out", prefix)

        expected = run_leapfrog(pos, vel, mass, make_accel(mass, EPS, 0.5), DT, 20, EPS, energy_every=5)
        final_pos, final_vel, _ = read_particles(os.path.join(REPO_ROOT, prefix + "_final.txt"))
        np.testing.assert_allclose(final_pos, expected.pos, rtol=0, atol=1e-12)
        np.testing.assert_allclose(final_vel, expected.vel, rtol=1e-9, atol=1e-12)

        rows = np.loadtxt(os.path.join(REPO_ROOT, prefix + "_energy.csv"), delimiter=",", skiprows=1, ndmin=2)
        self.assertEqual(list(rows[:, 0].astype(int)), [r["step"] for r in expected.energy])
        np.testing.assert_allclose(rows[:, 4], [r["E"] for r in expected.energy], rtol=1e-12)

    def test_csv_de_tiempos(self):
        pos, _, mass = generate_uniform(200)
        inp = self.write_input("u200", pos, mass)
        prefix = f"{WORK}/timing200"
        self.run_c("--input", inp, "--steps", "2", "--workers", "2", "--energy-every", "0", "--out", prefix)
        with open(os.path.join(REPO_ROOT, prefix + "_timing.csv"), encoding="utf-8") as f:
            lines = f.read().splitlines()
        self.assertEqual(lines[0], "version,variant,machine,N,theta,eps,dt,workers,rep,phase,seconds_total,steps")
        self.assertEqual([l.split(",")[9] for l in lines[1:]],
                         ["bbox", "sort", "build", "force", "integrate", "total"])

    def test_lector_tolerante_y_errores(self):
        path = os.path.join(REPO_ROOT, WORK, "comas.txt")
        with open(path, "w", encoding="utf-8") as f:
            f.write("# comentario\nx,y,z,vx,vy,vz,m\n0,0,0,0,0,0,0.5\n0.3, 0, 0, 0, 0, 0, 0.5\n")
        acc = read_vectors(self.c_acc(f"{WORK}/comas.txt", 0.5, tag="comas"))
        expected = 0.5 * 0.3 / (0.3**2 + EPS**2) ** 1.5
        np.testing.assert_allclose(acc[0], [expected, 0, 0], rtol=1e-14)

        bad = os.path.join(REPO_ROOT, WORK, "malo.txt")
        with open(bad, "w", encoding="utf-8") as f:
            f.write("0 0 0 0 0 0 1\n0 0 0 0 0 0 0\n")
        result = self.run_c("--input", f"{WORK}/malo.txt", "--steps", "0", "--out", f"{WORK}/malo", check=False)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("línea 2", result.stderr.decode("utf-8", "replace"))


if __name__ == "__main__":
    unittest.main()
