"""Pruebas de la versión MPI contra las referencias de Python (SPEC.md §6).

Necesitan `bin/bh_mpi` (se compila en WSL con `make mpi`, con OpenMPI
instalado). Si no existe, se omiten. En Windows se lanza con
`wsl -- mpirun ...`; las rutas son relativas a la raíz del repo. El comando
base se puede cambiar con la variable de entorno BH_MPI_CMD
(por ejemplo, "wsl -d Ubuntu -- mpirun --oversubscribe").

Cada corrida tiene un tiempo límite: si un rank se bloquea, la prueba falla
en vez de colgarse.

Desde la raíz del repo:

    py -m unittest -v tests.test_c_mpi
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
from tools.gen_concentrated import generate_concentrated
from tools.gen_uniform import generate_uniform
from tools.particles_io import read_particles, read_vectors, write_particles

EPS = 0.01
DT = 1e-3
TIMEOUT = 300  # segundos por corrida
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BINARY = os.path.join(REPO_ROOT, "bin", "bh_mpi")
WORK = "out/test_c_mpi"


def mpirun():
    if os.environ.get("BH_MPI_CMD"):
        return shlex.split(os.environ["BH_MPI_CMD"])
    base = ["mpirun", "--oversubscribe"]
    return (["wsl", "--"] + base) if os.name == "nt" else base


def available():
    return os.path.exists(BINARY) and (os.name != "nt" or shutil.which("wsl"))


@unittest.skipUnless(available(), "falta bin/bh_mpi: compilar en WSL con `make mpi`")
class TestCMPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.makedirs(os.path.join(REPO_ROOT, WORK), exist_ok=True)

    def run_mpi(self, procs, *args, check=True):
        cmd = mpirun() + ["-np", str(procs), "./bin/bh_mpi"] + list(args)
        result = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, timeout=TIMEOUT)
        if check:
            self.assertEqual(result.returncode, 0, result.stderr.decode("utf-8", "replace"))
        return result

    def write_input(self, name, pos, mass, vel=None):
        path = f"{WORK}/{name}.txt"
        vel = np.zeros_like(pos) if vel is None else vel
        write_particles(os.path.join(REPO_ROOT, path), pos, vel, mass)
        return path

    def mpi_acc(self, inp, theta, procs, balance="cost", tag="acc"):
        prefix = f"{WORK}/{tag}_{procs}"
        self.run_mpi(procs, "--input", inp, "--steps", "0", "--theta", str(theta), "--eps", str(EPS),
                     "--balance", balance, "--energy-every", "0", "--dump-acc", "--out", prefix)
        return read_vectors(os.path.join(REPO_ROOT, prefix + "_acc.txt"))

    def test_T5_igual_que_python_serial(self):
        pos, _, mass = generate_uniform(2000)
        inp = self.write_input("u2000", pos, mass)
        ref, _ = bh_accelerations(pos, mass, EPS, 0.5)
        for procs in (1, 2, 4, 8):
            with self.subTest(procs=procs):
                acc = self.mpi_acc(inp, 0.5, procs, tag="t5")
                self.assertLess(relative_errors(acc, ref).max(), 1e-10)

    def test_T3_theta_cero_igual_a_la_directa(self):
        pos, _, mass = generate_uniform(500)
        inp = self.write_input("u500", pos, mass)
        ref = direct_accelerations(pos, mass, EPS)
        acc = self.mpi_acc(inp, 0.0, 3, tag="t3")
        self.assertLess(relative_errors(acc, ref).max(), 1e-10)

    def test_T7_mismo_resultado_con_cualquier_numero_de_procesos(self):
        pos, _, mass = generate_uniform(20000)
        inp = self.write_input("u20000", pos, mass)
        base = self.mpi_acc(inp, 0.5, 1, tag="t7")
        for procs in (2, 4, 8):
            for balance in ("cost", "count"):
                with self.subTest(procs=procs, balance=balance):
                    acc = self.mpi_acc(inp, 0.5, procs, balance, tag=f"t7_{balance}")
                    self.assertLess(relative_errors(acc, base).max(), 1e-10)

    def test_T8_concentrada_y_duplicadas(self):
        pos, _, mass = generate_concentrated(3000, seed=1)
        pos[:50] = pos[0]  # además, 50 partículas en el mismo punto
        inp = self.write_input("conc3000", pos, mass)
        ref_bh, _ = bh_accelerations(pos, mass, EPS, 0.5)
        ref_dir = direct_accelerations(pos, mass, EPS)
        for procs in (2, 4, 8):
            with self.subTest(procs=procs):
                self.assertLess(relative_errors(self.mpi_acc(inp, 0.5, procs, tag="t8"), ref_bh).max(), 1e-10)
                self.assertLess(relative_errors(self.mpi_acc(inp, 0.0, procs, tag="t8d"), ref_dir).max(), 1e-10)

    def test_mas_procesos_que_particulas(self):
        # Quedan ranks sin partículas: deben participar en las colectivas sin bloquearse.
        pos, _, mass = generate_uniform(5)
        inp = self.write_input("u5", pos, mass)
        ref_bh, _ = bh_accelerations(pos, mass, EPS, 0.5)
        self.assertLess(relative_errors(self.mpi_acc(inp, 0.5, 8, tag="u5"), ref_bh).max(), 1e-10)
        ref_dir = direct_accelerations(pos, mass, EPS)
        self.assertLess(relative_errors(self.mpi_acc(inp, 0.0, 8, tag="u5d"), ref_dir).max(), 1e-10)

    def test_leapfrog_y_energia_como_python(self):
        pos, vel, mass = generate_uniform(300)
        inp = self.write_input("u300", pos, mass, vel)
        prefix = f"{WORK}/sim300"
        self.run_mpi(4, "--input", inp, "--steps", "20", "--energy-every", "5", "--out", prefix)

        expected = run_leapfrog(pos, vel, mass, make_accel(mass, EPS, 0.5), DT, 20, EPS, energy_every=5)
        final_pos, final_vel, final_mass = read_particles(os.path.join(REPO_ROOT, prefix + "_final.txt"))
        np.testing.assert_allclose(final_pos, expected.pos, rtol=0, atol=1e-12)
        np.testing.assert_allclose(final_vel, expected.vel, rtol=1e-9, atol=1e-12)
        np.testing.assert_array_equal(final_mass, mass)

        rows = np.loadtxt(os.path.join(REPO_ROOT, prefix + "_energy.csv"), delimiter=",", skiprows=1, ndmin=2)
        self.assertEqual(list(rows[:, 0].astype(int)), [r["step"] for r in expected.energy])
        np.testing.assert_allclose(rows[:, 4], [r["E"] for r in expected.energy], rtol=1e-12)

    def test_csv_de_tiempos(self):
        pos, _, mass = generate_uniform(200)
        inp = self.write_input("u200", pos, mass)
        prefix = f"{WORK}/timing200"
        self.run_mpi(2, "--input", inp, "--steps", "2", "--energy-every", "0", "--out", prefix)
        with open(os.path.join(REPO_ROOT, prefix + "_timing.csv"), encoding="utf-8") as f:
            lines = f.read().splitlines()
        self.assertEqual(lines[0], "version,variant,machine,N,theta,eps,dt,workers,rep,phase,seconds_total,steps")
        self.assertEqual([l.split(",")[9] for l in lines[1:]],
                         ["bbox", "sort", "comm", "build", "force", "integrate", "total"])
        self.assertTrue(all(l.split(",")[7] == "2" for l in lines[1:]))

    def test_error_de_lectura_termina_sin_bloquearse(self):
        bad = os.path.join(REPO_ROOT, WORK, "malo.txt")
        with open(bad, "w", encoding="utf-8") as f:
            f.write("0 0 0 0 0 0 1\n0 0 0 0 0 0 0\n")
        result = self.run_mpi(4, "--input", f"{WORK}/malo.txt", "--steps", "0", "--out", f"{WORK}/malo",
                              check=False)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("línea 2", result.stderr.decode("utf-8", "replace"))


if __name__ == "__main__":
    unittest.main()
