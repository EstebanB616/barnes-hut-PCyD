"""Los comandos deben funcionar en la consola de Windows.

Si la salida va a un archivo o a una tubería, Windows usa la codificación cp1252,
que no tiene letras griegas (ε, θ, Σ). Un texto de ayuda con esos caracteres
hace que `--help` termine con UnicodeEncodeError. Esta prueba lo evita.
"""

import os
import subprocess
import sys
import unittest

COMMANDS = [
    "tools.gen_uniform",
    "tools.gen_concentrated",
    "tools.summarize_timing",
    "tools.direct_sum",
    "tools.compare_forces",
    "tools.theta_sweep",
    "python_mp.bh_serial",
    "python_mp.sim_serial",
    "python_mp.sim_mp",
    "python_mp.bench_strategies",
]

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class TestHelpEnConsolaWindows(unittest.TestCase):
    def test_help_con_cp1252(self):
        env = dict(os.environ, PYTHONIOENCODING="cp1252")
        for module in COMMANDS:
            with self.subTest(module=module):
                result = subprocess.run(
                    [sys.executable, "-m", module, "--help"],
                    cwd=REPO_ROOT, env=env, capture_output=True,
                )
                self.assertEqual(result.returncode, 0, result.stderr.decode("cp1252", "replace"))


if __name__ == "__main__":
    unittest.main()
