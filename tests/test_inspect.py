"""Descripción de una distribución antes de la demo (tools/inspect_particles.py)."""

import unittest

import numpy as np

from tools.gen_concentrated import generate_concentrated
from tools.gen_uniform import generate_uniform
from tools.inspect_particles import describe


class TestInspect(unittest.TestCase):
    def test_uniforme_frente_a_concentrada(self):
        u = describe(*generate_uniform(20000))
        c = describe(*generate_concentrated(20000))
        key = "celda mas llena (rejilla 16^3)"
        self.assertLess(u[key], 0.002)            # ~1/4096 por celda
        self.assertGreater(c[key], 0.05)          # el cúmulo ocupa unas pocas celdas
        self.assertLess(c["dt sugerido (t_ff / 50)"], u["dt sugerido (t_ff / 50)"])
        self.assertEqual(u["posiciones repetidas"], 0)
        self.assertAlmostEqual(u["masa total"], 1.0, places=12)

    def test_posiciones_repetidas(self):
        pos, vel, mass = generate_uniform(100)
        pos[:10] = pos[0]
        self.assertEqual(describe(pos, vel, mass)["posiciones repetidas"], 9)


if __name__ == "__main__":
    unittest.main()
