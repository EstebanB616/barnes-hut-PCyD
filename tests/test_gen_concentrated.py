"""Generador de la distribución concentrada (SPEC.md §7)."""

import unittest

import numpy as np

from tools.gen_concentrated import generate_concentrated


class TestGenConcentrated(unittest.TestCase):
    def test_reproducible_con_semilla_por_defecto(self):
        a = generate_concentrated(1000)
        b = generate_concentrated(1000, seed=1000)
        for x, y in zip(a, b):
            np.testing.assert_array_equal(x, y)

    def test_fraccion_en_el_cumulo(self):
        pos, vel, mass = generate_concentrated(2000)
        inside = np.all(np.abs(pos - 0.5) <= 0.05, axis=1)
        self.assertGreaterEqual(inside.sum(), 1900)  # 95 % (más algunas uniformes que caen dentro)
        self.assertTrue(np.all((pos >= 0) & (pos < 1)))
        np.testing.assert_array_equal(vel, 0.0)
        self.assertAlmostEqual(mass.sum(), 1.0, places=12)

    def test_centro(self):
        pos, _, _ = generate_concentrated(2000, center=(0.8, 0.8, 0.8))
        inside = np.all(np.abs(pos - 0.8) <= 0.05, axis=1)
        self.assertGreaterEqual(inside.sum(), 1900)
        # Mismo resultado que antes con el centro por defecto
        np.testing.assert_array_equal(generate_concentrated(500)[0],
                                      generate_concentrated(500, center=(0.5, 0.5, 0.5))[0])

    def test_parametros_invalidos(self):
        with self.assertRaises(ValueError):
            generate_concentrated(0)
        with self.assertRaises(ValueError):
            generate_concentrated(10, fraction=1.5)


if __name__ == "__main__":
    unittest.main()
