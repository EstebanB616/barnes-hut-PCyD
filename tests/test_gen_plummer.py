"""Generadores de Plummer y de dos cúmulos en colisión (SPEC.md §7)."""

import unittest

import numpy as np

from tools.direct_sum import kinetic_energy, potential_energy
from tools.gen_plummer import generate_collision, generate_plummer


class TestGenPlummer(unittest.TestCase):
    def test_reproducible_con_semilla_por_defecto(self):
        for gen in (generate_plummer, generate_collision):
            a = gen(1000)
            b = gen(1000, seed=1000)
            for x, y in zip(a, b):
                np.testing.assert_array_equal(x, y)

    def test_forma_masa_y_momento(self):
        for gen in (generate_plummer, generate_collision):
            pos, vel, mass = gen(1001)
            self.assertEqual(pos.shape, (1001, 3))
            self.assertEqual(vel.shape, (1001, 3))
            self.assertAlmostEqual(mass.sum(), 1.0, places=12)
            np.testing.assert_allclose((mass[:, None] * vel).sum(axis=0), 0.0, atol=1e-12)

    def test_plummer_radios_y_equilibrio(self):
        a = 0.1
        pos, vel, mass = generate_plummer(5000, a=a)
        r = np.linalg.norm(pos - 0.5, axis=1)
        self.assertLessEqual(r.max(), 10 * a)
        # Radio de media masa de Plummer: a / sqrt(2^(2/3) - 1) ≈ 1.305 a
        self.assertAlmostEqual(np.median(r) / a, 1.305, delta=0.08)
        # Equilibrio virial: 2K / |U| ≈ 1 (el suavizado y el corte en 10a lo mueven un poco)
        k = kinetic_energy(vel, mass)
        u = potential_energy(pos, mass, eps=1e-4)
        self.assertAlmostEqual(2 * k / abs(u), 1.0, delta=0.1)

    def test_plummer_en_reposo(self):
        _, vel, _ = generate_plummer(500, cold=True)
        np.testing.assert_array_equal(vel, 0.0)

    def test_colision_centros_y_velocidades(self):
        pos, vel, mass = generate_collision(4000)
        left, right = pos[:2000], pos[2000:]
        np.testing.assert_allclose(np.median(left, axis=0), [0.3, 0.475, 0.5], atol=0.01)
        np.testing.assert_allclose(np.median(right, axis=0), [0.7, 0.525, 0.5], atol=0.01)
        np.testing.assert_allclose(vel[:2000].mean(axis=0), [2.0, 0.0, 0.0], atol=1e-12)
        np.testing.assert_allclose(vel[2000:].mean(axis=0), [-2.0, 0.0, 0.0], atol=1e-12)

    def test_parametros_invalidos(self):
        with self.assertRaises(ValueError):
            generate_plummer(0)
        with self.assertRaises(ValueError):
            generate_plummer(10, a=0)
        with self.assertRaises(ValueError):
            generate_collision(1)


if __name__ == "__main__":
    unittest.main()
