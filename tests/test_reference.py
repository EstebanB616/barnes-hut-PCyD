"""Pruebas de referencia: generador, lectura/escritura y suma directa.

Cubren T1 y T2 de SPEC.md §6 y el comportamiento de las herramientas comunes.
Se ejecutan desde la raíz del repositorio con:

    python -m unittest -v
"""

import os
import tempfile
import unittest

import numpy as np

from tools.direct_sum import (
    accelerations,
    kinetic_energy,
    potential_energy,
    potentials,
    total_momentum,
)
from tools.gen_uniform import generate_uniform
from tools.particles_io import (
    ParticleFormatError,
    parse_particles,
    read_particles,
    read_vectors,
    write_particles,
    write_vectors,
)


class TestGenerator(unittest.TestCase):
    def test_misma_semilla_mismo_resultado(self):
        a = generate_uniform(500, seed=42)
        b = generate_uniform(500, seed=42)
        for x, y in zip(a, b):
            np.testing.assert_array_equal(x, y)

    def test_semilla_por_defecto_es_n(self):
        a = generate_uniform(300)
        b = generate_uniform(300, seed=300)
        np.testing.assert_array_equal(a[0], b[0])

    def test_semillas_distintas_dan_posiciones_distintas(self):
        a, _, _ = generate_uniform(300, seed=1)
        b, _, _ = generate_uniform(300, seed=2)
        self.assertFalse(np.array_equal(a, b))

    def test_propiedades_de_la_distribucion(self):
        n = 1000
        pos, vel, mass = generate_uniform(n)
        self.assertEqual(pos.shape, (n, 3))
        self.assertEqual(vel.shape, (n, 3))
        self.assertEqual(mass.shape, (n,))
        self.assertTrue(np.all((pos >= 0.0) & (pos < 1.0)))
        self.assertTrue(np.all(vel == 0.0))
        self.assertTrue(np.all(mass == 1.0 / n))
        self.assertAlmostEqual(mass.sum(), 1.0, places=12)

    def test_n_invalido(self):
        with self.assertRaises(ValueError):
            generate_uniform(0)


class TestParticlesIO(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def path(self, name):
        return os.path.join(self.tmp.name, name)

    def test_ida_y_vuelta_sin_perdida(self):
        pos, vel, mass = generate_uniform(200, seed=3)
        vel = np.random.default_rng(0).normal(size=vel.shape)  # velocidades no nulas
        write_particles(self.path("p.txt"), pos, vel, mass)
        pos2, vel2, mass2 = read_particles(self.path("p.txt"))
        np.testing.assert_array_equal(pos, pos2)
        np.testing.assert_array_equal(vel, vel2)
        np.testing.assert_array_equal(mass, mass2)

    def test_vectores_ida_y_vuelta(self):
        acc = np.random.default_rng(1).normal(size=(50, 3))
        write_vectors(self.path("a.txt"), acc)
        np.testing.assert_array_equal(acc, read_vectors(self.path("a.txt")))

    def test_acepta_comas_comentarios_y_encabezado(self):
        lines = [
            "# comentario",
            "x,y,z,vx,vy,vz,m",
            "",
            "0.1, 0.2, 0.3, 0, 0, 0, 0.5",
            "0.4 0.5 0.6 1 2 3 0.5",
        ]
        pos, vel, mass = parse_particles(lines)
        np.testing.assert_array_equal(pos, [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]])
        np.testing.assert_array_equal(vel, [[0, 0, 0], [1, 2, 3]])
        np.testing.assert_array_equal(mass, [0.5, 0.5])

    def assert_error_en_linea(self, lines, line_number):
        with self.assertRaises(ParticleFormatError) as ctx:
            parse_particles(lines)
        self.assertIn(f"línea {line_number}", str(ctx.exception))

    def test_columnas_incorrectas(self):
        self.assert_error_en_linea(["0 0 0 0 0 0 1", "0 0 0 0 0 1"], 2)

    def test_texto_despues_de_los_datos(self):
        self.assert_error_en_linea(["0 0 0 0 0 0 1", "a b c d e f g"], 2)

    def test_masa_no_positiva(self):
        self.assert_error_en_linea(["0 0 0 0 0 0 0"], 1)

    def test_valor_no_finito(self):
        self.assert_error_en_linea(["0 0 nan 0 0 0 1"], 1)

    def test_archivo_sin_particulas(self):
        with self.assertRaises(ParticleFormatError):
            parse_particles(["# solo comentarios", ""])


class TestDirectSum(unittest.TestCase):
    EPS = 0.01

    def test_T1_dos_cuerpos_analitico(self):
        # m = ½ cada uno a distancia r sobre el eje x.
        r = 0.3
        pos = np.array([[0.0, 0.0, 0.0], [r, 0.0, 0.0]])
        mass = np.array([0.5, 0.5])
        acc = accelerations(pos, mass, self.EPS)

        expected = 0.5 * r / (r * r + self.EPS**2) ** 1.5
        np.testing.assert_allclose(acc[0], [expected, 0.0, 0.0], rtol=1e-14, atol=0.0)
        np.testing.assert_allclose(acc[1], [-expected, 0.0, 0.0], rtol=1e-14, atol=0.0)

    def test_T1_energia_potencial_dos_cuerpos(self):
        r = 0.3
        pos = np.array([[0.0, 0.0, 0.0], [0.0, r, 0.0]])
        mass = np.array([0.5, 0.5])
        expected = -0.5 * 0.5 / np.sqrt(r * r + self.EPS**2)
        self.assertAlmostEqual(potential_energy(pos, mass, self.EPS), expected, places=14)

    def test_T2_tercera_ley(self):
        pos, _, mass = generate_uniform(500)
        acc = accelerations(pos, mass, self.EPS)
        net = np.linalg.norm(np.sum(mass[:, None] * acc, axis=0))
        scale = np.sum(mass * np.linalg.norm(acc, axis=1))
        self.assertLess(net / scale, 1e-12)

    def test_una_particula_no_se_atrae_a_si_misma(self):
        pos = np.array([[0.5, 0.5, 0.5]])
        mass = np.array([1.0])
        np.testing.assert_array_equal(accelerations(pos, mass, self.EPS), [[0.0, 0.0, 0.0]])
        self.assertEqual(potential_energy(pos, mass, self.EPS), 0.0)

    def test_sin_suavizado_no_divide_por_cero_en_la_diagonal(self):
        pos, _, mass = generate_uniform(50)
        acc = accelerations(pos, mass, eps=0.0)
        phi = potentials(pos, mass, eps=0.0)
        self.assertTrue(np.all(np.isfinite(acc)))
        self.assertTrue(np.all(np.isfinite(phi)))

    def test_resultado_independiente_del_tamano_de_bloque(self):
        pos, _, mass = generate_uniform(97)
        reference = accelerations(pos, mass, self.EPS, block_size=97)
        for block in (1, 7, 50):
            np.testing.assert_allclose(
                accelerations(pos, mass, self.EPS, block_size=block),
                reference, rtol=1e-13, atol=0.0,
            )
        np.testing.assert_allclose(
            potentials(pos, mass, self.EPS, block_size=7),
            potentials(pos, mass, self.EPS, block_size=97),
            rtol=1e-13, atol=0.0,
        )

    def test_invariancia_por_traslacion(self):
        pos, _, mass = generate_uniform(100)
        a = accelerations(pos, mass, self.EPS)
        b = accelerations(pos + np.array([3.0, -2.0, 0.5]), mass, self.EPS)
        np.testing.assert_allclose(a, b, rtol=1e-9, atol=1e-9 * np.abs(a).max())

    def test_energia_cinetica_y_momento(self):
        vel = np.array([[1.0, 0.0, 0.0], [0.0, -2.0, 0.0]])
        mass = np.array([2.0, 0.5])
        self.assertEqual(kinetic_energy(vel, mass), 0.5 * (2.0 * 1.0 + 0.5 * 4.0))
        np.testing.assert_array_equal(total_momentum(vel, mass), [2.0, -1.0, 0.0])

    def test_eps_negativo(self):
        with self.assertRaises(ValueError):
            accelerations(np.zeros((2, 3)), np.ones(2), eps=-1.0)


if __name__ == "__main__":
    unittest.main()
