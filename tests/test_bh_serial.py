"""Pruebas de Barnes–Hut serial: octree, recorrido y comparación con la suma directa.

Cubren T3, T4 y T8 de SPEC.md §6 en tamaño pequeño. Desde la raíz del repo:

    python -m unittest -v
"""

import unittest

import numpy as np

from python_mp.bh_serial import accelerations as bh_accelerations
from python_mp.octree import MAX_DEPTH, build_octree
from tools.compare_forces import error_summary, relative_errors
from tools.direct_sum import accelerations as direct_accelerations
from tools.gen_uniform import generate_uniform

EPS = 0.01


def concentrated(n, seed=0):
    """95 % de las partículas en un cubo de lado 1e-3 y el resto uniforme (caso T8)."""
    rng = np.random.default_rng(seed)
    n_dense = int(0.95 * n)
    dense = 0.5 + 1e-3 * (rng.random((n_dense, 3)) - 0.5)
    sparse = rng.random((n - n_dense, 3))
    pos = np.vstack([dense, sparse])
    mass = np.full(n, 1.0 / n)
    return pos, mass


class TestOctree(unittest.TestCase):
    def setUp(self):
        self.pos, _, self.mass = generate_uniform(300)
        self.tree = build_octree(self.pos, self.mass)

    def test_order_es_permutacion_y_rank_su_inversa(self):
        t = self.tree
        np.testing.assert_array_equal(np.sort(t.order), np.arange(300))
        np.testing.assert_array_equal(t.order[t.rank], np.arange(300))

    def test_masa_y_centro_de_masa_de_la_raiz(self):
        t = self.tree
        self.assertAlmostEqual(t.mass[0], self.mass.sum(), places=14)
        expected_com = (self.mass[:, None] * self.pos).sum(axis=0) / self.mass.sum()
        np.testing.assert_allclose(t.com[0], expected_com, rtol=1e-14)

    def test_invariantes_de_cada_nodo(self):
        t = self.tree
        for node in range(t.n_nodes):
            members = t.order[t.start[node]:t.end[node]]

            # Las partículas del nodo están dentro de su cubo.
            half = 0.5 * t.size[node]
            rel = self.pos[members] - t.center[node]
            self.assertTrue(np.all(rel >= -half - 1e-15), f"nodo {node}")
            self.assertTrue(np.all(rel < half + 1e-15), f"nodo {node}")

            if t.is_leaf(node):
                self.assertTrue(len(members) == 1 or t.depth[node] == MAX_DEPTH)
                continue

            # Los hijos parten el rango del padre en trozos contiguos.
            children = list(t.children(node))
            self.assertEqual(t.start[children[0]], t.start[node])
            self.assertEqual(t.end[children[-1]], t.end[node])
            for a, b in zip(children, children[1:]):
                self.assertEqual(t.end[a], t.start[b])

            # Lado, profundidad y masa son coherentes con el padre.
            for child in children:
                self.assertEqual(t.size[child], 0.5 * t.size[node])
                self.assertEqual(t.depth[child], t.depth[node] + 1)
            self.assertAlmostEqual(t.mass[children].sum(), t.mass[node], places=14)

    def test_construccion_determinista(self):
        other = build_octree(self.pos, self.mass)
        np.testing.assert_array_equal(self.tree.order, other.order)
        np.testing.assert_array_equal(self.tree.com, other.com)

    def test_particulas_coincidentes_terminan_en_hoja_multiple(self):
        pos = np.vstack([np.full((5, 3), 0.25), generate_uniform(20)[0]])
        mass = np.full(25, 1.0 / 25)
        tree = build_octree(pos, mass)
        leaves = [k for k in range(tree.n_nodes) if tree.is_leaf(k)]
        sizes = [tree.end[k] - tree.start[k] for k in leaves]
        self.assertEqual(max(sizes), 5)
        self.assertEqual(tree.depth.max(), MAX_DEPTH)

    def test_todas_las_particulas_en_el_mismo_punto(self):
        pos = np.full((4, 3), 0.7)
        tree = build_octree(pos, np.full(4, 0.25))
        self.assertGreater(tree.size[0], 0.0)


class TestBarnesHutVsDirect(unittest.TestCase):
    def test_T3_theta_cero_igual_a_la_directa(self):
        pos, _, mass = generate_uniform(400)
        ref = direct_accelerations(pos, mass, EPS)
        acc, interactions = bh_accelerations(pos, mass, EPS, theta=0.0)
        self.assertLess(relative_errors(acc, ref).max(), 1e-10)
        # Con θ = 0 cada partícula interactúa con todas las demás.
        self.assertTrue(np.all(interactions == 399))

    def test_T4_error_crece_con_theta_y_costo_baja(self):
        pos, _, mass = generate_uniform(500)
        ref = direct_accelerations(pos, mass, EPS)
        tree = build_octree(pos, mass)

        medians, costs = [], []
        for theta in (0.3, 0.5, 0.7, 1.0):
            acc, interactions = bh_accelerations(pos, mass, EPS, theta, tree=tree)
            medians.append(error_summary(acc, ref)["median"])
            costs.append(interactions.mean())

        self.assertEqual(medians, sorted(medians))
        self.assertEqual(costs, sorted(costs, reverse=True))
        # θ = 0.5: mediana medida ≈ 4e-3 con N = 500 (umbral de SPEC D11 por fijar).
        self.assertLess(medians[1], 1e-2)

    def test_dos_cuerpos(self):
        pos = np.array([[0.0, 0.0, 0.0], [0.3, 0.0, 0.0]])
        mass = np.array([0.5, 0.5])
        ref = direct_accelerations(pos, mass, EPS)
        for theta in (0.0, 0.5, 1.0):
            acc, _ = bh_accelerations(pos, mass, EPS, theta)
            np.testing.assert_allclose(acc, ref, rtol=1e-14)

    def test_una_particula(self):
        acc, interactions = bh_accelerations(np.array([[0.1, 0.2, 0.3]]), np.array([1.0]), EPS, 0.5)
        np.testing.assert_array_equal(acc, [[0.0, 0.0, 0.0]])
        self.assertEqual(interactions[0], 0)

    def test_celda_propia_no_se_aproxima(self):
        # Dos partículas iguales en esquinas opuestas: con θ = 1.5 la raíz
        # cumple s/d < θ para cada una (s = 1, d = √3/2). Si se aceptara, la
        # partícula se atraería hacia un centro de masa que la incluye a ella.
        pos = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])
        mass = np.array([0.5, 0.5])
        ref = direct_accelerations(pos, mass, EPS)

        acc, _ = bh_accelerations(pos, mass, EPS, theta=1.5)
        np.testing.assert_allclose(acc, ref, rtol=1e-14)

        wrong, _ = bh_accelerations(pos, mass, EPS, theta=1.5, open_own_cell=False)
        self.assertGreater(relative_errors(wrong, ref).min(), 1.0)

    def test_T8_distribucion_concentrada(self):
        pos, mass = concentrated(400)
        ref = direct_accelerations(pos, mass, EPS)

        exact, _ = bh_accelerations(pos, mass, EPS, theta=0.0)
        self.assertLess(relative_errors(exact, ref).max(), 1e-10)

        approx, _ = bh_accelerations(pos, mass, EPS, theta=0.5)
        self.assertLess(error_summary(approx, ref)["median"], 1e-2)

    def test_T8_particulas_duplicadas(self):
        pos = np.vstack([np.full((5, 3), 0.25), generate_uniform(50)[0]])
        mass = np.full(55, 1.0 / 55)
        ref = direct_accelerations(pos, mass, EPS)
        acc, _ = bh_accelerations(pos, mass, EPS, theta=0.0)
        self.assertTrue(np.all(np.isfinite(acc)))
        self.assertLess(relative_errors(acc, ref).max(), 1e-10)

    def test_resultado_en_orden_original(self):
        # Si la salida quedara en el orden del árbol, permutar la entrada
        # no permutaría la salida de la misma forma.
        pos, _, mass = generate_uniform(100)
        perm = np.random.default_rng(5).permutation(100)
        acc, _ = bh_accelerations(pos, mass, EPS, 0.5)
        acc_perm, _ = bh_accelerations(pos[perm], mass[perm], EPS, 0.5)
        np.testing.assert_allclose(acc_perm, acc[perm], rtol=1e-12)

    def test_theta_negativo(self):
        pos, _, mass = generate_uniform(10)
        with self.assertRaises(ValueError):
            bh_accelerations(pos, mass, EPS, theta=-0.1)


class TestCompareForces(unittest.TestCase):
    def test_resumen(self):
        ref = np.array([[1.0, 0, 0], [0, 2.0, 0], [0, 0, 4.0]])
        acc = ref * np.array([[1.1], [1.0], [0.5]])
        s = error_summary(acc, ref)
        self.assertAlmostEqual(s["median"], 0.1)
        self.assertAlmostEqual(s["max"], 0.5)

    def test_referencia_nula(self):
        with self.assertRaises(ValueError):
            relative_errors(np.zeros((1, 3)), np.zeros((1, 3)))


if __name__ == "__main__":
    unittest.main()
