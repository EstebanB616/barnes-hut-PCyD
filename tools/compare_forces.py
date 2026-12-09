"""Comparación de aceleraciones contra una referencia (SPEC.md §6, T3–T5).

Error relativo por partícula:
    error_i = |a_i − a_ref_i| / |a_ref_i|

Se resume con la mediana, el percentil 99 y el máximo.

Uso (dos archivos ax ay az con el mismo orden de partículas):
    python -m tools.compare_forces --test data/bh_acc.txt --ref data/direct_acc.txt
"""

import argparse

import numpy as np

from tools.particles_io import read_vectors


def relative_errors(acc, ref):
    """Error relativo por partícula. Devuelve un arreglo (N,)."""
    acc = np.asarray(acc, dtype=np.float64)
    ref = np.asarray(ref, dtype=np.float64)
    if acc.shape != ref.shape:
        raise ValueError(f"formas distintas: {acc.shape} y {ref.shape}")

    ref_norm = np.linalg.norm(ref, axis=1)
    if np.any(ref_norm == 0.0):
        raise ValueError("hay aceleraciones de referencia nulas; el error relativo no está definido")
    return np.linalg.norm(acc - ref, axis=1) / ref_norm


def error_summary(acc, ref):
    """Diccionario con la mediana, el percentil 99 y el máximo del error relativo."""
    err = relative_errors(acc, ref)
    return {
        "median": float(np.median(err)),
        "p99": float(np.percentile(err, 99)),
        "max": float(err.max()),
    }


def main():
    parser = argparse.ArgumentParser(description="Error relativo de aceleraciones frente a una referencia.")
    parser.add_argument("--test", required=True, help="aceleraciones a evaluar (ax ay az)")
    parser.add_argument("--ref", required=True, help="aceleraciones de referencia (ax ay az)")
    args = parser.parse_args()

    s = error_summary(read_vectors(args.test), read_vectors(args.ref))
    print(f"mediana {s['median']:.3e}   p99 {s['p99']:.3e}   max {s['max']:.3e}")


if __name__ == "__main__":
    main()
