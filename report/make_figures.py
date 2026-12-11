"""Gráficas y números del informe a partir de bench/results/.

Uso (desde la raíz del repo):
    py report/make_figures.py

Escribe report/figs/escalado.pdf y report/figs/fases.pdf, e imprime las tablas
(speedup, eficiencia, Karp–Flatt y fracción de cada fase) que se copian en
report/main.tex. Usa la mediana de las repeticiones, como tools/summarize_timing.py.
"""

import csv
import glob
import os
import statistics
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "bench", "results")
FIGS = os.path.join(ROOT, "report", "figs")

# Desglose por fase de CUDA: sesión guardada en cuda/barnes_hut_cuda.ipynb (commit d6473a1),
# Tesla T4, uniforme, θ = 0.5, warp, bloque 128, 100 pasos, mediana de 3. Segundos.
CUDA = {  # N: (ordenamiento, construcción, recorrido, integración)
    20000: (0.01917, 0.01322, 0.09647, 0.001705),
    50000: (0.0407, 0.01917, 0.1879, 0.003457),
    100000: (0.0507, 0.02976, 0.362, 0.008425),
    200000: (0.0788, 0.05173, 0.7267, 0.01689),
}

COLORS = {20000: "#4C72B0", 50000: "#DD8452", 100000: "#55A868", 200000: "#C44E52"}


def load(pattern):
    """{(N, workers): {fase: mediana}} y el número de pasos."""
    runs = defaultdict(lambda: defaultdict(list))
    steps = None
    for path in glob.glob(os.path.join(RESULTS, pattern)):
        with open(path, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                runs[(int(r["N"]), int(r["workers"]))][r["phase"]].append(float(r["seconds_total"]))
                steps = int(r["steps"])
    med = {k: {ph: statistics.median(v) for ph, v in d.items()} for k, d in runs.items()}
    return med, steps


def series(med, n):
    ws = sorted(w for (nn, w) in med if nn == n)
    t1 = med[(n, 1)]["total"]
    return ws, [t1 / med[(n, w)]["total"] for w in ws]


def karp_flatt(s, p):
    return (1 / s - 1 / p) / (1 - 1 / p)


def main():
    os.makedirs(FIGS, exist_ok=True)
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "legend.fontsize": 7,
                         "pdf.fonttype": 42, "figure.dpi": 150})
    versions = [("Python (multiprocessing)", "py_uniform_*.csv"),
                ("C/OpenMP", "omp_uniform_*.csv"),
                ("MPI", "mpi_uniform_*.csv")]
    data = {name: load(pat) for name, pat in versions}

    # --- Figura 1: speedup
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.35), sharey=True)
    for ax, (name, _) in zip(axes, versions):
        med, steps = data[name]
        for n in sorted({nn for (nn, _) in med}):
            ws, sp = series(med, n)
            ax.plot(ws, sp, "o-", ms=3, lw=1.2, color=COLORS[n], label=f"N = {n // 1000}k")
        ax.plot([1, 16], [1, 16], ":", color="gray", lw=0.8, label="ideal")
        ax.axvline(4, color="gray", lw=0.5, ls="--")
        ax.axvline(8, color="gray", lw=0.5, ls="--")
        ax.text(4.2, 5.6, "4 P", fontsize=6, color="gray")
        ax.text(8.2, 5.6, "8 físicos", fontsize=6, color="gray")
        if name != "Python (multiprocessing)":
            ax.text(12.2, 5.6, "12 lóg.", fontsize=6, color="gray")
            ax.axvline(12, color="gray", lw=0.5, ls="--")
        ax.set_title(f"{name}, {steps} pasos")
        ax.set_xlabel("procesos / hilos")
        ax.set_xticks([1, 2, 4, 8, 12, 16])
        ax.set_xlim(0.5, 16.5)
        ax.set_ylim(0, 6)
        ax.grid(alpha=0.3, lw=0.4)
    axes[0].set_ylabel("speedup (frente a 1 worker)")
    axes[2].legend(loc="lower right", frameon=False)
    fig.tight_layout(pad=0.4)
    fig.savefig(os.path.join(FIGS, "escalado.pdf"))

    # --- Figura 2: fases. (a) OpenMP y MPI con N = 200000, ms por paso; (b) CUDA por N
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.3), gridspec_kw={"width_ratios": [1.6, 1]})
    phase_colors = {"ordenamiento": "#8172B3", "construcción": "#937860", "comunicación": "#DA8BC3",
                    "recorrido": "#4C72B0", "integración": "#CCB974"}
    ws = [1, 2, 4, 8, 12, 16]
    x, labels = [], []
    stacks = defaultdict(list)
    for i, (name, short) in enumerate([("C/OpenMP", "OMP"), ("MPI", "MPI")]):
        med, steps = data[name]
        for j, w in enumerate(ws):
            d = med[(200000, w)]
            x.append(i * (len(ws) + 1) + j)
            labels.append(str(w))
            stacks["ordenamiento"].append(1e3 * (d["bbox"] + d["sort"]) / steps)
            stacks["construcción"].append(1e3 * d["build"] / steps)
            stacks["comunicación"].append(1e3 * d.get("comm", 0.0) / steps)
            stacks["recorrido"].append(1e3 * d["force"] / steps)
            stacks["integración"].append(1e3 * d["integrate"] / steps)
    bottom = [0.0] * len(x)
    for ph in ["ordenamiento", "construcción", "comunicación", "recorrido", "integración"]:
        ax1.bar(x, stacks[ph], bottom=bottom, color=phase_colors[ph], width=0.8, label=ph)
        bottom = [b + v for b, v in zip(bottom, stacks[ph])]
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_xlabel("C/OpenMP (hilos)                         MPI (procesos)")
    ax1.set_ylabel("ms por paso")
    ax1.set_title("CPU, N = 200 000, por fase")
    ax1.legend(frameon=False, ncol=2)
    ax1.grid(axis="y", alpha=0.3, lw=0.4)

    ns = sorted(CUDA)
    bottom = [0.0] * len(ns)
    names = ["ordenamiento", "construcción", "recorrido", "integración"]
    for k, ph in enumerate(names):
        vals = [1e3 * CUDA[n][k] / 100 for n in ns]
        ax2.bar(range(len(ns)), vals, bottom=bottom, color=phase_colors[ph], width=0.7, label=ph)
        bottom = [b + v for b, v in zip(bottom, vals)]
    ax2.set_xticks(range(len(ns)))
    ax2.set_xticklabels([f"{n // 1000}k" for n in ns])
    ax2.set_xlabel("N")
    ax2.set_ylabel("ms por paso")
    ax2.set_title("CUDA, Tesla T4, por fase")
    ax2.grid(axis="y", alpha=0.3, lw=0.4)
    fig.tight_layout(pad=0.4)
    fig.savefig(os.path.join(FIGS, "fases.pdf"))

    # --- Números para las tablas del informe
    for name, _ in versions:
        med, steps = data[name]
        print(f"\n== {name} ({steps} pasos)")
        for n in sorted({nn for (nn, _) in med}):
            ws_, sp = series(med, n)
            t1 = med[(n, 1)]["total"]
            row = [f"{n}: 1w {1e3 * t1 / steps:.0f} ms/paso"]
            for w, s in zip(ws_, sp):
                if w == 1:
                    continue
                kf = karp_flatt(s, w)
                row.append(f"p={w}: S={s:.2f} E={s / w:.2f} e={kf:.2f}")
            print("  " + " | ".join(row))
        n_big = max(nn for (nn, _) in med)
        for w in (1, 8):
            d = med[(n_big, w)]
            tot = d["total"]
            parts = ", ".join(f"{ph} {100 * v / tot:.0f}%" for ph, v in d.items() if ph != "total" and v / tot >= 0.005)
            print(f"  fases N={n_big} p={w}: {parts}")
    print("\nCUDA (ms/paso):", {n: round(10 * sum(v), 2) for n, v in CUDA.items()})
    print("CUDA recorrido %:", {n: round(100 * v[2] / sum(v)) for n, v in CUDA.items()})


if __name__ == "__main__":
    main()
