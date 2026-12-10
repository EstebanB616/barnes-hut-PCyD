"""Batería de mediciones de la versión Python según bench/PROTOCOLO.md.

Mismo orden que bench/run_battery.sh: cada repetición es una pasada completa
por todas las N y todos los workers, para que el calentamiento del portátil
afecte por igual a todos los casos.

Python es unas 15 veces más lento que C con un worker (N = 50000: 15.5 s por
paso), así que por defecto usa 10 pasos y no 100 (D13, pendiente con el
profesor). Las tablas comparan el tiempo por paso, nunca el total.

Uso (desde la raíz del repo):
    py -m bench.run_battery_py --ns 20000 50000 --workers 1 2 4 8 12 16 --reps 3
    py -m bench.run_battery_py --ns 100000 200000 --workers 1 8 --reps 1 --serial

Escribe bench/results/py_<dist>_<fecha>.csv con el formato común (SPEC.md §8).
"""

import argparse
import os
import platform
import subprocess
import sys
import time
from datetime import datetime

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HEADER = "version,variant,machine,N,theta,eps,dt,workers,rep,phase,seconds_total,steps"


def run(module, inp, steps, workers, rep, machine, prefix, extra=()):
    cmd = [sys.executable, "-m", module, "--input", inp, "--steps", str(steps), "--energy-every", "0",
           "--machine", machine, "--rep", str(rep), "--out", prefix, *extra]
    if module == "python_mp.sim_mp":
        cmd += ["--workers", str(workers)]
    result = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"fallo {' '.join(cmd)}\n{result.stderr}")
    with open(prefix + "_timing.csv", encoding="utf-8") as f:
        rows = f.read().splitlines()[1:]
    for suffix in ("_final.txt", "_timing.csv"):
        if os.path.exists(prefix + suffix):
            os.remove(prefix + suffix)
    return rows


def main():
    parser = argparse.ArgumentParser(description="Bateria de mediciones de la version Python.")
    parser.add_argument("--ns", type=int, nargs="+", default=[20000, 50000])
    parser.add_argument("--workers", type=int, nargs="+", default=[1, 2, 4, 8, 12, 16])
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--steps", type=int, default=10, help="pasos por corrida (por defecto 10; ver D13)")
    parser.add_argument("--dist", default="uniform", help="prefijo de data/<dist>_<N>.txt")
    parser.add_argument("--machine", default="i5-13420H-win")
    parser.add_argument("--serial", action="store_true", help="medir tambien python_mp.sim_serial (1 proceso)")
    args = parser.parse_args()

    tag = f"{args.dist}_{datetime.now():%Y%m%d_%H%M}"
    results = os.path.join(REPO, "bench", "results")
    work = os.path.join(REPO, "out", "bench_py")
    os.makedirs(results, exist_ok=True)
    os.makedirs(work, exist_ok=True)
    csv_path = os.path.join(results, f"py_{tag}.csv")

    import numpy
    with open(os.path.join(results, f"env_py_{tag}.txt"), "w", encoding="utf-8") as f:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO,
                                capture_output=True, text=True).stdout.strip()
        f.write(f"fecha: {datetime.now().isoformat(timespec='seconds')}\ncommit: {commit}\n"
                f"maquina: {args.machine}\nparametros: {vars(args)}\n"
                f"python: {sys.version.split()[0]}  numpy: {numpy.__version__}\n"
                f"so: {platform.platform()}  cpu: {platform.processor()}  logicos: {os.cpu_count()}\n")

    cases = []
    for n in args.ns:
        if args.serial:
            cases.append(("python_mp.sim_serial", n, 1))
        cases += [("python_mp.sim_mp", n, w) for w in args.workers]
    total = args.reps * len(cases)

    with open(csv_path, "w", encoding="utf-8", newline="\n") as out:
        out.write(HEADER + "\n")
        start, k = time.time(), 0
        for rep in range(1, args.reps + 1):
            for module, n, w in cases:
                k += 1
                inp = f"data/{args.dist}_{n}.txt"
                name = "serial" if module.endswith("serial") else f"w{w}"
                rows = run(module, inp, args.steps, w, rep, args.machine,
                           os.path.join(work, f"n{n}_{name}_r{rep}"))
                out.write("\n".join(rows) + "\n")
                out.flush()
                tot = float(rows[-1].split(",")[10])
                print(f"[{k:3d}/{total}] {time.time() - start:6.0f}s  N={n:<6} {name:<6} rep {rep}  "
                      f"total {tot:8.2f} s ({1e3 * tot / args.steps:.0f} ms/paso)", flush=True)

    print(f"\nCSV: {csv_path}")
    subprocess.run([sys.executable, os.path.join("tools", "summarize_timing.py"), csv_path], cwd=REPO)


if __name__ == "__main__":
    main()
