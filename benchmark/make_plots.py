"""
Plots for the ACO vs GA study. Run after aco_vs_ga.py:
    python make_plots.py
Reads ./results/ and writes 300 dpi PNGs to ./results/plots/
Needs numpy and matplotlib.
"""

import csv
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES = "results"
OUT = os.path.join(RES, "plots")
INSTANCES = ["eil51", "berlin52", "st70", "eil76", "kroA100"]
COL = {"ACO": "#d9481f", "GA": "#1f77b4"}
plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False})


def read_csv(path):
    with open(path) as fh:
        return list(csv.DictReader(fh))


def gaps(name):
    rows = read_csv(os.path.join(RES, f"{name}_runs.csv"))
    return {a: np.array([float(r["gap_percent"]) for r in rows if r["algorithm"] == a])
            for a in ("ACO", "GA")}


def convergence(name):
    d = np.load(os.path.join(RES, f"{name}_curves.npz"))
    opt = float(d["optimum"])
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    for alg in ("ACO", "GA"):
        g = 100.0 * (d[alg] - opt) / opt
        it = np.arange(1, g.shape[1] + 1)
        m, s = g.mean(axis=0), g.std(axis=0, ddof=1)
        ax.plot(it, m, color=COL[alg], lw=1.6, label=f"{alg} mean")
        ax.fill_between(it, np.maximum(m - s, 0), m + s, color=COL[alg], alpha=0.2,
                        label=f"{alg} ± 1 std")
    ax.set_yscale("symlog", linthresh=1.0)
    ax.set_xlabel("Iteration (50 tour evaluations each)")
    ax.set_ylabel("Gap to optimum (%)")
    ax.set_title(f"Convergence over 30 runs: {name} (optimum {int(opt)})")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, f"{name}_convergence.png"), dpi=300)
    plt.close(fig)


def boxplots():
    fig, axes = plt.subplots(1, len(INSTANCES), figsize=(13, 3.8))
    for ax, name in zip(axes, INSTANCES):
        g = gaps(name)
        bp = ax.boxplot([g["ACO"], g["GA"]], patch_artist=True, widths=0.55)
        ax.set_xticks([1, 2], ["ACO", "GA"])
        for patch, alg in zip(bp["boxes"], ("ACO", "GA")):
            patch.set_facecolor(COL[alg])
            patch.set_alpha(0.35)
        ax.set_title(name)
        ax.grid(alpha=0.3, axis="y")
    axes[0].set_ylabel("Final gap to optimum (%)")
    fig.suptitle("Final tour quality across 30 independent runs")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "boxplot_all.png"), dpi=300)
    plt.close(fig)


def best_tours(name):
    d = np.load(os.path.join(RES, f"{name}_curves.npz"))
    c = d["coords"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.4))
    for ax, alg in zip(axes, ("ACO", "GA")):
        t = d[f"{alg}_best_tour"]
        closed = np.append(t, t[0])
        L = np.sqrt(np.sum(np.diff(c[closed], axis=0) ** 2, axis=1))
        L = int(np.sum(np.floor(L + 0.5)))
        ax.plot(c[closed, 0], c[closed, 1], "-", color=COL[alg], lw=1.4)
        ax.scatter(c[:, 0], c[:, 1], s=12, color="k", zorder=3)
        ax.set_title(f"{alg} best of 30 runs: length {L}")
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(f"{name}, optimum {int(d['optimum'])}")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, f"{name}_best_tours.png"), dpi=300)
    plt.close(fig)


def scaling():
    rows = read_csv(os.path.join(RES, "all_summary.csv"))
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for alg in ("ACO", "GA"):
        rs = [r for r in rows if r["algorithm"] == alg]
        n = [int(r["cities"]) for r in rs]
        axes[0].plot(n, [float(r["mean_gap_percent"]) for r in rs], "o-",
                     color=COL[alg], label=alg)
        axes[1].plot(n, [float(r["mean_wall_time_s"]) for r in rs], "o-",
                     color=COL[alg], label=alg)
    axes[0].set_ylabel("Mean gap to optimum (%)")
    axes[1].set_ylabel("Mean wall-clock time per run (s)")
    for ax in axes:
        ax.set_xlabel("Number of cities")
        ax.grid(alpha=0.3)
        ax.legend()
    axes[0].set_title("Solution quality as the problem grows")
    axes[1].set_title("Run time as the problem grows")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "scaling.png"), dpi=300)
    plt.close(fig)


def tuning():
    path = os.path.join(RES, "tuning.csv")
    if not os.path.exists(path):
        return
    rows = read_csv(path)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, alg in zip(axes, ("ACO", "GA")):
        rs = [r for r in rows if r["algorithm"] == alg]
        y = np.arange(len(rs))
        m = [float(r["mean_length"]) for r in rs]
        s = [float(r["std_length"]) for r in rs]
        colors = [COL[alg] if r["chosen"] == "True" else "#bbbbbb" for r in rs]
        ax.barh(y, m, xerr=s, color=colors, alpha=0.8)
        ax.set_yticks(y, [r["setting"] for r in rs], fontsize=8)
        ax.set_xlabel("Mean tour length on tuning instance (5 runs)")
        ax.set_title(f"{alg} tuning (chosen setting in colour)")
        lo = min(m) * 0.95
        ax.set_xlim(lo, max(np.array(m) + np.array(s)) * 1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "tuning.png"), dpi=300)
    plt.close(fig)


def main():
    os.makedirs(OUT, exist_ok=True)
    for name in INSTANCES:
        convergence(name)
        best_tours(name)
    boxplots()
    scaling()
    tuning()
    print(f"Plots written to ./{OUT}/")


if __name__ == "__main__":
    main()
