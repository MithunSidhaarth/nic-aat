"""
ACO vs GA on the symmetric Travelling Salesman Problem
Course: Nature Inspired Computing (24AM5PCNIC), AAT

Algorithms
  ACO : MAX-MIN Ant System (Stutzle and Hoos 2000; Dorigo and Stutzle 2004, ch. 3)
  GA  : permutation GA with binary tournament selection, order crossover (OX),
        inversion mutation and elitism (de Castro 2007, ch. 3)

Instances (TSPLIB, known optima): eil51, berlin52, st70, eil76, kroA100

Fairness controls
  * equal tuning effort: 6 candidate settings each, tuned on a separate
    random 60-city instance that is not used for testing
  * same population size: 50 ants = 50 GA individuals
  * same budget: 1000 iterations x 50 tours = 50,000 tour evaluations per run
  * same 30 seeds for both algorithms on every instance
  * neither algorithm uses local search (no 2-opt), so we compare the
    search mechanisms themselves
  * the only problem knowledge either one uses is the distance matrix

Only numpy is used. Run:
    python aco_vs_ga.py
Outputs go to ./results/ (about 15 to 25 minutes on a laptop)
"""

import csv
import math
import os
import platform
import time

import numpy as np

from tsplib_data import INSTANCES

# ----------------------------------------------------------------------------
# Experiment settings
# ----------------------------------------------------------------------------
MASTER_SEED = 2026
N_RUNS = 30
POP = 50                    # ants per iteration = GA population size
ITERS = 1000                # iterations (generations) per run
INSTANCE_ORDER = ["eil51", "berlin52", "st70", "eil76", "kroA100"]

# Fixed GA parameters
GA_PC = 0.9                 # order-crossover probability
# mutation: each position triggers one inversion with probability 1/n

# Fixed MMAS parameters (Dorigo and Stutzle 2004, Table 3.1)
ACO_ALPHA = 1.0             # pheromone weight
ACO_PBEST = 0.05            # used to set tau_min

# Equal-effort tuning (phase 1). Each algorithm gets the same number of
# candidate settings (6) and the same tuning runs, on a separate random
# 60-city instance that is NOT one of the test instances. The setting with
# the lowest mean tour length is then used on all five TSPLIB instances.
GA_GRID = [{"k": k, "elites": e} for k in (2, 3, 5) for e in (1, 5)]
ACO_GRID = [{"beta": b, "rho": r} for b in (2.0, 3.0, 5.0) for r in (0.02, 0.1)]
TUNE_CITIES = 60
TUNE_INSTANCE_SEED = 99
TUNE_RUNS = 5

OUT_DIR = "results"


# ----------------------------------------------------------------------------
# TSP helpers
# ----------------------------------------------------------------------------
def distance_matrix(coords):
    """TSPLIB EUC_2D distance: Euclidean distance rounded to nearest integer."""
    c = np.asarray(coords, dtype=float)
    d = np.sqrt(((c[:, None, :] - c[None, :, :]) ** 2).sum(axis=2))
    return np.floor(d + 0.5)


def tour_lengths(tours, dist):
    """tours: (P, n) array of permutations -> (P,) closed tour lengths"""
    return dist[tours, np.roll(tours, -1, axis=1)].sum(axis=1)


def nearest_neighbour_tour(dist, start=0):
    n = dist.shape[0]
    visited = np.zeros(n, dtype=bool)
    tour = [start]
    visited[start] = True
    for _ in range(n - 1):
        d = np.where(visited, np.inf, dist[tour[-1]])
        nxt = int(np.argmin(d))
        tour.append(nxt)
        visited[nxt] = True
    return np.array(tour)


# ----------------------------------------------------------------------------
# Genetic Algorithm (permutation encoding)
# ----------------------------------------------------------------------------
def tournament(fit, n_select, k, rng):
    cand = rng.integers(0, len(fit), size=(n_select, k))
    return cand[np.arange(n_select), np.argmin(fit[cand], axis=1)]


def order_crossover(p1, p2, rng):
    """Davis' order crossover (OX). Copies a random slice of p1, fills the
    rest with the remaining cities in the order they appear in p2,
    starting after the slice."""
    n = len(p1)
    a, b = np.sort(rng.choice(n + 1, size=2, replace=False))
    child = np.empty(n, dtype=p1.dtype)
    child[a:b] = p1[a:b]
    in_slice = np.zeros(n, dtype=bool)
    in_slice[p1[a:b]] = True
    order = np.roll(p2, -b)
    fill = order[~in_slice[order]]
    child[np.arange(b, b + n - (b - a)) % n] = fill
    return child


def inversion_mutation(tour, pm, rng):
    """Each position triggers, with probability pm, the reversal of a random
    segment. With pm = 1/n this is one inversion per child on average."""
    n = len(tour)
    k = rng.binomial(n, pm)
    for _ in range(k):
        i, j = np.sort(rng.choice(n, size=2, replace=False))
        tour[i:j + 1] = tour[i:j + 1][::-1]
    return tour


def run_ga(dist, pop, iters, rng, k=2, elites=1):
    n = dist.shape[0]
    pm = 1.0 / n
    P = np.array([rng.permutation(n) for _ in range(pop)])
    fit = tour_lengths(P, dist)
    evals = pop
    history = np.empty(iters)
    history[0] = fit.min()
    for t in range(1, iters):
        idx = tournament(fit, pop, k, rng)
        children = np.empty_like(P)
        for c in range(0, pop, 2):
            p1, p2 = P[idx[c]], P[idx[c + 1]]
            if rng.random() < GA_PC:
                c1 = order_crossover(p1, p2, rng)
                c2 = order_crossover(p2, p1, rng)
            else:
                c1, c2 = p1.copy(), p2.copy()
            children[c] = inversion_mutation(c1, pm, rng)
            children[c + 1] = inversion_mutation(c2, pm, rng)
        child_fit = tour_lengths(children, dist)
        evals += pop
        # elitism: best parents replace the worst children
        elite = np.argsort(fit)[:elites]
        worst = np.argsort(child_fit)[-elites:]
        children[worst] = P[elite]
        child_fit[worst] = fit[elite]
        P, fit = children, child_fit
        history[t] = min(history[t - 1], fit.min())
    b = int(np.argmin(fit))
    return history, P[b].copy(), evals


# ----------------------------------------------------------------------------
# MAX-MIN Ant System
# ----------------------------------------------------------------------------
def construct_tours(choice, m, rng):
    """All m ants build a tour in parallel. choice[i, j] = tau^alpha * eta^beta."""
    n = choice.shape[0]
    tours = np.empty((m, n), dtype=np.int64)
    visited = np.zeros((m, n), dtype=bool)
    cur = rng.integers(0, n, size=m)
    tours[:, 0] = cur
    visited[np.arange(m), cur] = True
    for step in range(1, n):
        w = choice[cur] * ~visited
        cum = np.cumsum(w, axis=1)
        r = rng.random(m) * cum[:, -1]
        nxt = (cum < r[:, None]).sum(axis=1)       # roulette-wheel selection
        nxt = np.minimum(nxt, n - 1)
        # guard against numerical edge cases landing on a visited city
        bad = visited[np.arange(m), nxt]
        if bad.any():
            for a in np.where(bad)[0]:
                nxt[a] = int(np.argmax(np.where(visited[a], -1.0, w[a])))
        tours[:, step] = nxt
        visited[np.arange(m), nxt] = True
        cur = nxt
    return tours


def run_aco(dist, pop, iters, rng, beta=2.0, rho=0.02):
    n = dist.shape[0]
    eta = 1.0 / (dist + np.eye(n))              # avoid divide by zero on diagonal
    np.fill_diagonal(eta, 0.0)
    eta_beta = eta ** beta

    # initial pheromone = tau_max estimated from a nearest-neighbour tour
    nn_len = tour_lengths(nearest_neighbour_tour(dist)[None, :], dist)[0]
    evals = 1                                   # the nearest-neighbour tour
    p_dec = ACO_PBEST ** (1.0 / n)
    avg = n / 2.0

    def bounds(best_len):
        t_max = 1.0 / (rho * best_len)
        t_min = t_max * (1.0 - p_dec) / ((avg - 1.0) * p_dec)
        return t_max, min(t_min, t_max)

    tau_max, tau_min = bounds(nn_len)
    tau = np.full((n, n), tau_max)

    best_len, best_tour = np.inf, None
    history = np.empty(iters)
    for t in range(iters):
        choice = (tau ** ACO_ALPHA) * eta_beta
        tours = construct_tours(choice, pop, rng)
        lens = tour_lengths(tours, dist)
        evals += pop
        ib = int(np.argmin(lens))
        if lens[ib] < best_len:
            best_len, best_tour = lens[ib], tours[ib].copy()
            tau_max, tau_min = bounds(best_len)
        # evaporation, then deposit by the iteration-best ant
        tau *= (1.0 - rho)
        tb = tours[ib]
        nxt = np.roll(tb, -1)
        dep = 1.0 / lens[ib]
        tau[tb, nxt] += dep
        tau[nxt, tb] += dep
        np.clip(tau, tau_min, tau_max, out=tau)
        history[t] = best_len
    return history, best_tour, evals


# ----------------------------------------------------------------------------
# Statistics helpers (numpy only)
# ----------------------------------------------------------------------------
def convergence_iteration(history):
    """First iteration (1-based) at which the run's final best was found."""
    return int(np.argmax(history <= history[-1])) + 1


def mann_whitney_u(a, b):
    """Two-sided Wilcoxon rank-sum / Mann-Whitney U test, normal approximation
    with tie correction. Returns (U for a, z, p)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    n1, n2 = len(a), len(b)
    allv = np.concatenate([a, b])
    order = np.argsort(allv, kind="mergesort")
    sv = allv[order]
    ranks = np.empty(len(allv))
    i = 0
    while i < len(allv):
        j = i
        while j + 1 < len(allv) and sv[j + 1] == sv[i]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    u1 = ranks[:n1].sum() - n1 * (n1 + 1) / 2.0
    n = n1 + n2
    _, counts = np.unique(allv, return_counts=True)
    tie = np.sum(counts ** 3 - counts) / (n * (n - 1))
    sigma = math.sqrt(n1 * n2 / 12.0 * ((n + 1) - tie))
    if sigma == 0:
        return u1, 0.0, 1.0
    z = (u1 - n1 * n2 / 2.0) / sigma
    return u1, z, math.erfc(abs(z) / math.sqrt(2.0))


def write_csv(path, rows):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


# ----------------------------------------------------------------------------
# Experiment driver
# ----------------------------------------------------------------------------
def tune(master):
    """Phase 1: equal-effort parameter tuning on a separate instance."""
    rng_inst = np.random.default_rng(TUNE_INSTANCE_SEED)
    coords = np.round(rng_inst.random((TUNE_CITIES, 2)) * 1000)
    dist = distance_matrix(coords)
    tune_seeds = master.integers(0, 2**31 - 1, TUNE_RUNS)
    rows, chosen = [], {}
    print(f"=== Phase 1: tuning on a random {TUNE_CITIES}-city instance, "
          f"{TUNE_RUNS} runs per setting ===")
    for alg_name, alg, grid in (("ACO", run_aco, ACO_GRID), ("GA", run_ga, GA_GRID)):
        best_mean = np.inf
        for params in grid:
            lens = [alg(dist, POP, ITERS, np.random.default_rng(sd), **params)[0][-1]
                    for sd in tune_seeds]
            m, sd_ = float(np.mean(lens)), float(np.std(lens, ddof=1))
            label = ", ".join(f"{k}={v}" for k, v in params.items())
            print(f"  {alg_name:3s} {label:22s} mean={m:.1f} std={sd_:.1f}", flush=True)
            rows.append({"algorithm": alg_name, "setting": label,
                         "mean_length": round(m, 2), "std_length": round(sd_, 2),
                         "chosen": False})
            if m < best_mean:
                best_mean, chosen[alg_name] = m, dict(params)
        for r in rows:
            if r["algorithm"] == alg_name and r["setting"] == ", ".join(
                    f"{k}={v}" for k, v in chosen[alg_name].items()):
                r["chosen"] = True
    write_csv(os.path.join(OUT_DIR, "tuning.csv"), rows)
    print(f"  chosen ACO: {chosen['ACO']}   chosen GA: {chosen['GA']}")
    return chosen


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    master = np.random.default_rng(MASTER_SEED)
    seeds = master.integers(0, 2**31 - 1, N_RUNS)   # shared by all instances
    chosen = tune(master)
    algs = (("ACO", run_aco, chosen["ACO"]), ("GA", run_ga, chosen["GA"]))

    tests, all_summary = [], []
    t_start = time.perf_counter()
    for name in INSTANCE_ORDER:
        inst = INSTANCES[name]
        dist = distance_matrix(inst["coords"])
        n, opt = dist.shape[0], inst["optimum"]
        print(f"\n=== {name}: n={n}, optimum={opt}, N={POP}, "
              f"iterations={ITERS}, runs={N_RUNS} ===")
        per_run, curves, finals, best_tours = [], {}, {}, {}
        for alg_name, alg, params in algs:
            hist_all = np.empty((N_RUNS, ITERS))
            best_len, best_t = np.inf, None
            for r in range(N_RUNS):
                rng = np.random.default_rng(seeds[r])
                t0 = time.perf_counter()
                hist, tour, evals = alg(dist, POP, ITERS, rng, **params)
                wall = time.perf_counter() - t0
                # sanity checks: tour is a permutation and its length matches
                assert np.array_equal(np.sort(tour), np.arange(n))
                assert tour_lengths(tour[None, :], dist)[0] == hist[-1]
                hist_all[r] = hist
                if hist[-1] < best_len:
                    best_len, best_t = hist[-1], tour
                per_run.append({
                    "instance": name, "algorithm": alg_name, "run": r + 1,
                    "seed": int(seeds[r]),
                    "final_length": int(hist[-1]),
                    "gap_percent": 100.0 * (hist[-1] - opt) / opt,
                    "convergence_iteration": convergence_iteration(hist),
                    "evaluations": evals,
                    "wall_time_s": round(wall, 4),
                })
                print(f"  {alg_name:3s} run {r + 1:2d}: length={int(hist[-1])} "
                      f"({100.0 * (hist[-1] - opt) / opt:.2f}% gap) {wall:.2f}s",
                      flush=True)
            curves[alg_name] = hist_all
            finals[alg_name] = hist_all[:, -1]
            best_tours[alg_name] = best_t

        write_csv(os.path.join(OUT_DIR, f"{name}_runs.csv"), per_run)
        np.savez_compressed(os.path.join(OUT_DIR, f"{name}_curves.npz"),
                            ACO=curves["ACO"], GA=curves["GA"],
                            ACO_best_tour=best_tours["ACO"],
                            GA_best_tour=best_tours["GA"],
                            coords=np.asarray(inst["coords"], float),
                            optimum=opt)

        rows = []
        for alg in ("ACO", "GA"):
            rs = [x for x in per_run if x["algorithm"] == alg]
            fin = np.array([x["final_length"] for x in rs], float)
            gap = 100.0 * (fin - opt) / opt
            conv = np.array([x["convergence_iteration"] for x in rs], float)
            wall = np.array([x["wall_time_s"] for x in rs], float)
            rows.append({
                "instance": name, "cities": n, "optimum": opt,
                "algorithm": alg, "runs": len(rs),
                "evaluations_per_run": rs[0]["evaluations"],
                "best": int(fin.min()), "worst": int(fin.max()),
                "median": float(np.median(fin)),
                "mean": round(fin.mean(), 2), "std": round(fin.std(ddof=1), 2),
                "best_gap_percent": round(gap.min(), 3),
                "mean_gap_percent": round(gap.mean(), 3),
                "runs_hitting_optimum": int(np.sum(fin <= opt)),
                "mean_convergence_iteration": round(conv.mean(), 1),
                "std_convergence_iteration": round(conv.std(ddof=1), 1),
                "mean_wall_time_s": round(wall.mean(), 3),
                "std_wall_time_s": round(wall.std(ddof=1), 3),
            })
        write_csv(os.path.join(OUT_DIR, f"{name}_summary.csv"), rows)
        all_summary.extend(rows)

        u, z, p = mann_whitney_u(finals["ACO"], finals["GA"])
        lower = "ACO" if np.median(finals["ACO"]) < np.median(finals["GA"]) else "GA"
        if np.median(finals["ACO"]) == np.median(finals["GA"]):
            lower = "tie"
        tests.append({"instance": name, "U_ACO": u, "z": round(z, 4),
                      "p_value": p, "lower_median": lower,
                      "significant_at_0.05": bool(p < 0.05)})
        for row in rows:
            print(f"  {row['algorithm']:3s} best={row['best']} mean={row['mean']} "
                  f"std={row['std']} mean gap={row['mean_gap_percent']}% "
                  f"conv iter={row['mean_convergence_iteration']} "
                  f"time={row['mean_wall_time_s']}s")

    write_csv(os.path.join(OUT_DIR, "all_summary.csv"), all_summary)
    write_csv(os.path.join(OUT_DIR, "significance_tests.csv"), tests)

    with open(os.path.join(OUT_DIR, "run_info.txt"), "w") as fh:
        fh.write(f"python: {platform.python_version()}\n")
        fh.write(f"numpy: {np.__version__}\n")
        fh.write(f"os: {platform.platform()}\n")
        fh.write(f"processor: {platform.processor() or platform.machine()}\n")
        fh.write(f"cpu_count: {os.cpu_count()}\n")
        fh.write(f"master_seed: {MASTER_SEED}\n")
        fh.write(f"run_seeds: {' '.join(map(str, seeds))}\n")
        fh.write(f"chosen_aco: alpha={ACO_ALPHA}, {chosen['ACO']}\n")
        fh.write(f"chosen_ga: pc={GA_PC}, pm=1/n, {chosen['GA']}\n")
        fh.write(f"total_runtime_s: {time.perf_counter() - t_start:.1f}\n")

    print("\nTwo-sided Mann-Whitney U test on final tour length:")
    for t in tests:
        print(f"  {t['instance']:9s} z={t['z']:+.3f} p={t['p_value']:.3g} "
              f"lower median: {t['lower_median']}")
    print(f"\nAll outputs written to ./{OUT_DIR}/")


if __name__ == "__main__":
    main()
