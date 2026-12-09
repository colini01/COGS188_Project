"""python src/compute_metrics.py [--quick]  -> writes metrics.csv with all four metrics for every method and seed"""
import runner                                     
import csv, itertools, sys
import numpy as np
from exploration import argmax_tie_break
from baselines import RandomPatrol, FixedRoute, GreedyRecorded
from sim import CrimeSim
from metrics import run_fullday, spread_score, recorded_true_correlation
from config import RESULTS_DIR, LEARNERS, EXPLORATIONS, TRAIN_SEEDS, EVAL_SEED_OFFSET

QUICK = "--quick" in sys.argv
OUT = RESULTS_DIR / ("quick" if QUICK else "experiments")
QDIR = RESULTS_DIR / "qtables"
SEEDS = TRAIN_SEEDS[:2] if QUICK else TRAIN_SEEDS
N_DAYS = 3 if QUICK else 20

#replays few days w/ 1 policy & retirns average spread & correlation
def measure(sim, policy, seed):
    spreads, corrs = [], []
    for i in range(N_DAYS):
        visits, true, recorded = run_fullday(sim, policy, seed + EVAL_SEED_OFFSET + i)
        spreads.append(spread_score(visits))
        corrs.append(recorded_true_correlation(true, recorded))
    return np.mean(spreads), np.mean(corrs)

def main():
    rows =[]
    for learner, expl, seed in itertools.product(LEARNERS, EXPLORATIONS, SEEDS):
        name = f"{learner}_{expl}"
        q_table = np.load(QDIR / f"{name}_seed{seed}.npy")      # the saved Q-table for this run
        rng = np.random.default_rng(seed)
        policy = lambda states: [argmax_tie_break(q_table[s], rng) for s in states]   # always pick the best action
        sim = CrimeSim(seed=seed, dispatch=False)
        sim.env.displacement = False
        spread, corr = measure(sim, policy, seed)
        eval_rows = np.load(OUT / f"{name}_seed{seed}.npz")["eval"] 
        rows.append([name, seed, eval_rows[:, 1].mean(), eval_rows[:, 2].mean(), spread, corr])
        print(name, seed, round(spread, 3), round(corr, 3))

    baseline_makers = {"random": RandomPatrol, "fixed": lambda s: FixedRoute(), "greedy": GreedyRecorded}
    baseline_eval = np.load(OUT / "baselines.npz")
    for name, make in baseline_makers.items():
        for seed in SEEDS:
            spread, corr = measure(CrimeSim(seed=seed), make(seed), seed)
            eval_rows = baseline_eval[f"{name}_seed{seed}"]
            rows.append([name, seed, eval_rows[:, 1].mean(), eval_rows[:, 2].mean(), spread, corr])
            print(name, seed, round(spread, 3), round(corr, 3))

    with open(OUT / "metrics.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["method", "seed", "catch_rate", "exp_catch_rate", "spread", "correlation"])
        writer.writerows(rows)

if __name__ == "__main__":
    main()