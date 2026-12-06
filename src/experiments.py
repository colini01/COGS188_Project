import runner                                    # must be first: hides the progress bars
import itertools, json, sys
import numpy as np
from runner import evaluate_policy, run_and_evaluate
from baselines import RandomPatrol, FixedRoute, GreedyRecorded
from sim import CrimeSim
from config import (RESULTS_DIR, LEARNERS, EXPLORATIONS, TUNE_GRID, TUNE_SEEDS, N_TUNE_EPISODES,
                    TRAIN_SEEDS, N_TRAIN_EPISODES, N_EVAL_EPISODES, ALPHA, GAMMA, EPS_DECAY)

Q = "--quick" in sys.argv
OUT = RESULTS_DIR / ("quick" if Q else "experiments")
QDIR = RESULTS_DIR / "qtables"
OUT.mkdir(parents=True, exist_ok=True); QDIR.mkdir(parents=True, exist_ok=True)
SEEDS, TSEEDS = (TRAIN_SEEDS[:2], TUNE_SEEDS[:2]) if Q else (TRAIN_SEEDS, TUNE_SEEDS)
N_TUNE, N_TRAIN, N_EVAL = (3, 3, 2) if Q else (N_TUNE_EPISODES, N_TRAIN_EPISODES, N_EVAL_EPISODES)
GRID = [TUNE_GRID[k][:1] if Q else TUNE_GRID[k] for k in ("ALPHA", "GAMMA", "EPS_DECAY")]

# scores random, fixed route and greedy patrols on the same days the learners get so it has numbers to beat
def baselines():
    results = {}
    baseline_makers = {
        "random": RandomPatrol,
        "fixed": lambda seed: FixedRoute(),
        "greedy": GreedyRecorded,
    }
    for name, make in baseline_makers.items():
        catch_rates = []
        for seed in SEEDS:
            policy = make(seed)
            sim = CrimeSim(seed=seed)
            days = evaluate_policy(sim, policy, N_EVAL, run_seed=seed)
            results[f"{name}_seed{seed}"] = days
            catch_rates.append(days[:, 1].mean())
        print(name, np.mean(catch_rates))
    np.savez(OUT / "baselines.npz", **results)

# tries every alpha/gamma/eps_decay combo for each learner and saves each result right away so a stopped run can resume
def tune():  
    file = OUT / "tuning.json"
    if file.exists():
        done = json.load(open(file))
    else:
        done = {}
    for learner in LEARNERS:
        for alpha, gamma, eps_decay in itertools.product(*GRID):
            for seed in TSEEDS:
                key = f"{learner}|{alpha}|{gamma}|{eps_decay}|{seed}"
                if key in done:
                    continue
                result = run_and_evaluate(learner, "egreedy", seed, N_EVAL, n_episodes=N_TUNE,
                                          alpha=alpha, gamma=gamma, eps_decay=eps_decay)
                done[key] = result["catch"]
                json.dump(done, open(file, "w"))
                print(key, done[key])

# reads the tuning results & picks the setings with the highest ave. catch rate for each learner (config defaults if untuned)
def best():
    f = OUT / "tuning.json"
    done = json.load(open(f)) if f.exists() else {}
    out = {}
    for l in LEARNERS:
        sc = {}
        for key, c in done.items():
            name, *p, s = key.split("|")
            if name == l:
                sc.setdefault(tuple(map(float, p)), []).append(c)
        out[l] = max(sc, key=lambda p: np.mean(sc[p])) if sc else (ALPHA, GAMMA, EPS_DECAY)
    return out

# train/ tests every learner & exploration & seed with its tuned settings
# saving curves and qtables and skippingfinished runs
def main():
    settings = best()
    for learner in LEARNERS:
        for expl in EXPLORATIONS:
            for seed in SEEDS:
                file = OUT / f"{learner}_{expl}_seed{seed}.npz"
                if file.exists():                      # already done, skip
                    continue
                alpha, gamma, eps_decay = settings[learner]
                result = run_and_evaluate(learner, expl, seed, N_EVAL, n_episodes=N_TRAIN,
                                          alpha=alpha, gamma=gamma, eps_decay=eps_decay)
                np.savez(file, train_reward=result["train_reward"],
                         train_catch=result["train_catch"], eval=result["eval"])
                np.save(QDIR / f"{learner}_{expl}_seed{seed}.npy", result["q_table"].astype(np.float32))
                print(learner, expl, seed, result["catch"])

def mean_catch(learner, expl):
    rates=[]
    for seed in SEEDS:
        data = np.load(OUT / f"{learner}_{expl}_seed{seed}.npz")
        rates.append(data["eval"][:, 1].mean())
    return np.mean(rates)

# tkaes best learner and exploration from main & compares it w/ displacement/dispatch off and on, to see what each extension adds
def extensions():
    best_learner, best_expl, best_score = None, None, -1
    for learner in LEARNERS:                           # find the best learner + exploration from main
        for expl in EXPLORATIONS:
            score = mean_catch(learner, expl)
            if score > best_score:
                best_learner, best_expl, best_score = learner, expl, score
    alpha, gamma, eps_decay = best()[best_learner]
    print("best method:", best_learner, best_expl)   
    worlds = {
        "base": {},
        "displacement": {"displacement": True},
        "dispatch": {"dispatch": True},
        "both": {"displacement": True, "dispatch": True},
    }
    for name, flags in worlds.items():
        catches = []
        for seed in SEEDS:
            result = run_and_evaluate(best_learner, best_expl, seed, N_EVAL, n_episodes=N_TRAIN,
                                      alpha=alpha, gamma=gamma, eps_decay=eps_decay, **flags)
            np.savez(OUT / f"ext_{name}_seed{seed}.npz", train_catch=result["train_catch"], eval=result["eval"])
            catches.append(result["catch"])
        print(name, np.mean(catches))

if __name__ == "__main__":
    steps = {"baselines": baselines, "tune": tune, "main": main, "extensions": extensions}
    chosen = [word for word in sys.argv[1:] if word in steps]
    for word in chosen:
        steps[word]()