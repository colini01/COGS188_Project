import numpy as np
from tqdm import tqdm

from sim import CrimeSim
from exploration import ExplorationPolicy, init_q_table, argmax_tie_break
from config import (
    ALPHA,
    GAMMA,
    EPS_START,
    EPS_END,
    EPS_DECAY,
    UCB_C,
    OPT_Q0,
    N_TRAIN_EPISODES,
    N_EVAL_EPISODES,
    EVAL_SEED_OFFSET,
)

# returns (the return at a step is that steps reward + discounted rewards of everything after that step)

def compute_returns(rewards, gamma):
    # G_t = r_t + gamma * G_(t+1): the total discounted reward from step t until  end of day
    returns = [0.0] * len(rewards)
    g=0.0
    for t in reversed(range(len(rewards))): #walking backwards
            g=rewards[t] + gamma * g
            returns[t] = g
    return returns

# learn from one unit's whole day 

def montecarlo_update(q_table, trajectory, alpha, gamma, first_visit = True):
    returns = compute_returns([step[2] for step in trajectory], gamma)
    seen = set()
    for t, (s, a, r, skip) in enumerate(trajectory):
        if skip:
             continue
        key = s + (a,)
        if first_visit and key in seen:
             continue
        seen.add(key)
        q_table[key] += alpha * (returns[t] - q_table[key])

def monte_carlo(
    sim: CrimeSim,
    num_episodes: int = N_TRAIN_EPISODES,
    alpha: float = ALPHA,
    gamma: float = GAMMA,
    exploration: str | None = "egreedy",
    opt_init: bool = False,
    eps_start: float = EPS_START,
    eps_end: float = EPS_END,     
    eps_decay: float = EPS_DECAY,
    ucb_c: float = UCB_C,
    opt_q0: float = OPT_Q0,
    q_table: np.ndarray | None = None,
    seed: int = 0,
    first_visit: bool = True,
) -> tuple[np.ndarray, list[float], list[float]]:
    if q_table is None:
        q_table = init_q_table(strategy=exploration, opt_init=opt_init, opt_q0=opt_q0)

    explorer = ExplorationPolicy(
         strategy=exploration,
         eps_start=eps_start,
         eps_end=eps_end,
         eps_decay=eps_decay,
         ucb_c=ucb_c,
         seed=seed,
    )

    rewards = []
    catch_rates = []

    for episode in tqdm(range(num_episodes), desc=f"Monte Carlo ({explorer.strategy})"):
        states = sim.reset(seed=seed * 10000 + episode)
        done = False
        total_reward = 0.0
        trajectory = [[] for _ in range(sim.n_units)] 

        while not done:                          # AS MC IS: play the whole day first, no learning YET
            actions = [explorer.select_action(q_table, s, explore=True) for s in states]
            next_states, step_rewards, done, info = sim.step(actions)
            total_reward += sum(step_rewards)

            overridden = set(info.get("overridden", []))
            #units A* dispatch took over
            for i in range(sim.n_units):
                trajectory[i].append((states[i], actions[i], step_rewards[i], i in overridden))
                if i not in overridden:
                    explorer.record_step(states[i], actions[i])
            states = next_states

        for i in range(sim.n_units):     # now learn from each unit's full day
            montecarlo_update(q_table, trajectory[i], alpha, gamma, first_visit) #calling helper
            #after the day ends the upadate runs once per unit
        explorer.end_episode() #lowers epsilon
        rewards.append(total_reward)
        catch_rates.append(info["catch_rate"])

    return q_table, rewards, catch_rates


# ---------- tests ----------

if __name__ == "__main__":
    # 1) returns: G2 = 2, G1 = 0 + 0.5*2 = 1, G0 = 1 + 0.5*1 = 1.5
    assert compute_returns([1, 0, 2], 0.5) == [1.5, 1.0, 2.0]

    # 2) first-visit updates a repeated (s, a) once, every-visit updates it twice
    s = (0, 0, 0, 0, 0, 0, 0)
    traj = [(s, 1, 1.0, False), (s, 1, 1.0, False)]        # same state and action twice, reward 1 each
    q_first = np.zeros((1,) * 7 + (5,))
    montecarlo_update(q_first, traj, alpha=0.5, gamma=1.0, first_visit=True)
    assert np.isclose(q_first[s + (1,)], 0.5 * 2.0)         # one update toward G0 = 2
    q_every = np.zeros((1,) * 7 + (5,))
    montecarlo_update(q_every, traj, alpha=0.5, gamma=1.0, first_visit=False)
    assert np.isclose(q_every[s + (1,)], 0.5 * 2.0 + 0.5 * (1.0 - 1.0))   # then toward G1 = 1 from 1.0

    # 3) steps taken over by dispatch are skipped
    q_skip = np.zeros((1,) * 7 + (5,))
    montecarlo_update(q_skip, [(s, 2, 1.0, True)], alpha=0.5, gamma=1.0)
    assert q_skip.sum() == 0

    # 4) short training run for each exploration strategy, then a greedy evaluation
    sim = CrimeSim(seed=0)

    def evaluate(q_table, name):
        rng = np.random.default_rng(0)
        policy = lambda state: argmax_tie_break(q_table[state], rng)
        catches = []
        for ep in range(N_EVAL_EPISODES):
            states, done = sim.reset(seed=EVAL_SEED_OFFSET + ep), False
            while not done:
                states, _, done, info = sim.step([policy(s) for s in states])
            catches.append(info["catch_rate"])
        print(f"{name}: avg catch rate = {np.mean(catches):.2%}")

    q_eg, _, _ = monte_carlo(sim, num_episodes=200, exploration="egreedy", seed=0)
    evaluate(q_eg, "mc egreedy")
    q_ucb, _, _ = monte_carlo(sim, num_episodes=200, exploration="ucb", seed=0)
    evaluate(q_ucb, "mc ucb")
    q_opt, _, _ = monte_carlo(sim, num_episodes=200, exploration=None, opt_init=True, seed=0)
    evaluate(q_opt, "mc optinit")

    print("all monte carlo tests passed")