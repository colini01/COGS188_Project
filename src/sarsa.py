"""sarsa.py -- SARSA with one shared Q-table, epsilon-greedy exploration, and a training loop.
"""
import numpy as np
from exploration import ExplorationPolicy, init_q_table
from config import (
    Q_SHAPE, 
    N_ACTIONS, 
    ALPHA, 
    GAMMA, 
    EPS_START, 
    EPS_END, 
    EPS_DECAY,
    N_TRAIN_EPISODES, 
    RESULTS_DIR,
    N_EVAL_EPISODES,
    EVAL_SEED_OFFSET
)


class SarsaAgent:
    def __init__(self, q0=0.0, seed=None, explorer=None, alpha=ALPHA, gamma=GAMMA, eps_decay=EPS_DECAY):
        self.Q = np.full(Q_SHAPE, q0, dtype=np.float32)     # (20,20,4,3,3,3,3,5)
        self.eps = EPS_START
        self.rng = np.random.default_rng(seed)
        self.n_updates = 0 
        self.explorer = explorer
        self.alpha = alpha
        self.gamma = gamma
        self.eps_decay = eps_decay

    # Epsilon-greedy action for one unit's state (a 7-tuple).
    def act(self, state, greedy=False):
        
        if not greedy and self.explorer is not None:
            return self.explorer.select_action(self.Q, state, explore= True)
        if not greedy and self.rng.random() < self.eps:
            return int(self.rng.integers(N_ACTIONS))
        q = self.Q[state]                                   
        best = np.flatnonzero(q == q.max())                 # random tie-break: Q starts all equal
        return int(self.rng.choice(best))

    def update(self, s, a, r, s2, a2, done):
        self.n_updates += 1  
        target = r if done else r + self.gamma * self.Q[s2 + (a2,)]
        self.Q[s + (a,)] += self.alpha * (target - self.Q[s + (a,)])
        

    def end_episode(self):
        self.eps = max(EPS_END, self.eps * self.eps_decay)       # decays once per episode
        if self.explorer is not None:
            self.explorer.end_episode()

    def greedy(self):
        return lambda states: [self.act(s, greedy=True) for s in states]

# Play full days with policy(states) -> actions and no learning, on fixed seeded days
# Returns an array (n_episodes, 3): team reward, catch rate, expected catch rate
def evaluate(sim, policy, n_episodes=N_EVAL_EPISODES, run_seed=0):
    rows = []
    for i in range(n_episodes):
        states, done, total = sim.reset(run_seed + EVAL_SEED_OFFSET + i), False, 0.0
        while not done:
            states, rewards, done, info = sim.step(policy(states))
            total += sum(rewards)
        rows.append((total, info["catch_rate"], info["expected_catch_rate"]))
    return np.array(rows)

# Returns (agent, history, evals)
def train_sarsa(sim, n_episodes=N_TRAIN_EPISODES, eval_every=100, eval_episodes=20, seed=0, exploration="egreedy", opt_init=False, alpha=ALPHA, gamma=GAMMA, eps_decay=EPS_DECAY):
    explorer = ExplorationPolicy(strategy=exploration, opt_init=opt_init, seed=seed, eps_decay=eps_decay)
    agent = SarsaAgent(seed=seed, explorer=explorer, alpha=alpha, gamma=gamma, eps_decay=eps_decay)
    agent.Q = init_q_table(strategy=exploration, opt_init=opt_init).astype(np.float32)
    day_seeds = np.random.default_rng(seed)         # picks a fresh crime-day seed for each training episode
    history, evals = [], []

    for ep in range(n_episodes):
        states = sim.reset(int(day_seeds.integers(2**31 - 1)))
        actions = [agent.act(s) for s in states]
        done, total = False, 0.0
        while not done:
            next_states, rewards, done, info = sim.step(actions)
            next_actions = [agent.act(s) for s in next_states]     # a' for SARSA
            dispatched = info["overridden"] if sim.dispatch else []
            for u in range(sim.n_units):
                if u not in dispatched:                            # dispatched units follow A*: skip their update
                    agent.update(states[u], actions[u], rewards[u], next_states[u], next_actions[u], done)
                    explorer.record_step(states[u], actions[u])   
            total += sum(rewards)
            states, actions = next_states, next_actions
        agent.end_episode()
        history.append((total, info["catch_rate"], explorer.epsilon))
        if eval_every and (ep + 1) % eval_every == 0:
            evals.append((ep + 1, evaluate(sim, agent.greedy(), eval_episodes, seed).mean(axis=0)))

    return agent, np.array(history), evals


if __name__ == "__main__":
    # Test: train for a few hundred episodes and print the training catch rate.
    from sim import CrimeSim

    sim = CrimeSim(seed=0)
    agent, history, _ = train_sarsa(sim, n_episodes=300, seed=0, eval_every=0)
    for i in range(0, len(history), 100):
        print(f"episodes {i}-{i + 99}: mean catch {history[i:i + 100, 1].mean():.1%}")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    np.save(RESULTS_DIR / "sarsa_Q_seed0.npy", agent.Q)