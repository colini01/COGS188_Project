import numpy as np
from config import (
    N_ACTIONS,
    Q_SHAPE,
    EPS_START,
    EPS_END,
    EPS_DECAY,
    UCB_C,
    OPT_Q0,
)

#initialize q-table to opt-q0 for optimistic init (optinit) or 0.0 otherwise
def init_q_table(
    strategy: str | None = "egreedy",
    opt_init: bool = False,
    q_shape: tuple = Q_SHAPE,
    opt_q0: float = OPT_Q0,
) -> np.ndarray:
    if (opt_init or strategy == "optinit"):
        q0 = float(opt_q0)
    else:
        q0 = 0.0
    return np.full(q_shape, q0, dtype=np.float64)


#picks a random max action and breaks ties so patrol units don't just stay
def argmax_tie_break(q_values: np.ndarray, rng: np.random.Generator) -> int:
    best = np.flatnonzero(q_values == np.max(q_values))
    return int(rng.choice(best)) 

#explorer helper with all 3 policys we're testing to be used
class ExplorationPolicy:

    def __init__(
        self,
        strategy: str | None = "egreedy",
        opt_init: bool = False,
        eps_start: float = EPS_START,
        eps_end: float = EPS_END,
        eps_decay: float = EPS_DECAY,
        ucb_c: float = UCB_C,
        seed: int | None = None,
    ):
        valid = {None, "none", "egreedy", "ucb", "optinit"}
        if strategy not in valid:
            raise ValueError(f"unknown exploration strategy")

        if strategy is None:
            self.strategy = "none"
        else:
            self.strategy = strategy

        if opt_init or self.strategy == "optinit":
            self.opt_init = True 
        else:
            self.opt_init = False

        if self.strategy =="egreedy":
            self.epsilon = eps_start
        else:
            self.epsilon = 0.0
        self.eps_end = eps_end
        self.eps_decay = eps_decay
        self.ucb_c = ucb_c
        self.rng = np.random.default_rng(seed)

        self.counts = np.zeros(Q_SHAPE, dtype=np.int64)
        self.total_steps = 0

    #selects an action for a unit
    def select_action(self, q_table, state, explore: bool = True) -> int:
        q_vals = q_table[state]

        #no exploring just greedy
        if not explore or self.strategy in ("none", "optinit"):
            return argmax_tie_break(q_vals, self.rng)

        if self.strategy == "egreedy":
            if self.rng.random() < self.epsilon:
                return int(self.rng.integers(N_ACTIONS))
            return argmax_tie_break(q_vals, self.rng)

        if self.strategy == "ucb":
            n_sa = self.counts[state]#how many times action taken in state so far
            unvisited = np.flatnonzero(n_sa == 0)
            if len(unvisited) > 0:
                return int(self.rng.choice(unvisited)) #randomly choose unvisited actions
            bonus = self.ucb_c * np.sqrt(np.log(self.total_steps + 1) / n_sa)# UCB exploration bonus
            return argmax_tie_break(q_vals + bonus, self.rng)

        return argmax_tie_break(q_vals, self.rng)

    def record_step(self, state, action):
        self.counts[state + (action,)] += 1
        self.total_steps += 1

    def end_episode(self):
        if self.strategy == "egreedy":
            self.epsilon = max(self.eps_end, self.epsilon * self.eps_decay)

if __name__ == "__main__":
    s = (0, 0, 0, 0, 0, 0, 0)

    q_none = init_q_table("none")
    assert np.all(q_none[s] == 0.0)
    #testing none strategy 

    q_none[s][3] = 2.0
    exp_none = ExplorationPolicy("none", seed=0)
    assert all(exp_none.select_action(q_none, s) == 3 for _ in range(20))

    exp_eg = ExplorationPolicy("egreedy", eps_start=1.0, seed=0) #testing choose random 100% of time
    picks = {exp_eg.select_action(q_none, s) for _ in range(50)}
    assert len(picks) > 1
    exp_eg.end_episode()
    assert np.isclose(exp_eg.epsilon, EPS_DECAY)

    exp_ucb = ExplorationPolicy("ucb", seed=0) #testing ucb, checks is it did select every available action 
    seen = set()
    for _ in range(N_ACTIONS):
        a = exp_ucb.select_action(q_none, s)
        exp_ucb.record_step(s, a)
        seen.add(a)
    assert len(seen) == N_ACTIONS

    q_opt = init_q_table("optinit") 
    assert np.all(q_opt == OPT_Q0)

    print("all exploration tests passed")