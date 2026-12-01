"""sim.py -- states, per-unit rewards, done/info, logging and saving, on top of CityGridEnv.

"""
import numpy as np

from environment import CityGridEnv
from config import (
    ACTIONS, 
    GRID_ROWS, 
    GRID_COLS, 
    N_TIME_BLOCKS, 
    N_LEVELS,
    REWARD_PER_CATCH, 
    RESULTS_DIR, 
    LEVEL_THRESHOLDS,
    N_UNITS,
    RATES_PATH, 
    time_block,
    DISPATCH_ON,
)
from dispatch import Dispatcher


assert len(LEVEL_THRESHOLDS) + 1 == N_LEVELS

class CrimeSim:
    def __init__(self, seed=None, n_units=N_UNITS, rates_path=RATES_PATH, dispatch=None):
        self.env = CityGridEnv(rates_path=rates_path, n_units=n_units, seed=seed)
        self.n_units = self.env.n_units
        self.dispatch = DISPATCH_ON if dispatch is None else dispatch   # on/off switch for A* dispatch
        self.dispatcher = Dispatcher(self.n_units)
        self.reset()

    def reset(self, seed=None):
        if seed is not None:
            np.random.seed(seed)
        self.env.reset()
        self.dispatcher.reset()
        self.log = {"pos": [], "true": [], "recorded": []}
        return self._states()

    def step(self, actions):
        env = self.env
        
        assert len(actions) == self.n_units, "need one action per unit"

        if env.is_terminal_state():
            raise RuntimeError("episode is over; call reset()")

        # dispatch (if on) takes over the units that are answering a call
        overridden = []
        if self.dispatch:
            actions, overridden = self.dispatcher.override(actions, env.positions, env.step_count)

        # environment does: move units, generate true crimes, detect, update env.recorded_map,
        # and stores this step's crimes in env.last_true / env.last_caught
        team_reward = env.take_action(list(actions))

        if self.dispatch:         # uncaught crimes may get called in for the next step
            self.dispatcher.report(env.last_true, env.last_caught, env.step_count)

        true = self._to_grid(env.last_true)
        recorded = self._to_grid(env.last_caught)

        # reward = REWARD_PER_CATCH per recorded crime, to the unit nearest that crime
        rewards = self._per_unit_rewards(env.last_caught)
        assert abs(sum(rewards) - team_reward) < 1e-6      # matches the environment's own total

        # save/record step (cast to uint8 for smaller logs)
        self.log["pos"].append([tuple(p) for p in env.positions])
        self.log["true"].append(true.astype(np.uint8))
        self.log["recorded"].append(recorded.astype(np.uint8))

        done = env.is_terminal_state()
        info = {"team_reward": float(team_reward), "overridden": overridden}
        if done:                                             # evaluation only, never in the state
            n_true = max(env.total_true_crimes, 1)
            info["true_total"] = env.total_true_crimes
            info["recorded_total"] = env.total_caught_crimes
            info["catch_rate"] = env.total_caught_crimes / n_true
            info["expected_catch_rate"] = env.expected_caught_crimes / n_true   
        return self._states(), rewards, done, info

    #converts list of (row, col) into an int array
    def _to_grid(self, crimes):
        grid = np.zeros((GRID_ROWS, GRID_COLS), dtype=np.int64)
        for r, c in crimes:
            grid[r, c] += 1
        return grid

    def _per_unit_rewards(self, caught):
        rewards = [0.0] * self.n_units
        for r, c in caught:
            dists = [abs(r - ur) + abs(c - uc) for ur, uc in self.env.positions]
            rewards[int(np.argmin(dists))] += REWARD_PER_CATCH   # ties -> lowest unit index
        return rewards

    #------ state summary: one tuple per unit, built from recorded crime only
    def _states(self):
        memory = self.env.recorded_map
        block = min(time_block(self.env.step_count), N_TIME_BLOCKS - 1)
        states = []
        for r, c in self.env.positions:
            levels = []
            for a, (dr, dc) in ACTIONS.items():
                if (dr, dc) == (0, 0):      # skip "stay", only look at neighbors
                    continue
                nr, nc = r + dr, c + dc
                if 0 <= nr < GRID_ROWS and 0 <= nc < GRID_COLS:
                    levels.append(int(np.digitize(memory[nr, nc], LEVEL_THRESHOLDS)))
                else:
                    levels.append(0)           # off-grid counts as low
            states.append((r, c, block, *levels))
        return states

    #------ saving
    def save_run(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            pos=np.array(self.log["pos"]),             # (steps, n_units, 2)
            true=np.array(self.log["true"]),           # (steps, rows, cols)
            recorded=np.array(self.log["recorded"]),   # (steps, rows, cols)
        )

#------ Runs one full day, returns (team_reward, catch_rate)
def run_episode(sim, policy, seed=None, save_path=None): #changed to save_path =None to avoid saving by default
    states, done, total = sim.reset(seed), False, 0.0
    while not done:
        states, rewards, done, info = sim.step([policy(s) for s in states])
        total += sum(rewards)
    if save_path is not None:
        sim.save_run(save_path)
    return total, info["catch_rate"]

#Quick Test
if __name__ == "__main__":
    # Test with a random policy
    sim = CrimeSim(seed=42)
    rng = np.random.default_rng(0)
    best = 0.0
    for ep in range(5):
        total, catch = run_episode(sim, lambda s: int(rng.integers(5)),
                                   save_path=RESULTS_DIR / "runs" / f"ep_{ep:03d}.npz")
        best = max(best, catch)
        print(f"episode {ep}: reward {total:.0f}, catch rate {catch:.2%}, best {best:.2%}")