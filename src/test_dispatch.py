import numpy as np
from sim import CrimeSim

def run(dispatch, episodes=60):
    sim = CrimeSim(seed=7, dispatch=dispatch)
    rng = np.random.default_rng(0)
    catches, takeovers, most_at_once = [], 0, 0
    for ep in range(episodes):
        states, done = sim.reset(seed=ep), False
        while not done:
            actions = [int(rng.integers(5)) for _ in states]        # random policy
            states, rewards, done, info = sim.step(actions)
            takeovers += len(info["overridden"])
            most_at_once = max(most_at_once, len(info["overridden"]))
        catches.append(info["catch_rate"])
    return np.mean(catches), takeovers / episodes, most_at_once

off = run(False)
on = run(True)
print("dispatch OFF: catch rate %.1f%%, unit-steps taken over per day %.1f, most at once %d" % (off[0] * 100, off[1], off[2]))
print("dispatch ON:  catch rate %.1f%%, unit-steps taken over per day %.1f, most at once %d" % (on[0] * 100, on[1], on[2]))