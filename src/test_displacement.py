import numpy as np
from environment import CityGridEnv

HOT = [[9, 10], [5, 14], [12, 12]]                  # park the three units on three hotspots
under = {tuple(h) for h in HOT}                      # the exact squares the units sit on

def run(displacement, episodes=100):
    env = CityGridEnv(seed=1, displacement=displacement)
    days, under_total = [], 0
    for _ in range(episodes):
        env.reset()
        env.positions = [list(h) for h in HOT]       # put the units on the hotspots
        while not env.is_terminal_state():
            env.take_action([0, 0, 0])               # action 0 = stay, so they never move
            under_total += sum(1 for cr in env.last_true if cr in under)
        days.append(env.total_true_crimes)
    return np.mean(days), under_total / episodes

off = run(False)
on = run(True)
print("displacement OFF: %.1f crimes/day, %.1f on the units' squares" % off)
print("displacement ON:  %.1f crimes/day, %.1f on the units' squares" % on)