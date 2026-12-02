"""baselines.py
"""
import numpy as np

from config import (
    N_ACTIONS, 
    FIXED_ROUTES,
    NEIGHBOR_IDS,
    MOVE_TO_ACTION
)

# ---------- random patrol
class RandomPatrol:
    def __init__(self, seed=None):
        self.rng = np.random.default_rng(seed)      # its own generator, separate from the simulator's

    def __call__(self, states):
        return [int(self.rng.integers(N_ACTIONS)) for _ in states]


# ---------- fixed route
def _perimeter(r0, r1, c0, c1):
    top = [(r0, c) for c in range(c0, c1 + 1)]
    right = [(r, c1) for r in range(r0 + 1, r1 + 1)]
    bottom = [(r1, c) for c in range(c1 - 1, c0 - 1, -1)]
    left = [(r, c0) for r in range(r1 - 1, r0, -1)]
    return top + right + bottom + left


class FixedRoute:
    def __init__(self, routes=FIXED_ROUTES):
        self.loops = [_perimeter(*rect) for rect in routes]

    def __call__(self, states):
        return [self._move(self.loops[u], s[0], s[1]) for u, s in enumerate(states)]

    @staticmethod
    def _move(loop, r, c):
        if (r, c) in loop:                                   # on the route: next cell clockwise
            nr, nc = loop[(loop.index((r, c)) + 1) % len(loop)]
        else:                                                # off the route: step toward the nearest route cell
            tr, tc = min(loop, key=lambda p: abs(p[0] - r) + abs(p[1] - c))
            nr, nc = r, c
            if tr != r:
                nr = r + (1 if tr > r else -1)
            else:
                nc = c + (1 if tc > c else -1)
        return MOVE_TO_ACTION[(nr - r, nc - c)]


# ---------- greedy on recorded crime
class GreedyRecorded:
    def __init__(self, seed=None):
        self.rng = np.random.default_rng(seed)

    def __call__(self, states):
        actions = []
        for s in states:
            levels = np.array(s[3:7])                   # get neighbor states
            best = np.flatnonzero(levels == levels.max()) # get neighbor/s with highest crime level
            actions.append(NEIGHBOR_IDS[int(self.rng.choice(best))])
        return actions