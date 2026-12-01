import numpy as np
from collections import Counter #this is a dict that counts things, like how many times each unit was dispatched

from astar import astar_path, next_action #this is the A* pathfinding code, and the function that turns a path into a single action
from config import N_UNITS, REPORT_PROB, DISPATCH_MAX_DIST, DISPATCH_TTL, MAX_DISPATCHED

class Dispatcher:
    def __init__(self, n_units=N_UNITS):
        self.n_units = n_units
        self.reset()

    def reset(self):
        self.calls = []                             # calls waiting for a unit: (row, col, step it was reported)
        self.jobs = {}                              # unit index -> {"target": (row, col), "arrived": bool}

#turning uncaught crimes into 'calls' & keeping track of which calls are still waiting for a unit
    def report(self, true_crimes, caught_crimes, step):
        uncaught = Counter(true_crimes) - Counter(caught_crimes)    # crimes that happened but weren't caught
        for (r, c), n in uncaught.items():
            for _ in range(n):
                if np.random.rand() < REPORT_PROB:                  # only some get called in
                    self.calls.append((r, c, step))

#releasing units/dropping calls that have been waitin too long
    def override(self, actions, positions, step):
        actions = list(actions)

        # 1) release units that already spent their one step on scene
        for i in list(self.jobs):
            if tuple(positions[i]) == self.jobs[i]["target"] and self.jobs[i]["arrived"]:
                del self.jobs[i]

        # 2) drop calls that waited too long for a free unit
        self.calls = [c for c in self.calls if step - c[2] <= DISPATCH_TTL]

            # 3) hand waiting calls (oldest first) to the nearest free unit
        waiting = []
        for r, c, made in self.calls:
            target = (r, c)
            free = [i for i in range(self.n_units) if i not in self.jobs]
            already_covered = any(job["target"] == target for job in self.jobs.values())
            if already_covered:
                continue                                            # someone is already headed there
            if not free or len(self.jobs) >= MAX_DISPATCHED:
                waiting.append((r, c, made))                        # nobody available yet, keep waiting
                continue
            dist = {i: len(astar_path(positions[i], target)) - 1 for i in free}
            best = min(dist, key=lambda i: (dist[i], i))            # shortest path, ties -> lowest unit index
            if dist[best] == 0:
                continue                                            # a unit is already standing there
            if dist[best] > DISPATCH_MAX_DIST:
                waiting.append((r, c, made))                        # too far for now, maybe a unit gets closer
                continue
            self.jobs[best] = {"target": target, "arrived": False}
        self.calls = waiting

        # 4) replace the dispatched units actions with the A* move
        for i, job in self.jobs.items():
            if tuple(positions[i]) == job["target"]:
                job["arrived"] = True
                actions[i] = 0                                      # on scene: stay one step
            else:
                # next_action runs A* (astar.py) from the unit's square to the call, finds whole
                # shortest path, && hands back only its first move (like 4 = right). this overwrites
                # whatever the learned plicy picked for this unit.  re-runs every step from 
                # unit's new square so it keeps stepping alonghe path.
                actions[i] = next_action(positions[i], job["target"])
        return actions, sorted(self.jobs)



#*brief description of the dispatching logic*:

# __init__: creates the dispatcher and sets up empty lists for waiting calls and busy units.
# reset: clears all calls and jobs at the start of a new episode.
# report: turns some of the crimes that happened but weren't caught into waiting calls, by chance (REPORT_PROB).
# override: runs before each step and decides which units answer calls, then replaces those units' actions with the A* move toward the call.
#
# override does the most work. its four parts are:
#   1. release units that have finished their stop
#   2. drop calls that waited too long
#   3. give waiting calls to the nearest free unit
#   4. swap in the A* actions


# ---------- tests ----------
if __name__ == "__main__":
    np.random.seed(0)
    d = Dispatcher(3)
    pos = [[4, 4], [4, 15], [15, 10]]

    # 1) a call goes to the nearest unit, and that unit's action is the A* move
    d.calls = [(4, 8, 0)]
    acts, over = d.override([0, 0, 0], pos, 0)
    assert over == [0] and acts[0] == 4 and acts[1] == 0 and acts[2] == 0     # unit 0 heads right

    # 2) a call that is too far away is not dispatched
    d.reset(); d.calls = [(19, 19, 0)]
    acts, over = d.override([0, 0, 0], pos, 0)
    assert over == [] and len(d.calls) == 1

    # 3) a call waits at most DISPATCH_TTL steps
    acts, over = d.override([0, 0, 0], pos, DISPATCH_TTL + 1)
    assert d.calls == []

    # 4) never more than MAX_DISPATCHED units at once
    d.reset(); d.calls = [(4, 6, 0), (4, 13, 0), (15, 8, 0)]
    acts, over = d.override([0, 0, 0], pos, 0)
    assert len(over) == MAX_DISPATCHED

    # 5) arrive, stay one step, then get released
    d.reset(); d.calls = [(4, 5, 0)]
    acts, over = d.override([0, 0, 0], [[4, 4], [4, 15], [15, 10]], 0)    # unit 0 steps right
    acts, over = d.override([0, 0, 0], [[4, 5], [4, 15], [15, 10]], 1)    # now on scene: stays
    assert over == [0] and acts[0] == 0
    acts, over = d.override([3, 0, 0], [[4, 5], [4, 15], [15, 10]], 2)    # released: policy action kept
    assert over == [] and acts[0] == 3

    # 6) report only turns UNCAUGHT crimes into calls
    d.reset()
    np.random.seed(1)
    d.report([(1, 1), (2, 2)] * 50, [(1, 1)] * 50, 5)
    assert all((r, c) == (2, 2) for r, c, _ in d.calls) and len(d.calls) > 0

    print("all dispatch tests passed")