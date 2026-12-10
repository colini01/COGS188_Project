import numpy as np
from config import GRID_ROWS, GRID_COLS, STEPS_PER_HOUR, EVAL_SEED_OFFSET

#plays full day w/policy & returns 3 grids
#where units were, where crimes actually happened, where crimes were caught
def run_fullday(sim, policy, day_seed):
    visits = np.zeros((24, GRID_ROWS, GRID_COLS))      
    true = np.zeros((24, GRID_ROWS, GRID_COLS))
    recorded = np.zeros((24, GRID_ROWS, GRID_COLS))
    states, done = sim.reset(day_seed), False
    while not done:
        hour = sim.env.step_count // STEPS_PER_HOUR
        states, rewards, done, info = sim.step(policy(states))
        for r, c in sim.env.positions:  #every units cell after this step
            visits[hour, r, c] += 1
        for r, c in sim.env.last_true:   #every realc crime this step
            true[hour, r, c] += 1
        for r, c in sim.env.last_caught:  
            recorded[hour, r, c] += 1   #the crimes that got caught/recorded
    return visits, true, recorded      

#frac of 400 cells that at least 1 unit stepped on during the day (where a higher score is more spread out)
def spread_score(visits):
    total = visits.sum(axis=0)                         
    v = total.ravel() / total.sum()                    
    v = v[v > 0]                                       
    return float(max(0.0, -(v * np.log(v)).sum() / np.log(GRID_ROWS * GRID_COLS)))

# where crimes really happened vs where they were recorded, th coreelation
def recorded_true_correlation(true,recorded):
    t = true.sum(axis=0).ravel()
    r = recorded.sum(axis=0).ravel()
    if t.std() == 0 or r.std() == 0:
        return 0.0
    return float(np.corrcoef(t, r)[0, 1])
