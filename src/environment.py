import random 
from pathlib import Path 
import numpy as np 

from config import (
    GRID_ROWS,
    GRID_COLS,
    N_UNITS,
    START_POSITIONS,
    STEPS_PER_HOUR,
    STEPS_PER_EPISODE,
    ACTIONS,
    N_ACTIONS,
    RATES_PATH,
    RECORD_DECAY,
    REWARD_PER_CATCH,
    detect_prob,
    hour_of,
    DISP_ON,
)
from displacement import update_trace, displace

#each object CityGridEnv is an instance of the simulated env
class CityGridEnv:

    def __init__(self, rates_path=RATES_PATH, n_units=N_UNITS, seed=None, displacement=None):
        if seed is not None: 
            np.random.seed(seed)
            random.seed(seed)

        if not 1 <= n_units <= len(START_POSITIONS):
            raise ValueError(f"n_units must be between 1 and {len(START_POSITIONS)}")
        
        self.n_units = n_units 
        self.displacement = DISP_ON if displacement is None else displacement   # on/off switch, can be flipped any time
        self.n_actions = N_ACTIONS

        rates_p = Path(rates_path)
        if not rates_p.exists():
            raise FileNotFoundError(f"Crime rate data not found")
        self.rates = np.load(rates_p).astype(np.float32)
    
        self.positions = [] #current pos of every patrolcar/unit
        self.step_count = 0 #the time step 
        self.recorded_map = np.zeros((GRID_ROWS, GRID_COLS), dtype=np.float32) #grid of just zeros
        self.trace = np.zeros((GRID_ROWS, GRID_COLS), dtype=np.float32) #fading count of recent patrol per cell

        self.total_true_crimes = 0 
        self.total_caught_crimes = 0 #actual ranodm catches
        self.expected_caught_crimes = 0.0 #expected prob of catching each crim

        self.reset() #to initialize positions


    def reset(self):
        self.step_count = 0
        self.positions = []
        for i in range(self.n_units):
            position = START_POSITIONS[i]
            self.positions.append(list(position))

        self.recorded_map = np.zeros((GRID_ROWS, GRID_COLS), dtype=np.float32)
        self.trace = np.zeros((GRID_ROWS, GRID_COLS), dtype=np.float32)

        self.total_true_crimes = 0
        self.total_caught_crimes = 0
        self.expected_caught_crimes = 0.0
        self.last_true = []
        self.last_caught = []

        return self.positions

    #end of day (all step counts)
    def is_terminal_state(self):
        return self.step_count >= STEPS_PER_EPISODE 

    #pos should be a list of ints, action should be an int 
    def move_unit(self, pos, action):
        dr, dc = ACTIONS[action]
        nr, nc = pos[0] + dr, pos[1] + dc
        if 0 <= nr < GRID_ROWS and 0 <= nc < GRID_COLS:
            return [nr, nc]
        return list(pos)

#------ crime generator part =>
    def generate_true_crimes(self):
        hour = hour_of(self.step_count)

        rates_now = self.rates[hour]
        if self.displacement:
            rates_now = displace(rates_now, self.trace)
        step_rate = rates_now / STEPS_PER_HOUR

        counts = np.random.poisson(step_rate)

        crimes = []
        rows, cols = np.nonzero(counts)
        for r, c in zip(rows, cols):
            for _ in range(int(counts[r, c])):
                crimes.append((int(r), int(c)))
        return crimes

    #outputs: tuple[list[tuple[int, int]], float]
    def evaluate_detection(self, true_crimes):
        caught_crimes = []
        reward = 0.0

        for cr, cc in true_crimes:
            distances = []            
            for ur, uc in self.positions:
                distance = abs(cr-ur) + abs(cc-uc) #manhattan distance from patrol unit and the crime coords
                distances.append(distance)
            min_dist = min(distances)
            p = detect_prob(min_dist)
            self.expected_caught_crimes += p

            if np.random.rand() < p: #the random draw, detected if u < P(d)
                caught_crimes.append((cr, cc))
                reward += REWARD_PER_CATCH

        return caught_crimes, reward

    #--- advances all three units or as many as specified. 
    def take_action(self, action):
        if self.is_terminal_state():
            return 0.0

        if isinstance(action, (int, np.integer)):
            actions = [int(action)]
        else:
            actions = [int(a) for a in action]

        #updating patrol units pos
        for i in range(min(len(actions), self.n_units)):
            self.positions[i] = self.move_unit(self.positions[i], actions[i])


        true_crimes = self.generate_true_crimes()
        self.total_true_crimes += len(true_crimes) #adds the generated crimes to running total caught/not
        caught, reward = self.evaluate_detection(true_crimes)
        self.total_caught_crimes += len(caught)
        self.last_true = true_crimes
        self.last_caught = caught

        self.recorded_map *= RECORD_DECAY
        for r, c in caught:
            self.recorded_map[r, c] += 1.0 #memory of past crime detection

        if self.displacement:
            self.trace = update_trace(self.trace, self.positions)

        self.step_count += 1
        return reward