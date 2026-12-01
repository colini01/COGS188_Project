import numpy as np

from config import GRID_ROWS, GRID_COLS, DISP_RADIUS, DISP_DROP, DISP_FLOOR, DISP_RELAX

#patrol trace
#trace is a 20x20 grid of floats, each cell is the "hotness" of that cell
#trace = how much recent patrol is here (NOT crime, patrols)
def update_trace(trace, positions):
    trace = trace * (1-DISP_RELAX) #multiples every cell by 0.98, creates new array
    for r, c in positions: 
        trace[r,c] += 1.0   #every unit leaves a trace of 1.0 in the cell it is in
    return trace

# bigger number means more recent patrol. displacement reads it later to decide how much crime
# to push out of each cell. each unit adds to it, so 3 units on one square = 3x the patrol there.

#which cells count as neighbors for crimes to displace to
OFFSETS = [(dr, dc)
           for dr in range(-DISP_RADIUS, DISP_RADIUS + 1) #this is basically from (-2, 3)
           for dc in range(-DISP_RADIUS, DISP_RADIUS + 1) # this is also from (-2, 3)
           if 0 < abs(dr) + abs(dc) <= DISP_RADIUS]     # every (row, col) shift within the radius, except (0, 0)

def shifted(grid, dr, dc):
    # slide the whole grid dr rows down and dc cols right; anything pushed off the edge is dropped
        # what moves here is EXPECTED crime (the rate map), not crimes that already happened. every
    # patrolled square hands part of its expected crime to the neighbor dr rows down and dc cols
    # right, and sliding the whole grid does that for all squares at once. most squares have nothing
    # to hand over (no recent patrol = 0), so mostly zeros slide. a row [1 2 3 4] shifted right by 1
    # becomes [0 1 2 3]: what falls off the edge is dropped, and the gap is filled with 0.

    out = np.zeros_like(grid) #zeros_like = make a new array of the same shape and type as grid, filled with zeros

    src_r = slice(max(0, -dr), GRID_ROWS - max(0, dr))      # rows we copy from
    dst_r = slice(max(0, dr), GRID_ROWS - max(0, -dr))      # rows we paste into
    src_c = slice(max(0, -dc), GRID_COLS - max(0, dc))
    dst_c = slice(max(0, dc), GRID_COLS - max(0, -dc))
    out[dst_r, dst_c] = grid[src_r, src_c]
    return out

#how many neighbors each cell has
N_VALID = sum(shifted(np.ones((GRID_ROWS, GRID_COLS)), dr, dc) for dr, dc in OFFSETS)   # neighbors each cell really has

    #the displacement function: takes the expected crime map and the patrol trace, and returns a new expected crime map
    #expected is one hour's 20x20 crime map, trace is the 20x20 patrol trace, 
    #and the output is a new 20x20 crime map with some crime pushed out of patrolled squares
def displace(expected, trace):
    fraction = np.clip(DISP_DROP * trace, 0.0, 1.0 - DISP_FLOOR)    # share of crime pushed out, never more than 1 - floor (aka 0.5)
    removed = expected * fraction                       #crime taken out of each cell
    share = removed / N_VALID                       # each cell splits its removed crime evenly among its neighbors
    received = np.zeros_like(expected)
    for dr, dc in OFFSETS:                          # every neighbor direction hands its share over
        received += shifted(share, dr, dc)
    return (expected - removed + received).astype(expected.dtype)   # same total, just moved
    # expected - removed = what remains in the patrolled squares, received = what the neighbors got from them

if __name__ == "__main__":
    rng = np.random.default_rng(0)
    rates = rng.random((GRID_ROWS, GRID_COLS)).astype(np.float32)

    # 1) zero trace -> nothing changes
    assert np.allclose(displace(rates, np.zeros_like(rates)), rates)

    # 2) total crime is always preserved
    trace = rng.random((GRID_ROWS, GRID_COLS)).astype(np.float32) * 30
    assert abs(displace(rates, trace).sum() - rates.sum()) < 1e-3

    # 3) one heavily patrolled cell: loses exactly (1 - floor) of its crime, neighbors gain
    trace = np.zeros_like(rates); trace[10, 10] = 1000
    out = displace(rates, trace)
    assert np.isclose(out[10, 10], rates[10, 10] * DISP_FLOOR)
    assert out[10, 11] > rates[10, 11] and out[8, 10] > rates[8, 10]
    assert np.isclose(out[10, 13], rates[10, 13])           # outside the radius: untouched

    # 4) corner cell still conserves crime (fewer neighbors to share with)
    trace = np.zeros_like(rates); trace[0, 0] = 1000
    assert abs(displace(rates, trace).sum() - rates.sum()) < 1e-3

    # 5) trace: a unit leaves a footprint, then it fades
    t = update_trace(np.zeros((GRID_ROWS, GRID_COLS)), [[4, 4]])
    assert t[4, 4] == 1.0
    t = update_trace(t, [])
    assert np.isclose(t[4, 4], 1 - DISP_RELAX)

    print("all displacement tests passed")