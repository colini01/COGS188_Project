import heapq #priority queue for A* algorithm

from config import GRID_ROWS, GRID_COLS, ACTIONS


def manhattan_distance(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1]) 
    #this function calculates the Manhattan distance between two points a and b. The Manhattan distance is the sum of the absolute differences of their coordinates.
    #this is the heuristic function used in the A* algorithm to estimate the cost from the current position to the goal position.

def neighbors(cell, blocked=frozenset()):           # blocked = walls, empty by default
    #frozenset() = immutable empty set, can be used as a dict key (unlike a normal set)
    r, c = cell                                     #  (row, col) into two variables
    result = []                                     # we'll fill this w/ legal next cells
    for dr, dc in (ACTIONS[1], ACTIONS[2], ACTIONS[3], ACTIONS[4]):   # up, down, left, right (skip "stay")
        nr, nc = r + dr, c + dc                     # where that move would land us
        if 0 <= nr < GRID_ROWS and 0 <= nc < GRID_COLS and (nr, nc) not in blocked:
            # ^ on the grid AND not a wall
            result.append((nr, nc))                 # keep it
    return result

def astar_path(start, goal, blocked=frozenset()):
    start, goal = tuple(start), tuple(goal)         # make sure  theyre tuples so they work as dict keys
    if start == goal:                               # already there
        return [start]

    frontier = [(manhattan_distance(start, goal), 0, start)]     # todo list: (f, g, cell), starts with just the start
    came_from = {start: None}                       # "I got to this cell from that one"
    g_cost = {start: 0}                             # cheapest known cost to reach ech cell

    while frontier:                                 # keep going until nothing's left to try
        f, g, current = heapq.heappop(frontier)     #grab the lowest f cell
        if current == goal:                         # made it, stop searching
            break
        if g > g_cost[current]:                     # old entry we've since found a cheaper way here
            continue                                # so skip it
        for next in neighbors(current, blocked):     # look at each cell we can step to
            new_g = g + 1                           #every step costs 1
            if next not in g_cost or new_g < g_cost[next]:    # new cell, or a.  cheaper route to it
                g_cost[next] = new_g                 # remember the better cost
                came_from[next] = current            # remember where wecame from
                heapq.heappush(frontier, (new_g + manhattan_distance(next, goal), new_g, next))   # f = g + h

    if goal not in came_from:                       # never reached it ((walls in the way)
        return None

    #rebuilding the path...
    path = []
    cell = goal                                     # start at the goal...
    while cell is not None:                         # ...and walk backwards so we hit the start
        path.append(cell)
        cell = came_from[cell]                      # hop to cell wecame from
    path.reverse()                                  # flip so reads start -> goal
    return path

MOVE_TO_ACTION = {ACTIONS[a]: a for a in ACTIONS}   # flip dict: (-1, 0) -> 1, etc.


def next_action(start, goal, blocked=frozenset()):
    path = astar_path(start, goal, blocked)

    if path is None or len(path) < 2:               #no path or already at the goal
        return 0                                    # 0 = stay
    step = (path[1][0] - path[0][0], path[1][1] - path[0][1])   # difference between first two cells = our move
    #step works by calculating the difference between the coordinates of the first two cells in the path. 
    # This difference represents the direction of movement from the start cell to the next cell in the path. For example, if the start cell is (2, 3) and the next cell in the path is (2, 4), then step would be (0, 1), indicating a move to the right. 
    #This step is then used to look up the corresponding action ID in the MOVE_TO_ACTION dictionary, which maps coordinate changes to action IDs.
    return MOVE_TO_ACTION[step]                     # turn that move into an action ID

#tests just to make sure everything works
#need final print statement to print
if __name__ == "__main__":                          #only runs when you run file directly
    p = astar_path((0, 0), (5, 7))
    assert len(p) - 1 == 12 and p[0] == (0, 0) and p[-1] == (5, 7)   # 5 down + 7 right = 12 steps

    assert astar_path((3, 3), (3, 3)) == [(3, 3)]   # start = goal

    assert next_action((0, 0), (0, 5)) == 4         # goal is to the right -> action 4
    assert next_action((5, 5), (2, 5)) == 1         # goal is above --> action 1
    assert next_action((4, 4), (4, 4)) == 0         # already there -> stay

    p = astar_path((0, 0), (0, 5), blocked={(0, 2)})    # wall in the way
    assert (0, 2) not in p and len(p) - 1 == 7      # detour costs2 extra steps

    assert astar_path((0, 0), (0, 5), blocked={(0, 1), (1, 0)}) is None   # boxed in, no path

    print("all A* tests passed")                    # if an assert failed we'd never get here