import heapq
import numpy as np

# Manhattan distance heuristic
def heuristic(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def astar_path(grid, start, goal):
    rows, cols = grid.shape
    open_set = []
    heapq.heappush(open_set, (0, start))

    came_from = {}
    g_score = {start: 0}
    visited = set()

    while open_set:
        _, current = heapq.heappop(open_set)

        if current == goal:
            # reconstruct path
            path = []
            while current in came_from:
                path.append(current)
                current = came_from[current]
            path.append(start)
            path.reverse()
            return path

        if current in visited:
            continue
        visited.add(current)

        r, c = current
        neighbors = [
            (r+1, c),
            (r-1, c),
            (r, c+1),
            (r, c-1),
        ]

        for nr, nc in neighbors:
            if 0 <= nr < rows and 0 <= nc < cols:
                if grid[nr, nc] == 1:
                    continue  # obstacle

                new_g = g_score[current] + 1
                neighbor = (nr, nc)

                if neighbor not in g_score or new_g < g_score[neighbor]:
                    g_score[neighbor] = new_g
                    priority = new_g + heuristic(neighbor, goal)
                    heapq.heappush(open_set, (priority, neighbor))
                    came_from[neighbor] = current

    return []  # no path


def grid_to_bitmask(grid):
    """Convert grid to a bitmask integer."""
    arr = np.zeros((10, 10), dtype=np.uint8)
    arr[:grid.shape[0], :grid.shape[1]] = grid
    flat = arr.flatten()
    bitmask = 0
    for bit in flat:
        bitmask = (bitmask << 1) | int(bit)
    return bitmask
