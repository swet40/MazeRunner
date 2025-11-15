# agent.py
import numpy as np

class AgentBrain:
    def __init__(self):
        self._memory = []      # store (grid_hash, path_length)
        self._last = None      # last insight text

    # ----------------------------
    # Required by app.py
    # ----------------------------
    def memory_size(self):
        return len(self._memory)

    def last_insight(self):
        return self._last or "-"

    # ----------------------------
    # Main insight generator
    # ----------------------------
    def observe_and_insight(self, grid, start, goal, path):
        insight_text = []
        action = "No action"
        stats = {}

        # If path is empty → no route
        if not path:
            insight_text.append("No valid path from start to goal.")
            action = "Try removing obstacles or moving start/goal."
            stats["path_len"] = None

        else:
            L = len(path) - 1
            stats["path_len"] = L
            insight_text.append(f"Estimated path length: {L} steps.")

            # Detect choke points
            choke = self._detect_choke_points(grid, path)
            if choke:
                insight_text.append(f"Detected {len(choke)} chokepoint(s): {choke[:3]}")
                action = f"Consider removing obstacle near {choke[0]}"

        # Store memory for agent learning
        grid_hash = self._grid_hash(grid)
        self._memory.append((grid_hash, stats.get("path_len")))

        self._last = insight_text[0] if insight_text else "-"
        return {
            "text": insight_text,
            "action": action,
            "stats": stats
        }

    # ----------------------------
    # Helper functions
    # ----------------------------
    def _grid_hash(self, grid):
        # Flatten grid to tuple for memory
        return tuple(grid.flatten().tolist())

    def _detect_choke_points(self, grid, path):
        chokepoints = []
        for (r,c) in path:
            free_neighbors = 0
            for dr,dc in [(0,1),(1,0),(0,-1),(-1,0)]:
                nr, nc = r + dr, c + dc
                if 0 <= nr < 10 and 0 <= nc < 10:
                    if grid[nr,nc] == 0:
                        free_neighbors += 1
            if free_neighbors <= 2:
                chokepoints.append((r,c))
        return chokepoints
