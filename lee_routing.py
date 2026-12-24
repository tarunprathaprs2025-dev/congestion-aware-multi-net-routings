# Grid size
ROWS = 10
COLS = 10

# 0 = empty, 1 = obstacle
grid = [[0 for _ in range(COLS)] for _ in range(ROWS)]

# Obstacles (blocks on the chip)
obstacles = [(2, 3), (3, 3), (4, 3), (5, 3),
             (5, 6), (6, 6), (7, 6)]

for r, c in obstacles:
    grid[r][c] = 1

start = (0, 0)
target = (9, 9)

# Print the grid
for r in range(ROWS):
    row = ""
    for c in range(COLS):
        if (r, c) == start:
            row += "S "
        elif (r, c) == target:
            row += "T "
        elif grid[r][c] == 1:
            row += "# "
        else:
            row += ". "
    print(row)
    from collections import deque
import heapq
import matplotlib.pyplot as plt
import numpy as np

# ---------- Grid Setup ----------
ROWS = 10
COLS = 10

grid = [[0 for _ in range(COLS)] for _ in range(ROWS)]

obstacles = [(2, 3), (3, 3), (4, 3), (5, 3),
             (5, 6), (6, 6), (7, 6)]

for r, c in obstacles:
    grid[r][c] = 1

start = (0, 0)
target = (9, 9)

congestion = [[0 for _ in range(COLS)] for _ in range(ROWS)]

def get_path(visited, target):
    if target not in visited:
        return None
    path = []
    cell = target
    while cell is not None:
        path.append(cell)
        cell = visited[cell]
    path.reverse()
    return path

# ---------- Lee Algorithm ----------
def lee_routing(start, target):
    queue = deque([start])
    visited = {start: None}
    directions = [(-1, 0), (1, 0), (0, -1), (0, 1)]

    while queue:
        r, c = queue.popleft()
        if (r, c) == target:
            break

        for dr, dc in directions:
            nr, nc = r + dr, c + dc
            if 0 <= nr < ROWS and 0 <= nc < COLS:
                if grid[nr][nc] == 0 and (nr, nc) not in visited:
                    visited[(nr, nc)] = (r, c)
                    queue.append((nr, nc))

    return get_path(visited, target), len(visited)

# ---------- A* Algorithm ----------
def astar_routing(start, target, use_congestion=False):
    def heuristic(cell):
        return abs(cell[0] - target[0]) + abs(cell[1] - target[1])

    open_list = [(heuristic(start), heuristic(start), 0, start)]
    visited = {start: None}
    cost = {start: 0}
    directions = [(-1, 0), (1, 0), (0, -1), (0, 1)]

    while open_list:
        _, _, g, cell = heapq.heappop(open_list)
        if cell == target:
            break

        r, c = cell
        for dr, dc in directions:
            nr, nc = r + dr, c + dc
            neighbour = (nr, nc)

            if 0 <= nr < ROWS and 0 <= nc < COLS and grid[nr][nc] == 0:
                step_cost = 1
                if use_congestion:
                    step_cost += congestion[nr][nc] * 3

                new_cost = g + step_cost
                if neighbour not in cost or new_cost < cost[neighbour]:
                    cost[neighbour] = new_cost
                    visited[neighbour] = cell
                    priority = new_cost + heuristic(neighbour)
                    heapq.heappush(
                        open_list,
                        (priority, heuristic(neighbour), new_cost, neighbour)
                    )

    return get_path(visited, target), len(visited)

# ---------- Phase 1 & 2: Lee vs A* ----------
lee_path, lee_visited = lee_routing(start, target)
print("Lee  -> Path length:", len(lee_path), "| Cells visited:", lee_visited)

astar_path, astar_visited = astar_routing(start, target)
print("A*   -> Path length:", len(astar_path), "| Cells visited:", astar_visited)

# ---------- Phase 3: Multi-Net Routing ----------
print("\nMulti-Net Routing (Congestion-Aware A*)")

nets = [
    ((0, 0), (9, 9)),
    ((0, 9), (9, 0)),
    ((0, 5), (9, 5)),
]

all_paths = []

for i, (net_start, net_target) in enumerate(nets, start=1):
    path, visited = astar_routing(net_start, net_target, use_congestion=True)
    all_paths.append(path)

    print(f"Net {i}: {net_start} -> {net_target} | "
          f"Path length: {len(path)} | Cells visited: {visited}")

    for r, c in path:
        congestion[r][c] += 1

# ---------- Congestion Map ----------
print("\nCongestion Map  (* = 1 wire, X = congestion, # = obstacle)")
congestion_cells = 0

for r in range(ROWS):
    row = ""
    for c in range(COLS):
        if grid[r][c] == 1:
            row += "# "
        elif congestion[r][c] > 1:
            row += "X "
            congestion_cells += 1
        elif congestion[r][c] == 1:
            row += "* "
        else:
            row += ". "
    print(row)

print("\nTotal congestion cells:", congestion_cells)

# ---------- Phase 4A: Routing Diagram ----------
plt.figure(figsize=(7, 6))

# Obstacles
for r, c in obstacles:
    plt.plot(c, r, marker="s", color="black", markersize=18)

colors = ["blue", "green", "red"]

for i, path in enumerate(all_paths, start=1):
    rows_path = [cell[0] for cell in path]
    cols_path = [cell[1] for cell in path]
    plt.plot(cols_path, rows_path, marker="o", linewidth=3,
             markersize=6, color=colors[i - 1], label=f"Net {i}")
    # Start and target
    plt.plot(path[0][1], path[0][0], marker="o", color=colors[i - 1],
             markersize=12, markeredgecolor="black")
    plt.plot(path[-1][1], path[-1][0], marker="X", color=colors[i - 1],
             markersize=12, markeredgecolor="black")

plt.title("Multi-Net Routing Diagram")
plt.xlabel("Column")
plt.ylabel("Row")
plt.xticks(range(COLS))
plt.yticks(range(ROWS))
plt.gca().invert_yaxis()
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig("routing_diagram.png", dpi=200)

# ---------- Phase 4B: Congestion Heatmap ----------
congestion_array = np.array(congestion, dtype=float)

for r, c in obstacles:
    congestion_array[r][c] = -1

plt.figure(figsize=(7, 6))
plt.imshow(congestion_array, cmap="YlOrRd", vmin=-1, vmax=3)

for r in range(ROWS):
    for c in range(COLS):
        if grid[r][c] == 1:
            plt.text(c, r, "#", ha="center", va="center", fontsize=12)
        elif congestion[r][c] > 0:
            plt.text(c, r, str(congestion[r][c]),
                     ha="center", va="center", fontsize=11)

plt.colorbar(label="Number of wires")
plt.title("Congestion Heatmap - Multi-Net Routing")
plt.xlabel("Column")
plt.ylabel("Row")
plt.xticks(range(COLS))
plt.yticks(range(ROWS))
plt.grid(color="gray", linewidth=0.5)
plt.tight_layout()
plt.savefig("congestion_heatmap.png", dpi=200)
plt.show()

print("Saved: routing_diagram.png")
print("Saved: congestion_heatmap.png")