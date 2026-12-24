import random
import heapq
from collections import deque
import matplotlib.pyplot as plt

ROWS = 50
COLS = 50
START = (0, 0)
TARGET = (49, 49)
DENSITIES = [0.15, 0.25, 0.35]

def make_grid(seed, density):
    random.seed(seed)
    grid = [[1 if random.random() < density else 0
             for _ in range(COLS)] for _ in range(ROWS)]
    grid[START[0]][START[1]] = 0
    grid[TARGET[0]][TARGET[1]] = 0
    return grid

def path_length(visited):
    if TARGET not in visited:
        return None
    length = 0
    cell = TARGET
    while cell is not None:
        length += 1
        cell = visited[cell]
    return length

def lee_routing(grid):
    queue = deque([START])
    visited = {START: None}

    while queue:
        r, c = queue.popleft()
        if (r, c) == TARGET:
            break
        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            nr, nc = r + dr, c + dc
            if 0 <= nr < ROWS and 0 <= nc < COLS:
                if grid[nr][nc] == 0 and (nr, nc) not in visited:
                    visited[(nr, nc)] = (r, c)
                    queue.append((nr, nc))

    return path_length(visited), len(visited)

def astar_routing(grid):
    def heuristic(cell):
        return abs(cell[0] - TARGET[0]) + abs(cell[1] - TARGET[1])

    open_list = [(heuristic(START), heuristic(START), 0, START)]
    visited = {START: None}
    cost = {START: 0}

    while open_list:
        _, _, g, cell = heapq.heappop(open_list)
        if cell == TARGET:
            break

        r, c = cell
        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            nr, nc = r + dr, c + dc
            neighbour = (nr, nc)

            if 0 <= nr < ROWS and 0 <= nc < COLS and grid[nr][nc] == 0:
                new_cost = g + 1
                if neighbour not in cost or new_cost < cost[neighbour]:
                    cost[neighbour] = new_cost
                    visited[neighbour] = cell
                    priority = new_cost + heuristic(neighbour)
                    heapq.heappush(
                        open_list,
                        (priority, heuristic(neighbour), new_cost, neighbour)
                    )

    return path_length(visited), len(visited)

results = []

print("Density | Success | Lee Visited | A* Visited | A* Reduction")
print("-" * 65)

for density in DENSITIES:
    lee_list = []
    astar_list = []
    successful = 0

    for seed in range(1, 11):
        grid = make_grid(seed, density)
        lee_path, lee_visited = lee_routing(grid)
        astar_path, astar_visited = astar_routing(grid)

        if lee_path is not None and astar_path is not None:
            successful += 1
            lee_list.append(lee_visited)
            astar_list.append(astar_visited)

    if successful > 0:
        avg_lee = sum(lee_list) / successful
        avg_astar = sum(astar_list) / successful
        reduction = (1 - avg_astar / avg_lee) * 100
    else:
        avg_lee = 0
        avg_astar = 0
        reduction = 0

    results.append((density, successful, avg_lee, avg_astar, reduction))
    print(f"{density*100:.0f}% | {successful}/10 | {avg_lee:.1f} | "
          f"{avg_astar:.1f} | {reduction:.1f}%")

# ---------- Chart ----------
labels = [f"{d*100:.0f}%\n({s}/10 success)" for d, s, _, _, _ in results]
lee_values = [r[2] for r in results]
astar_values = [r[3] for r in results]

x = range(len(labels))
width = 0.35

plt.figure(figsize=(9, 6))
bars1 = plt.bar([i - width / 2 for i in x], lee_values,
                width=width, label="Lee Algorithm", color="steelblue")
bars2 = plt.bar([i + width / 2 for i in x], astar_values,
                width=width, label="A* Algorithm", color="darkorange")

for bars in [bars1, bars2]:
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width() / 2, height + 40,
                 f"{height:.0f}", ha="center", va="bottom", fontsize=11)

plt.xlabel("Obstacle Density (50x50 grid, 10 test cases each)")
plt.ylabel("Average Cells Visited")
plt.title("Effect of Obstacle Density on Lee vs A*")
plt.xticks(list(x), labels)
plt.legend()
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig("density_chart.png", dpi=200)
plt.show()

print("Saved: density_chart.png")