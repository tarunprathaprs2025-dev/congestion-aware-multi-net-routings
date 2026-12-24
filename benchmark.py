import random
import time
import heapq
from collections import deque
import matplotlib.pyplot as plt

ROWS = 50
COLS = 50
START = (0, 0)
TARGET = (49, 49)

def make_grid(seed):
    random.seed(seed)
    grid = [[1 if random.random() < 0.15 else 0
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

print("Test | Lee Path | Lee Visited | Lee Time(ms) | "
      "A* Path | A* Visited | A* Time(ms)")
print("-" * 90)

lee_visited_list = []
astar_visited_list = []
lee_time_list = []
astar_time_list = []
successful = 0

for seed in range(1, 11):
    grid = make_grid(seed)

    start_time = time.perf_counter()
    lee_path, lee_visited = lee_routing(grid)
    lee_time = (time.perf_counter() - start_time) * 1000

    start_time = time.perf_counter()
    astar_path, astar_visited = astar_routing(grid)
    astar_time = (time.perf_counter() - start_time) * 1000

    print(f"{seed:4} | {lee_path} | {lee_visited} | {lee_time:.2f} | "
          f"{astar_path} | {astar_visited} | {astar_time:.2f}")

    if lee_path is not None and astar_path is not None:
        successful += 1
        lee_visited_list.append(lee_visited)
        astar_visited_list.append(astar_visited)
        lee_time_list.append(lee_time)
        astar_time_list.append(astar_time)

avg_lee_visited = sum(lee_visited_list) / successful
avg_astar_visited = sum(astar_visited_list) / successful
avg_lee_time = sum(lee_time_list) / successful
avg_astar_time = sum(astar_time_list) / successful
reduction = (1 - avg_astar_visited / avg_lee_visited) * 100

print("-" * 90)
print("Successful tests:", successful, "/ 10")
print("Average Lee cells visited:", avg_lee_visited)
print("Average A* cells visited:", avg_astar_visited)
print("Average Lee time (ms):", round(avg_lee_time, 2))
print("Average A* time (ms):", round(avg_astar_time, 2))
print(f"A* visited {reduction:.1f}% fewer cells than Lee")

# ---------- Benchmark Chart ----------
tests = list(range(1, successful + 1))
x = range(successful)
width = 0.35

plt.figure(figsize=(10, 6))
plt.bar([i - width / 2 for i in x], lee_visited_list,
        width=width, label="Lee Algorithm", color="steelblue")
plt.bar([i + width / 2 for i in x], astar_visited_list,
        width=width, label="A* Algorithm", color="darkorange")

plt.xlabel("Test Case (50x50 grid, 15% obstacles)")
plt.ylabel("Cells Visited")
plt.title("Lee vs A* - Cells Visited Comparison")
plt.xticks(list(x), tests)
plt.legend()
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig("benchmark_chart.png", dpi=200)
plt.show()

print("Saved: benchmark_chart.png")
