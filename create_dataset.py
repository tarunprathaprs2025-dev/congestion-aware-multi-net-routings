import random
import heapq
import csv

ROWS = 20
COLS = 20
NUM_SAMPLES = 1000
CONGESTION_PENALTY = 3
CONGESTION_THRESHOLD = 8

def astar(grid, start, target, congestion):
    def heuristic(cell):
        return abs(cell[0] - target[0]) + abs(cell[1] - target[1])

    open_list = [(heuristic(start), 0, start)]
    came_from = {start: None}
    cost_so_far = {start: 0}

    while open_list:
        _, current_cost, cell = heapq.heappop(open_list)

        if cell == target:
            break

        if current_cost > cost_so_far.get(cell, float("inf")):
            continue

        row, col = cell

        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            neighbour = (row + dr, col + dc)
            nr, nc = neighbour

            if 0 <= nr < ROWS and 0 <= nc < COLS and grid[nr][nc] == 0:
                new_cost = (
                    current_cost
                    + 1
                    + CONGESTION_PENALTY * congestion[nr][nc]
                )

                if neighbour not in cost_so_far or new_cost < cost_so_far[neighbour]:
                    cost_so_far[neighbour] = new_cost
                    came_from[neighbour] = cell
                    heapq.heappush(
                        open_list,
                        (new_cost + heuristic(neighbour), new_cost, neighbour)
                    )

    if target not in came_from:
        return None

    path = []
    cell = target

    while cell is not None:
        path.append(cell)
        cell = came_from[cell]

    return path[::-1]

random.seed(42)
dataset = []

for sample in range(NUM_SAMPLES):
    cell_density = round(random.uniform(0.05, 0.35), 4)
    net_count = random.randint(3, 10)

    grid = [
        [1 if random.random() < cell_density else 0 for _ in range(COLS)]
        for _ in range(ROWS)
    ]

    empty_cells = [
        (row, col)
        for row in range(ROWS)
        for col in range(COLS)
        if grid[row][col] == 0
    ]

    nets = []
    total_hpwl = 0

    for _ in range(net_count):
        start, target = random.sample(empty_cells, 2)
        nets.append((start, target))

        hpwl = abs(start[0] - target[0]) + abs(start[1] - target[1])
        total_hpwl += hpwl

    congestion = [[0] * COLS for _ in range(ROWS)]
    successful_nets = 0

    for start, target in nets:
        path = astar(grid, start, target, congestion)

        if path:
            successful_nets += 1

            for row, col in path:
                congestion[row][col] += 1

    congestion_cells = sum(
        1
        for row in range(ROWS)
        for col in range(COLS)
        if congestion[row][col] > 1
    )

    routable = 1 if (
        successful_nets == net_count
        and congestion_cells <= CONGESTION_THRESHOLD
    ) else 0

    avg_hpwl = round(total_hpwl / net_count, 2)

    dataset.append([
        cell_density,
        net_count,
        total_hpwl,
        avg_hpwl,
        routable
    ])

with open("dataset.csv", "w", newline="") as file:
    writer = csv.writer(file)
    writer.writerow([
        "cell_density",
        "net_count",
        "total_hpwl",
        "avg_hpwl",
        "routable"
    ])
    writer.writerows(dataset)

routable_count = sum(row[4] for row in dataset)
not_routable_count = NUM_SAMPLES - routable_count

print("Dataset created successfully")
print("Total samples:", NUM_SAMPLES)
print("Routable:", routable_count)
print("Not routable:", not_routable_count)
print("Saved as dataset.csv")