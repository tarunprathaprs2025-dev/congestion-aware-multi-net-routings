import random
import heapq
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

ROWS = 20
COLS = 20
CONGESTION_PENALTY = 3
CONGESTION_THRESHOLD = 8

# Train ML model
data = pd.read_csv("dataset.csv")

X = data[["cell_density", "net_count", "total_hpwl", "avg_hpwl"]]
y = data["routable"]

model = make_pipeline(
    StandardScaler(),
    LogisticRegression(max_iter=1000)
)

model.fit(X, y)

def routable_probability(cell_density, net_count, total_hpwl):
    placement = pd.DataFrame([{
        "cell_density": cell_density,
        "net_count": net_count,
        "total_hpwl": total_hpwl,
        "avg_hpwl": total_hpwl / net_count
    }])

    return model.predict_proba(placement)[0][1]

def astar(grid, start, target, congestion):
    def heuristic(cell):
        return abs(cell[0] - target[0]) + abs(cell[1] - target[1])

    open_list = [(heuristic(start), heuristic(start), 0, start)]
    came_from = {start: None}
    cost_so_far = {start: 0}
    closed = set()

    while open_list:
        _, _, current_cost, cell = heapq.heappop(open_list)

        if cell in closed:
            continue

        closed.add(cell)

        if cell == target:
            break

        row, col = cell

        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            neighbour = (row + dr, col + dc)
            nr, nc = neighbour

            if 0 <= nr < ROWS and 0 <= nc < COLS and grid[nr][nc] == 0:
                # Alternate routing cost:
                # path length + congestion penalty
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
                        (
                            new_cost + heuristic(neighbour),
                            heuristic(neighbour),
                            new_cost,
                            neighbour
                        )
                    )

    if target not in came_from:
        return None

    path = []
    cell = target

    while cell is not None:
        path.append(cell)
        cell = came_from[cell]

    return path[::-1]

print("ML + Congestion-Aware Routing Final Demo")
print("----------------------------------------")

cell_density = float(input("Enter cell density (0.05 to 0.35): "))
net_count = int(input("Enter net count (3 to 10): "))

# Fixed seed so demo result is reproducible
random.seed(10)

# Create placement grid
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
    total_hpwl += abs(start[0] - target[0]) + abs(start[1] - target[1])

avg_hpwl = total_hpwl / net_count

print("\nPlacement Features:")
print("Cell Density:", cell_density)
print("Net Count:", net_count)
print("Total HPWL:", total_hpwl)
print("Average HPWL:", round(avg_hpwl, 2))

# ML prediction before routing
probability = routable_probability(
    cell_density,
    net_count,
    total_hpwl
)

predicted_routable = probability >= 0.50

print("\nML Prediction Before Routing:")
print("Routable Probability:", round(probability * 100, 2), "%")
print("Prediction:", "Routable" if predicted_routable else "Not Routable")

# Recommendation if confidence is low
if probability < 0.80:
    print("\nSearching for nearby routable values...")

    recommendations = []
    min_density = max(0.05, cell_density - 0.10)
    min_total_hpwl = max(net_count * 8, total_hpwl * 0.60)

    density = cell_density

    while density >= min_density:
        hpwl = total_hpwl

        while hpwl >= min_total_hpwl:
            new_probability = routable_probability(
                round(density, 2),
                net_count,
                hpwl
            )

            if new_probability >= 0.80:
                change_cost = (
                    abs(cell_density - density) / 0.30
                    + abs(total_hpwl - hpwl) / 150
                )

                recommendations.append((
                    change_cost,
                    round(density, 2),
                    hpwl,
                    new_probability
                ))

            hpwl -= 5

        density -= 0.01

    recommendations.sort()

    if recommendations:
        _, new_density, new_hpwl, new_probability = recommendations[0]

        print("Recommended Cell Density:", new_density)
        print("Recommended Net Count:", net_count)
        print("Recommended Total HPWL:", new_hpwl)
        print(
            "Recommended Routable Probability:",
            round(new_probability * 100, 2),
            "%"
        )
    else:
        print("No nearby routable values found.")
        print("Placement needs major improvement.")

# Actual routing using congestion-aware A*
print("\nStarting Congestion-Aware A* Routing...")

congestion = [[0] * COLS for _ in range(ROWS)]
successful_nets = 0

for i, (start, target) in enumerate(nets, start=1):
    path = astar(grid, start, target, congestion)

    if path:
        successful_nets += 1
        print(f"Net {i}: Routed, path length = {len(path) - 1}")

        for row, col in path:
            congestion[row][col] += 1
    else:
        print(f"Net {i}: Routing failed")

congestion_cells = sum(
    1
    for row in range(ROWS)
    for col in range(COLS)
    if congestion[row][col] > 1
)

actual_routable = (
    successful_nets == net_count
    and congestion_cells <= CONGESTION_THRESHOLD
)

print("\nActual Routing Result:")
print("Successful Nets:", successful_nets, "/", net_count)
print("Congestion Cells:", congestion_cells)
print("Actual Result:", "Routable" if actual_routable else "Not Routable")

print("\nPrediction Check:")

if predicted_routable == actual_routable:
    print("ML prediction was correct.")
else:
    print("ML prediction was incorrect.")