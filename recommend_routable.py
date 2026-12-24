import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

# Load dataset and train final model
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

print("Routability Prediction with Recommendation")
print("------------------------------------------")

cell_density = float(input("Enter cell density (0.05 to 0.35): "))
net_count = int(input("Enter net count (3 to 10): "))
total_hpwl = float(input("Enter total HPWL: "))

probability = routable_probability(
    cell_density,
    net_count,
    total_hpwl
)

print("\nOriginal Placement:")
print("Cell Density:", cell_density)
print("Net Count:", net_count)
print("Total HPWL:", total_hpwl)
print("Average HPWL:", round(total_hpwl / net_count, 2))
print("Routable Probability:", round(probability * 100, 2), "%")

if probability >= 0.80:
    print("\nPrediction: Routable")
    print("Congestion risk is low. Routing can proceed.")

else:
    if probability >= 0.50:
        print("\nPrediction: Routable, but confidence is low")
    else:
        print("\nPrediction: Not Routable")

    print("Searching for nearby routable values...")

    recommendations = []

    # Net count is fixed because it comes from the design.
    # Only cell density and HPWL are reduced.
    # Realistic limits are used so recommendations are practical.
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
                # Smaller change gets smaller cost
                change_cost = (
                    abs(cell_density - density) / 0.30
                    + abs(total_hpwl - hpwl) / 150
                )

                recommendations.append((
                    change_cost,
                    round(density, 2),
                    net_count,
                    hpwl,
                    new_probability
                ))

            hpwl -= 5

        density -= 0.01

    recommendations.sort()

    print("\nRecommended Nearby Routable Values:")

    if recommendations:
        for i, recommendation in enumerate(recommendations[:3], start=1):
            _, new_density, new_net_count, new_hpwl, new_probability = recommendation

            print(f"\nOption {i}:")
            print("Cell Density:", new_density)
            print("Net Count:", new_net_count)
            print("Total HPWL:", new_hpwl)
            print("Average HPWL:", round(new_hpwl / new_net_count, 2))
            print(
                "Routable Probability:",
                round(new_probability * 100, 2),
                "%"
            )
    else:
        print("No nearby routable values found.")
        print("Placement needs major improvement.")