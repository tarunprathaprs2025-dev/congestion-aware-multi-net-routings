import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

# Load dataset
data = pd.read_csv("dataset.csv")

X = data[["cell_density", "net_count", "total_hpwl", "avg_hpwl"]]
y = data["routable"]

# Train final model using all 1000 samples
model = make_pipeline(
    StandardScaler(),
    LogisticRegression(max_iter=1000)
)

model.fit(X, y)

print("ML-Based Routability Prediction")
print("--------------------------------")

# Get new placement details from user
cell_density = float(input("Enter cell density (0.05 to 0.35): "))
net_count = int(input("Enter net count (3 to 10): "))
total_hpwl = float(input("Enter total HPWL: "))

avg_hpwl = total_hpwl / net_count

new_placement = pd.DataFrame([{
    "cell_density": cell_density,
    "net_count": net_count,
    "total_hpwl": total_hpwl,
    "avg_hpwl": avg_hpwl
}])

prediction = model.predict(new_placement)[0]
probability = model.predict_proba(new_placement)[0]

print("\nPlacement Features:")
print("Cell Density:", cell_density)
print("Net Count:", net_count)
print("Total HPWL:", total_hpwl)
print("Average HPWL:", round(avg_hpwl, 2))

print("\nPrediction:")

if prediction == 1:
    print("Routable")
    print("Confidence:", round(probability[1] * 100, 2), "%")
    print("Congestion risk is low. Routing can proceed.")
else:
    print("Not Routable")
    print("Confidence:", round(probability[0] * 100, 2), "%")
    print("Congestion risk is high. Placement should be improved or alternate routing should be used.")