import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score

# Load dataset
data = pd.read_csv("dataset.csv")

X = data[["cell_density", "net_count", "total_hpwl", "avg_hpwl"]]
y = data["routable"]

# Same train-test split for all models
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

models = {
    "Logistic Regression": make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=1000)
    ),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        random_state=42
    )
}

results = {}

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred) * 100
    results[name] = round(accuracy, 2)
    print(name, ":", round(accuracy, 2), "%")

best_model = max(results, key=results.get)
print("\nBest Model:", best_model)
print("Best Accuracy:", results[best_model], "%")

# Create comparison chart
plt.figure(figsize=(8, 5))
bars = plt.bar(
    results.keys(),
    results.values(),
    color=["#2e86ab", "#f6ae2d", "#33658a"]
)

plt.ylabel("Accuracy (%)")
plt.title("ML Model Comparison for Routability Prediction")
plt.ylim(0, 100)
plt.grid(axis="y", alpha=0.3)

for bar, accuracy in zip(bars, results.values()):
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 1,
        f"{accuracy}%",
        ha="center"
    )

plt.tight_layout()
plt.savefig("model_comparison.png", dpi=300)
plt.show()

print("\nChart saved as model_comparison.png")