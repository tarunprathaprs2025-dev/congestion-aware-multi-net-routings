import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import confusion_matrix

# Load dataset
data = pd.read_csv("dataset.csv")

X = data[["cell_density", "net_count", "total_hpwl", "avg_hpwl"]]
y = data["routable"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Feature importance using Random Forest
rf_model = RandomForestClassifier(
    n_estimators=200,
    random_state=42
)
rf_model.fit(X_train, y_train)

importance = rf_model.feature_importances_ * 100

plt.figure(figsize=(8, 5))
bars = plt.bar(
    X.columns,
    importance,
    color=["#2e86ab", "#f6ae2d", "#33658a", "#86bbd8"]
)

plt.ylabel("Importance (%)")
plt.title("Feature Importance for Routability Prediction")
plt.grid(axis="y", alpha=0.3)

for bar, value in zip(bars, importance):
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 0.7,
        f"{value:.2f}%",
        ha="center"
    )

plt.tight_layout()
plt.savefig("feature_importance.png", dpi=300)
plt.close()

print("Saved feature_importance.png")

# Confusion matrix using best model: Logistic Regression
best_model = make_pipeline(
    StandardScaler(),
    LogisticRegression(max_iter=1000)
)

best_model.fit(X_train, y_train)
y_pred = best_model.predict(X_test)

cm = confusion_matrix(y_test, y_pred)

print("\nConfusion Matrix:")
print(cm)

plt.figure(figsize=(6, 5))
plt.imshow(cm, cmap="Blues")

plt.colorbar()
plt.xticks([0, 1], ["Not Routable", "Routable"])
plt.yticks([0, 1], ["Not Routable", "Routable"])
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")
plt.title("Confusion Matrix - Logistic Regression")

for i in range(2):
    for j in range(2):
        plt.text(
            j,
            i,
            str(cm[i][j]),
            ha="center",
            va="center",
            fontsize=16,
            color="white" if cm[i][j] > cm.max() / 2 else "black"
        )

plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=300)
plt.close()

print("Saved confusion_matrix.png")