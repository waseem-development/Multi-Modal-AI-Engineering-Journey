"""
Chapter 4: Logistic Regression
Binary classification: predict whether an Iris flower is Virginica.

Run:
    python3 7_logistic_regression.py
"""

import numpy as np
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.model_selection import train_test_split


# 1. Load Iris and use petal width as the single feature.
iris = load_iris(as_frame=True)
X = iris.data[["petal width (cm)"]].values
y = (iris.target == 2)  # Virginica = 1, Setosa/Versicolor = 0

# 2. Split the data.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

# 3. Train Logistic Regression.
log_reg = LogisticRegression(random_state=42)
log_reg.fit(X_train, y_train)

# 4. Evaluate.
y_pred = log_reg.predict(X_test)
print("=== Logistic Regression: Virginica vs Not Virginica ===")
print(f"Accuracy: {accuracy_score(y_test, y_pred):.3f}")
print("\nConfusion matrix:")
print(confusion_matrix(y_test, y_pred))
print("\nClassification report:")
print(classification_report(y_test, y_pred, target_names=["Not Virginica", "Virginica"]))

# 5. Inspect predicted probabilities and the decision boundary.
X_new = np.linspace(X.min(), X.max(), 500).reshape(-1, 1)
probabilities = log_reg.predict_proba(X_new)
decision_boundary = X_new[probabilities[:, 1] >= 0.5][0, 0]

print(f"\nDecision boundary: approximately {decision_boundary:.3f} cm")
print("\nPredictions for petal widths 1.7 cm and 1.5 cm:")
samples = np.array([[1.7], [1.5]])
sample_probabilities = log_reg.predict_proba(samples)
sample_predictions = log_reg.predict(samples)

for width, prediction, probs in zip(
    samples.ravel(), sample_predictions, sample_probabilities
):
    label = "Virginica" if prediction else "Not Virginica"
    print(
        f"Petal width {width:.1f} cm -> {label}; "
        f"P(Not Virginica)={probs[0]:.3f}, P(Virginica)={probs[1]:.3f}"
    )

# 6. Optional: visualize the sigmoid probability curve.
try:
    import matplotlib.pyplot as plt

    plt.figure(figsize=(9, 5))
    plt.scatter(
        X[y == 0], y[y == 0].astype(int),
        label="Not Virginica", alpha=0.65
    )
    plt.scatter(
        X[y == 1], y[y == 1].astype(int),
        label="Virginica", alpha=0.65
    )
    plt.plot(X_new, probabilities[:, 1], color="black",
             label="Predicted P(Virginica)")
    plt.axvline(decision_boundary, color="red", linestyle="--",
                label=f"Decision boundary = {decision_boundary:.2f} cm")
    plt.axhline(0.5, color="gray", linestyle=":")
    plt.xlabel("Petal width (cm)")
    plt.ylabel("Class / predicted probability")
    plt.title("Logistic Regression on the Iris Dataset")
    plt.legend()
    plt.tight_layout()
    plt.show()
except ImportError:
    print("\nMatplotlib is not installed, so the plot was skipped.")
