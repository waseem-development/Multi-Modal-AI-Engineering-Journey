"""
Chapter 4: Softmax Regression
Multiclass classification: classify Iris flowers into 3 species.

Run:
    python3 8_softmax_regression.py
"""

import numpy as np
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.model_selection import train_test_split


# 1. Load Iris and use petal length and petal width.
iris = load_iris(as_frame=True)
X = iris.data[["petal length (cm)", "petal width (cm)"]].values
y = iris.target

# 2. Split the data.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

# 3. Train multinomial Logistic Regression (Softmax Regression).
softmax_reg = LogisticRegression(
    C=30,
    random_state=42,
    max_iter=1000
)
softmax_reg.fit(X_train, y_train)

# 4. Evaluate.
y_pred = softmax_reg.predict(X_test)
print("=== Softmax Regression: 3 Iris Classes ===")
print(f"Accuracy: {accuracy_score(y_test, y_pred):.3f}")
print("\nConfusion matrix:")
print(confusion_matrix(y_test, y_pred))
print("\nClassification report:")
print(classification_report(y_test, y_pred, target_names=iris.target_names))

# 5. Predict the class and probabilities for a new flower.
new_flower = np.array([[5.0, 2.0]])  # petal length=5 cm, width=2 cm
predicted_class = softmax_reg.predict(new_flower)[0]
class_probabilities = softmax_reg.predict_proba(new_flower)[0]

print("\nNew flower: petal length=5.0 cm, petal width=2.0 cm")
print(f"Predicted class: {iris.target_names[predicted_class]}")
print("Class probabilities:")
for class_name, probability in zip(iris.target_names, class_probabilities):
    print(f"  {class_name:12s}: {probability:.3f}")

print(f"\nProbability sum: {class_probabilities.sum():.3f}")
print(
    "Cross-Entropy for this one example, if its true class were "
    f"{iris.target_names[2]}: {-np.log(max(class_probabilities[2], 1e-15)):.3f}"
)

# 6. Optional: visualize the decision regions in 2D.
try:
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    x_min, x_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
    y_min, y_max = X[:, 1].min() - 0.5, X[:, 1].max() + 0.5
    xx, yy = np.meshgrid(
        np.linspace(x_min, x_max, 300),
        np.linspace(y_min, y_max, 300)
    )
    grid = np.c_[xx.ravel(), yy.ravel()]
    regions = softmax_reg.predict(grid).reshape(xx.shape)

    cmap = ListedColormap(["#f7c9c9", "#c9e8d0", "#cbd9f7"])
    plt.figure(figsize=(9, 6))
    plt.contourf(xx, yy, regions, alpha=0.45, cmap=cmap)
    scatter = plt.scatter(
        X[:, 0], X[:, 1], c=y, cmap=ListedColormap(["#b22222", "#228b22", "#1e40af"]),
        edgecolor="black", s=35
    )
    plt.xlabel("Petal length (cm)")
    plt.ylabel("Petal width (cm)")
    plt.title("Softmax Regression Decision Regions")
    plt.legend(
        handles=scatter.legend_elements()[0],
        labels=list(iris.target_names),
        title="Actual species"
    )
    plt.tight_layout()
    plt.show()
except ImportError:
    print("\nMatplotlib is not installed, so the plot was skipped.")
