
import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression

# 1. Generate nonlinear dataset
np.random.seed(42)

m = 100

X = 6 * np.random.rand(m, 1) - 3

y = 0.5 * X**2 + X + 2 + np.random.randn(m, 1)

# 2. Visualize original dataset
plt.scatter(X, y)
plt.xlabel("X")
plt.ylabel("y")
plt.title("Original Nonlinear Dataset")
plt.grid()
plt.show()

# 3. Transform features into polynomial features
poly_features = PolynomialFeatures(
    degree=2,
    include_bias=False
)

X_poly = poly_features.fit_transform(X)

print("Original X shape:", X.shape)
print("Transformed X shape:", X_poly.shape)
print("First 5 transformed rows:\n", X_poly[:5])

# 4. Train Polynomial Regression model
lin_reg = LinearRegression()

lin_reg.fit(X_poly, y)

# 5. Display learned parameters
print("\nPolynomial Regression Results")
print("Intercept:", lin_reg.intercept_)
print("Coefficients:", lin_reg.coef_)

# 6. Train a normal Linear Regression model for comparison
linear_reg = LinearRegression()
linear_reg.fit(X, y)

# 7. Generate new X values for smooth prediction curves
X_new = np.linspace(-3, 3, 100).reshape(100, 1)

# Predictions from normal Linear Regression
y_linear = linear_reg.predict(X_new)

# Transform new X values before polynomial prediction
X_new_poly = poly_features.transform(X_new)

# Predictions from Polynomial Regression
y_poly = lin_reg.predict(X_new_poly)

# 8. Plot both models
plt.scatter(X, y, label="Training Data")

plt.plot(
    X_new,
    y_linear,
    label="Linear Regression"
)

plt.plot(
    X_new,
    y_poly,
    label="Polynomial Regression"
)

plt.xlabel("X")
plt.ylabel("y")
plt.title("Linear vs Polynomial Regression")
plt.legend()
plt.grid()
plt.show()


# 9. Learning Curves
from sklearn.model_selection import learning_curve
from sklearn.linear_model import LinearRegression
import numpy as np
import matplotlib.pyplot as plt

train_sizes, train_scores, valid_scores = learning_curve(
    LinearRegression(),
    X,
    y,
    train_sizes=np.linspace(0.01, 1.0, 40),
    cv=5,
    scoring="neg_root_mean_squared_error"
)

# Convert negative scores into positive errors
train_errors = -train_scores.mean(axis=1)
valid_errors = -valid_scores.mean(axis=1)

# Plot learning curves
plt.plot(train_sizes, train_errors, label="Training Error")
plt.plot(train_sizes, valid_errors, label="Validation Error")

plt.xlabel("Training Set Size")
plt.ylabel("RMSE")
plt.title("Learning Curves")
plt.legend()
plt.grid()
plt.show()


# 10. Overfitting vs Underfitting
from sklearn.pipeline import make_pipeline

# Create a degree-10 polynomial regression model
polynomial_regression = make_pipeline(
    PolynomialFeatures(degree=10, include_bias=False),
    LinearRegression()
)

# Generate learning curves
train_sizes, train_scores, valid_scores = learning_curve(
    polynomial_regression,
    X,
    y,
    train_sizes=np.linspace(0.01, 1.0, 40),
    cv=5,
    scoring="neg_root_mean_squared_error"
)

# Calculate positive RMSE values
train_errors = -train_scores.mean(axis=1)
valid_errors = -valid_scores.mean(axis=1)

# Plot learning curves
plt.plot(train_sizes, train_errors, label="Training Error")
plt.plot(train_sizes, valid_errors, label="Validation Error")

plt.xlabel("Training Set Size")
plt.ylabel("RMSE")
plt.title("Learning Curves: Degree 10 Polynomial")
plt.legend()
plt.grid()
plt.show()