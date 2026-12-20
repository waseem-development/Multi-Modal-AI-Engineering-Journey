import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import add_dummy_feature
from sklearn.linear_model import LinearRegression

# 1. Generate a dataset
np.random.seed(42)

m = 100
X = 2 * np.random.rand(m, 1)
y = 4 + 3 * X + np.random.randn(m, 1)

# 2. Add the bias feature
X_b = add_dummy_feature(X)

# 3. Train using the Normal Equation
theta_best = (
    np.linalg.inv(X_b.T @ X_b)
    @ X_b.T
    @ y
)

print("Normal Equation Parameters:")
print(theta_best)

# 4. Make predictions using NumPy
X_new = np.array([[0], [2]])
X_new_b = add_dummy_feature(X_new)

y_predict = X_new_b @ theta_best

print("\nNumPy Predictions:")
print(y_predict)

# 5. Train using Scikit-Learn
lin_reg = LinearRegression()
lin_reg.fit(X, y)

print("\nScikit-Learn Parameters:")
print("Bias:", lin_reg.intercept_)
print("Weights:", lin_reg.coef_)

# 6. Make predictions using Scikit-Learn
print("\nScikit-Learn Predictions:")
print(lin_reg.predict(X_new))

# 7. Visualize the results
plt.scatter(X, y, label="Training data")
plt.plot(X_new, y_predict, "r-", label="Regression line")

plt.xlabel("X")
plt.ylabel("y")
plt.title("Linear Regression using Normal Equation")
plt.legend()
plt.grid()

plt.show()
