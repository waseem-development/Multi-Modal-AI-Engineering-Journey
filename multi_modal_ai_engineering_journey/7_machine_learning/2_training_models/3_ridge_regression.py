# ============================================
# CHAPTER 4: RIDGE REGRESSION
# Hands-On Machine Learning
# ============================================

import numpy as np

from sklearn.linear_model import Ridge, SGDRegressor, RidgeCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline


# ============================================
# 1. PREPARE THE DATA
# ============================================

np.random.seed(42)

m = 100

X = 6 * np.random.rand(m, 1) - 3
y = 0.5 * X**2 + X + 2 + np.random.randn(m, 1)


# ============================================
# 2. RIDGE REGRESSION
# Using Cholesky Solver
# ============================================

print("\n========== RIDGE REGRESSION ==========")

ridge_reg = make_pipeline(
    StandardScaler(),
    Ridge(alpha=0.1, solver="cholesky")
)

ridge_reg.fit(X, y)

print("Prediction:", ridge_reg.predict([[1.5]]))


# ============================================
# 3. RIDGE REGRESSION USING SGD
# ============================================

print("\n========== SGD RIDGE REGRESSION ==========")

sgd_reg = make_pipeline(
    StandardScaler(),
    SGDRegressor(
        penalty="l2",
        alpha=0.1 / m,
        tol=None,
        max_iter=1000,
        eta0=0.01,
        random_state=42
    )
)

sgd_reg.fit(X, y.ravel())

print("Prediction:", sgd_reg.predict([[1.5]]))


# ============================================
# 4. RIDGE REGRESSION WITH CROSS-VALIDATION
# ============================================

print("\n========== RIDGE REGRESSION WITH CV ==========")

ridge_reg = make_pipeline(
    StandardScaler(),
    RidgeCV(alphas=[0.01, 0.1, 1, 10, 100])
)

ridge_reg.fit(X, y)

print("Best alpha:", ridge_reg.named_steps["ridgecv"].alpha_)
print("Prediction:", ridge_reg.predict([[1.5]]))


# ============================================
# 5. COMPARE DIFFERENT ALPHA VALUES
# ============================================

print("\n========== ALPHA COMPARISON ==========")

alphas = [0, 0.1, 1, 10, 100, 1000]

for alpha in alphas:

    ridge_reg = make_pipeline(
        StandardScaler(),
        Ridge(alpha=alpha)
    )

    ridge_reg.fit(X, y)

    model = ridge_reg.named_steps["ridge"]

    print(f"\nAlpha: {alpha}")
    print("Intercept:", model.intercept_)
    print("Coefficients:", model.coef_)


# ============================================
# END OF RIDGE REGRESSION EXPERIMENTS
# ============================================
