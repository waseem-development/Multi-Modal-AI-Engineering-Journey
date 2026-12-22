# ============================================
# CHAPTER 4: EARLY STOPPING
# Hands-On Machine Learning
# ============================================

import numpy as np

from copy import deepcopy

from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import SGDRegressor
from sklearn.model_selection import train_test_split


# ============================================
# 1. GENERATE THE DATASET
# ============================================

np.random.seed(42)

m = 100

X = 6 * np.random.rand(m, 1) - 3

y = 0.5 * X**2 + X + 2 + np.random.randn(m, 1)


# ============================================
# 2. SPLIT TRAINING AND VALIDATION DATA
# ============================================

X_train, X_valid, y_train, y_valid = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


# ============================================
# 3. POLYNOMIAL FEATURE PREPROCESSING
# ============================================

preprocessing = make_pipeline(
    PolynomialFeatures(degree=90, include_bias=False),
    StandardScaler()
)

X_train_prep = preprocessing.fit_transform(X_train)

X_valid_prep = preprocessing.transform(X_valid)


# ============================================
# 4. CREATE SGD REGRESSION MODEL
# ============================================

sgd_reg = SGDRegressor(
    penalty=None,
    eta0=0.002,
    random_state=42
)


# ============================================
# 5. EARLY STOPPING
# ============================================

n_epochs = 500

best_valid_rmse = float("inf")

best_model = None

for epoch in range(n_epochs):

    # Train for one epoch
    sgd_reg.partial_fit(X_train_prep, y_train.ravel())

    # Predict validation data
    y_valid_predict = sgd_reg.predict(X_valid_prep)

    # Calculate validation RMSE
    val_error = np.sqrt(
        mean_squared_error(y_valid, y_valid_predict)
    )

    # Save the best model
    if val_error < best_valid_rmse:

        best_valid_rmse = val_error

        best_model = deepcopy(sgd_reg)

        best_epoch = epoch + 1


# ============================================
# 6. DISPLAY RESULTS
# ============================================

print("\n========== EARLY STOPPING RESULTS ==========")

print("Best Epoch:", best_epoch)

print("Best Validation RMSE:", best_valid_rmse)

print("Best Model:", best_model)

print("\nPrediction using best model:")

print(best_model.predict(X_valid_prep[:5]))
