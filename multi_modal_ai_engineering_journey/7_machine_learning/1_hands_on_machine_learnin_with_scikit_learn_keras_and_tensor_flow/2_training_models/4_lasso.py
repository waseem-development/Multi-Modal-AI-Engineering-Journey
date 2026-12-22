# ============================================
# CHAPTER 4: LASSO REGRESSION
# ============================================

import numpy as np

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Lasso

# 1. Generate dataset
np.random.seed(42)

m = 100

X = 6 * np.random.rand(m, 1) - 3
y = 0.5 * X**2 + X + 2 + np.random.randn(m, 1)

# 2. Create Lasso Regression model
lasso_reg = make_pipeline(
    StandardScaler(),
    Lasso(alpha=0.1)
)

# 3. Train model
lasso_reg.fit(X, y)

# 4. Make prediction
print("Prediction:", lasso_reg.predict([[1.5]]))
