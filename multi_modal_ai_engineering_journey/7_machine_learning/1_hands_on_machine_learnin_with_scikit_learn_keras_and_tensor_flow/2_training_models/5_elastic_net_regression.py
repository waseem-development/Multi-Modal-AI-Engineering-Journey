
# ============================================
# CHAPTER 4: ELASTIC NET REGRESSION
# ============================================

import numpy as np

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import ElasticNet

# 1. Generate dataset
np.random.seed(42)

m = 100

X = 6 * np.random.rand(m, 1) - 3
y = 0.5 * X**2 + X + 2 + np.random.randn(m, 1)

# 2. Create Elastic Net model
elastic_net = make_pipeline(
    StandardScaler(),
    ElasticNet(
        alpha=0.1,
        l1_ratio=0.5
    )
)

# 3. Train model
elastic_net.fit(X, y)

# 4. Make prediction
print("Prediction:", elastic_net.predict([[1.5]]))
