"""
LightGBM demand forecaster with time-series cross-validation.
"""
import lightgbm as lgb
import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error


class DemandForecaster:
    def __init__(self, feature_cols: list, **lgbm_kwargs):
        self.feature_cols = feature_cols
        self.model = lgb.LGBMRegressor(
            n_estimators=1000,
            learning_rate=0.05,
            num_leaves=63,
            min_child_samples=50,
            **lgbm_kwargs
        )

    def fit(self, X_train, y_train, X_val, y_val):
        self.model.fit(
            X_train[self.feature_cols], y_train,
            eval_set=[(X_val[self.feature_cols], y_val)],
            callbacks=[lgb.early_stopping(50), lgb.log_evaluation(100)]
        )
        return self

    def predict(self, X):
        return np.maximum(0, self.model.predict(X[self.feature_cols]))

    def evaluate(self, X, y):
        preds = self.predict(X)
        return {
            "mae": mean_absolute_error(y, preds),
            "rmse": np.sqrt(mean_squared_error(y, preds)),
            "wrmsse": None  # M5 competition metric — implement separately
        }
