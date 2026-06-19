"""
Two-model (T-learner) uplift approach for promo incrementality.
Model T: trained on treated (promo=1) observations.
Model C: trained on control (promo=0) observations.
Uplift = T(x) - C(x) = incremental lift per unit from promotion.
"""
import lightgbm as lgb
import numpy as np
import pandas as pd


class TwoModelUplift:
    def __init__(self, **lgbm_kwargs):
        self.model_t = lgb.LGBMRegressor(**lgbm_kwargs)
        self.model_c = lgb.LGBMRegressor(**lgbm_kwargs)

    def fit(self, X: pd.DataFrame, y: pd.Series, treatment: pd.Series,
            feature_cols: list):
        self.feature_cols = feature_cols
        mask_t = treatment == 1
        mask_c = treatment == 0
        self.model_t.fit(X.loc[mask_t, feature_cols], y[mask_t])
        self.model_c.fit(X.loc[mask_c, feature_cols], y[mask_c])
        return self

    def predict_uplift(self, X: pd.DataFrame) -> np.ndarray:
        """Returns incremental sales units attributable to promotion."""
        pred_t = self.model_t.predict(X[self.feature_cols])
        pred_c = self.model_c.predict(X[self.feature_cols])
        return pred_t - pred_c

    def adjusted_demand_forecast(self, base_forecast: np.ndarray,
                                  uplift: np.ndarray,
                                  is_promoted: np.ndarray) -> np.ndarray:
        """Remove cannibalized demand from promoted SKU forecasts."""
        adjusted = base_forecast.copy()
        adjusted[is_promoted == 1] -= np.maximum(0, uplift[is_promoted == 1])
        return np.maximum(0, adjusted)
