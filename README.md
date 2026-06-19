# Retail Demand Forecasting with Promotion Uplift Modeling

> Hierarchical demand forecasting (store → SKU) with a two-model uplift approach that separates incremental promo-driven sales from cannibalized demand — translated into reorder-point and safety-stock recommendations.

[![Python](https://img.shields.io/badge/python-3.10+-blue.svg)](https://python.org)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Portfolio](https://img.shields.io/badge/portfolio-vasumekala--portfolio.netlify.app-orange)](https://vasumekala-portfolio.netlify.app)

## Business Problem

Retailers run promotions assuming they drive incremental sales, but a large share of "promo sales" would have happened anyway. Demand forecasts that ignore this **overstate promo effect** and lead to overstocking. The challenge is to forecast true baseline demand AND isolate how much of promo volume is genuinely incremental.

## Solution

1. **Demand forecast**: LightGBM with calendar + promo features at store/SKU level
2. **Uplift model**: Two-model (T-learner) approach — one model for promo periods, one for non-promo — the difference is incremental lift
3. **Inventory optimization**: Apply adjusted forecast to reorder-point and safety-stock formulas

## Architecture

```
M5 Walmart Data (store/SKU/day)
         ↓
Lag features + rolling stats + calendar features
         ↓
LightGBM Demand Forecast (hierarchy: store → dept → SKU)
         ↓
Two-Model Uplift (T-learner)
  Model T: promo periods      Model C: non-promo periods
         ↓                           ↓
  Predicted promo sales    Predicted counterfactual sales
         ↓
  Uplift = T(x) - C(x) = Incremental lift
         ↓
Adjusted Forecast → Reorder Point + Safety Stock
```

## Key Components

| Component | Description |
|-----------|-------------|
| `src/forecasting/features.py` | Lag, rolling, and calendar features for M5 |
| `src/forecasting/lgbm_forecast.py` | LightGBM demand forecaster with CV |
| `src/uplift/two_model_uplift.py` | T-learner uplift model |
| `src/uplift/inventory_optimizer.py` | Reorder point + safety stock calculation |

## Dataset

**M5 Forecasting Competition** (Walmart) on Kaggle — 42,840 hierarchical time series across 3,049 products, 10 stores, ~5.5 years of daily sales.

Download: `kaggle competitions download -c m5-forecasting-accuracy`

Place in `data/raw/`.

## Quickstart

```bash
pip install -r requirements.txt

# Feature engineering + training
python src/forecasting/train.py --config configs/config.yaml

# Uplift estimation
python src/uplift/train_uplift.py --config configs/config.yaml

# Inventory recommendations
python src/uplift/recommend.py --sku FOODS_3_090 --store CA_1
```

## Results (TBD)

| Model | MAE | RMSE | WRMSSE |
|-------|-----|------|--------|
| Naive seasonal baseline | — | — | — |
| LightGBM (no promo) | — | — | — |
| LightGBM + uplift adjusted | — | — | — |

## Expected Impact

> "Separating incremental from cannibalized promo sales changes the effective demand forecast by X% for promoted SKUs; applying the adjusted forecast to reorder-point calculations reduces projected overstock by Y units (or $Z in holding cost) across the sample SKU set, based on 95% service level assumption."

## Skills Demonstrated

- Hierarchical time-series forecasting at scale
- Causal uplift modeling (T-learner / persuadables framework)
- Feature engineering for retail time-series (lags, rolling, calendar)
- Inventory optimization (ROP, safety stock)
- Business framing: cost/benefit of forecast improvement

---
*Part of Vasu Mekala's Data Science Portfolio — [vasumekala-portfolio.netlify.app](https://vasumekala-portfolio.netlify.app)*
