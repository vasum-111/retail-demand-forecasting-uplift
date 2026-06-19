"""
Feature engineering for M5 Forecasting dataset (Walmart).
Builds lag features, rolling stats, and calendar/promo features.
"""
import pandas as pd
import numpy as np


LAG_DAYS = [7, 14, 28, 56]
ROLL_WINDOWS = [7, 28]


def add_lag_features(df: pd.DataFrame, target_col: str = "sales") -> pd.DataFrame:
    df = df.copy()
    for lag in LAG_DAYS:
        df[f"lag_{lag}"] = df.groupby(["store_id", "item_id"])[target_col].shift(lag)
    return df


def add_rolling_features(df: pd.DataFrame, target_col: str = "sales") -> pd.DataFrame:
    df = df.copy()
    for window in ROLL_WINDOWS:
        shifted = df.groupby(["store_id", "item_id"])[target_col].shift(1)
        df[f"roll_mean_{window}"] = shifted.rolling(window).mean().values
        df[f"roll_std_{window}"] = shifted.rolling(window).std().values
    return df


def add_calendar_features(df: pd.DataFrame, date_col: str = "date") -> pd.DataFrame:
    df = df.copy()
    dt = pd.to_datetime(df[date_col])
    df["day_of_week"] = dt.dt.dayofweek
    df["day_of_month"] = dt.dt.day
    df["week_of_year"] = dt.dt.isocalendar().week.astype(int)
    df["month"] = dt.dt.month
    df["is_weekend"] = (dt.dt.dayofweek >= 5).astype(int)
    return df
