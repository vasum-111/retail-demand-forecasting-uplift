"""
Reorder point and safety stock calculation using adjusted demand forecast.
"""
import numpy as np


def reorder_point(mean_demand: float, demand_std: float,
                  lead_time_days: int, service_level_z: float = 1.645) -> float:
    """
    ROP = (mean_demand * lead_time) + (z * demand_std * sqrt(lead_time))
    Default z=1.645 targets 95% service level.
    """
    return (mean_demand * lead_time_days) + \
           (service_level_z * demand_std * np.sqrt(lead_time_days))


def safety_stock(demand_std: float, lead_time_days: int,
                 service_level_z: float = 1.645) -> float:
    return service_level_z * demand_std * np.sqrt(lead_time_days)


def holding_cost_reduction(baseline_overstock: float,
                           adjusted_overstock: float,
                           holding_cost_per_unit: float) -> float:
    """Estimated $ savings from applying adjusted forecast to replenishment."""
    return (baseline_overstock - adjusted_overstock) * holding_cost_per_unit
