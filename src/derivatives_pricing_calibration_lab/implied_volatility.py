from __future__ import annotations

from dataclasses import replace

from scipy.optimize import brentq

from .black_scholes import price_option_black_scholes
from .models import OptionSpec


def implied_volatility(
    market_price: float,
    option: OptionSpec,
    lower_bound: float = 1e-4,
    upper_bound: float = 5.0,
) -> float:
    option.validate()
    if market_price <= 0:
        raise ValueError("market_price must be positive.")

    intrinsic_lower_bound = price_option_black_scholes(replace(option, volatility=lower_bound))
    if market_price < intrinsic_lower_bound:
        raise ValueError("market_price is below the no-arbitrage lower bound.")

    def objective(volatility: float) -> float:
        candidate = replace(option, volatility=volatility)
        return price_option_black_scholes(candidate) - market_price

    lower_value = objective(lower_bound)
    upper_value = objective(upper_bound)
    if lower_value == 0:
        return lower_bound
    if lower_value * upper_value > 0:
        raise ValueError("Could not bracket the implied volatility root.")

    return float(brentq(objective, lower_bound, upper_bound, maxiter=100))
