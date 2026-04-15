from __future__ import annotations

import math

import numpy as np

from .models import OptionSpec, OptionType


def _intrinsic_value(option: OptionSpec, prices: np.ndarray) -> np.ndarray:
    if option.option_type == OptionType.CALL:
        return np.maximum(prices - option.strike, 0.0)
    return np.maximum(option.strike - prices, 0.0)


def price_option_binomial(option: OptionSpec, n_steps: int = 300, american: bool = True) -> float:
    option.validate()
    if n_steps < 1:
        raise ValueError("n_steps must be at least 1.")

    dt = option.maturity / n_steps
    up = math.exp(option.volatility * math.sqrt(dt))
    down = 1.0 / up
    growth = math.exp((option.rate - option.dividend_yield) * dt)
    discount = math.exp(-option.rate * dt)
    probability = (growth - down) / (up - down)

    if not 0.0 <= probability <= 1.0:
        raise ValueError("Risk-neutral probability is outside [0, 1].")

    up_moves = np.arange(n_steps + 1)
    terminal_prices = option.spot * (up**up_moves) * (down ** (n_steps - up_moves))
    option_values = _intrinsic_value(option, terminal_prices)

    for step in range(n_steps - 1, -1, -1):
        option_values = discount * (
            probability * option_values[1 : step + 2] + (1.0 - probability) * option_values[: step + 1]
        )
        if american:
            current_up_moves = np.arange(step + 1)
            current_prices = option.spot * (up**current_up_moves) * (down ** (step - current_up_moves))
            option_values = np.maximum(option_values, _intrinsic_value(option, current_prices))

    return float(option_values[0])
