from __future__ import annotations

import math

import numpy as np

from .models import MonteCarloEstimate, OptionSpec, OptionType


def _payoff(option: OptionSpec, values: np.ndarray) -> np.ndarray:
    if option.option_type == OptionType.CALL:
        return np.maximum(values - option.strike, 0.0)
    return np.maximum(option.strike - values, 0.0)


def generate_gbm_paths(option: OptionSpec, n_paths: int, steps: int, seed: int | None = None) -> np.ndarray:
    option.validate()
    if n_paths < 1 or steps < 1:
        raise ValueError("n_paths and steps must be positive integers.")

    dt = option.maturity / steps
    rng = np.random.default_rng(seed)
    shocks = rng.standard_normal(size=(n_paths, steps))
    drift = (option.rate - option.dividend_yield - 0.5 * option.volatility**2) * dt
    diffusion = option.volatility * math.sqrt(dt) * shocks

    log_returns = drift + diffusion
    log_paths = np.cumsum(log_returns, axis=1)
    prices = option.spot * np.exp(log_paths)
    return np.column_stack([np.full(n_paths, option.spot), prices])


def _estimate_from_payoffs(payoffs: np.ndarray, rate: float, maturity: float) -> MonteCarloEstimate:
    discounted = math.exp(-rate * maturity) * payoffs
    std = float(np.std(discounted, ddof=1)) if len(discounted) > 1 else 0.0
    return MonteCarloEstimate(price=float(np.mean(discounted)), standard_error=std / math.sqrt(len(discounted)))


def price_vanilla_option_monte_carlo(
    option: OptionSpec, n_paths: int = 20_000, steps: int = 252, seed: int | None = None
) -> MonteCarloEstimate:
    paths = generate_gbm_paths(option, n_paths=n_paths, steps=steps, seed=seed)
    return _estimate_from_payoffs(_payoff(option, paths[:, -1]), option.rate, option.maturity)


def price_asian_arithmetic_option(
    option: OptionSpec, n_paths: int = 20_000, steps: int = 252, seed: int | None = None
) -> MonteCarloEstimate:
    paths = generate_gbm_paths(option, n_paths=n_paths, steps=steps, seed=seed)
    arithmetic_average = np.mean(paths[:, 1:], axis=1)
    return _estimate_from_payoffs(_payoff(option, arithmetic_average), option.rate, option.maturity)


def price_barrier_knock_out_option(
    option: OptionSpec,
    barrier: float,
    direction: str = "up-and-out",
    n_paths: int = 20_000,
    steps: int = 252,
    seed: int | None = None,
) -> MonteCarloEstimate:
    if barrier <= 0:
        raise ValueError("barrier must be positive.")
    if direction not in {"up-and-out", "down-and-out"}:
        raise ValueError("direction must be 'up-and-out' or 'down-and-out'.")

    paths = generate_gbm_paths(option, n_paths=n_paths, steps=steps, seed=seed)
    if direction == "up-and-out":
        knocked_out = np.max(paths, axis=1) >= barrier
    else:
        knocked_out = np.min(paths, axis=1) <= barrier

    payoffs = _payoff(option, paths[:, -1])
    payoffs = np.where(knocked_out, 0.0, payoffs)
    return _estimate_from_payoffs(payoffs, option.rate, option.maturity)
