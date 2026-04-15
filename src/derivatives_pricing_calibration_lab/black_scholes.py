from __future__ import annotations

import math

from scipy.stats import norm

from .models import OptionSpec, OptionType


def _discounted_intrinsic_value(option: OptionSpec) -> float:
    terminal_spot = option.spot * math.exp((option.rate - option.dividend_yield) * option.maturity)
    if option.option_type == OptionType.CALL:
        payoff = max(terminal_spot - option.strike, 0.0)
    else:
        payoff = max(option.strike - terminal_spot, 0.0)
    return math.exp(-option.rate * option.maturity) * payoff


def _d1_d2(option: OptionSpec) -> tuple[float, float]:
    option.validate()
    sigma_sqrt_t = option.volatility * math.sqrt(option.maturity)
    if sigma_sqrt_t <= 0:
        raise ValueError("Positive volatility and maturity are required.")

    numerator = math.log(option.spot / option.strike) + (
        option.rate - option.dividend_yield + 0.5 * option.volatility**2
    ) * option.maturity
    d1 = numerator / sigma_sqrt_t
    d2 = d1 - sigma_sqrt_t
    return d1, d2


def price_option_black_scholes(option: OptionSpec) -> float:
    option.validate()
    if option.volatility == 0 or option.maturity == 0:
        return _discounted_intrinsic_value(option)

    d1, d2 = _d1_d2(option)
    discounted_spot = option.spot * math.exp(-option.dividend_yield * option.maturity)
    discounted_strike = option.strike * math.exp(-option.rate * option.maturity)

    if option.option_type == OptionType.CALL:
        return discounted_spot * norm.cdf(d1) - discounted_strike * norm.cdf(d2)
    return discounted_strike * norm.cdf(-d2) - discounted_spot * norm.cdf(-d1)


def greeks(option: OptionSpec) -> dict[str, float]:
    option.validate()
    d1, d2 = _d1_d2(option)
    discount_q = math.exp(-option.dividend_yield * option.maturity)
    discount_r = math.exp(-option.rate * option.maturity)
    pdf_d1 = norm.pdf(d1)
    sqrt_t = math.sqrt(option.maturity)

    if option.option_type == OptionType.CALL:
        delta = discount_q * norm.cdf(d1)
        theta = (
            -option.spot * discount_q * pdf_d1 * option.volatility / (2 * sqrt_t)
            - option.rate * option.strike * discount_r * norm.cdf(d2)
            + option.dividend_yield * option.spot * discount_q * norm.cdf(d1)
        )
        rho = option.strike * option.maturity * discount_r * norm.cdf(d2)
    else:
        delta = discount_q * (norm.cdf(d1) - 1)
        theta = (
            -option.spot * discount_q * pdf_d1 * option.volatility / (2 * sqrt_t)
            + option.rate * option.strike * discount_r * norm.cdf(-d2)
            - option.dividend_yield * option.spot * discount_q * norm.cdf(-d1)
        )
        rho = -option.strike * option.maturity * discount_r * norm.cdf(-d2)

    gamma = discount_q * pdf_d1 / (option.spot * option.volatility * sqrt_t)
    vega = option.spot * discount_q * pdf_d1 * sqrt_t

    return {
        "delta": delta,
        "gamma": gamma,
        "vega": vega,
        "theta": theta,
        "rho": rho,
    }
