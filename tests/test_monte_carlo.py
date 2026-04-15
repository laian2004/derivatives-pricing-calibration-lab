from __future__ import annotations

from derivatives_pricing_calibration_lab.black_scholes import price_option_black_scholes
from derivatives_pricing_calibration_lab.models import OptionSpec, OptionType
from derivatives_pricing_calibration_lab.monte_carlo import (
    price_asian_arithmetic_option,
    price_barrier_knock_out_option,
    price_vanilla_option_monte_carlo,
)


def test_vanilla_monte_carlo_stays_close_to_black_scholes() -> None:
    option = OptionSpec(
        spot=100,
        strike=100,
        rate=0.05,
        volatility=0.2,
        maturity=1.0,
        option_type=OptionType.CALL,
    )
    estimate = price_vanilla_option_monte_carlo(option, n_paths=12_000, steps=126, seed=7)
    analytic = price_option_black_scholes(option)
    assert abs(estimate.price - analytic) < 0.6


def test_asian_option_is_cheaper_than_vanilla_call() -> None:
    option = OptionSpec(
        spot=100,
        strike=100,
        rate=0.05,
        volatility=0.2,
        maturity=1.0,
        option_type=OptionType.CALL,
    )
    vanilla = price_vanilla_option_monte_carlo(option, n_paths=10_000, steps=126, seed=9)
    asian = price_asian_arithmetic_option(option, n_paths=10_000, steps=126, seed=9)
    assert 0 < asian.price < vanilla.price


def test_barrier_knock_out_is_cheaper_than_vanilla_call() -> None:
    option = OptionSpec(
        spot=100,
        strike=100,
        rate=0.05,
        volatility=0.2,
        maturity=1.0,
        option_type=OptionType.CALL,
    )
    vanilla = price_vanilla_option_monte_carlo(option, n_paths=10_000, steps=126, seed=5)
    knock_out = price_barrier_knock_out_option(
        option,
        barrier=130,
        direction="up-and-out",
        n_paths=10_000,
        steps=126,
        seed=5,
    )
    assert 0 <= knock_out.price < vanilla.price
