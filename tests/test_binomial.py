from __future__ import annotations

from derivatives_pricing_calibration_lab.binomial import price_option_binomial
from derivatives_pricing_calibration_lab.black_scholes import price_option_black_scholes
from derivatives_pricing_calibration_lab.models import OptionSpec, OptionType


def test_american_call_without_dividend_matches_european_price() -> None:
    option = OptionSpec(
        spot=100,
        strike=100,
        rate=0.05,
        volatility=0.2,
        maturity=1.0,
        option_type=OptionType.CALL,
    )
    tree_price = price_option_binomial(option, n_steps=600, american=True)
    analytic_price = price_option_black_scholes(option)
    assert abs(tree_price - analytic_price) < 0.03


def test_american_put_is_at_least_as_valuable_as_european_put() -> None:
    option = OptionSpec(
        spot=100,
        strike=100,
        rate=0.05,
        volatility=0.2,
        maturity=1.0,
        option_type=OptionType.PUT,
    )
    american_price = price_option_binomial(option, n_steps=600, american=True)
    european_price = price_option_binomial(option, n_steps=600, american=False)
    assert american_price >= european_price
