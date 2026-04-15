from __future__ import annotations

from derivatives_pricing_calibration_lab.black_scholes import price_option_black_scholes
from derivatives_pricing_calibration_lab.implied_volatility import implied_volatility
from derivatives_pricing_calibration_lab.models import OptionSpec, OptionType


def test_implied_volatility_recovers_market_sigma() -> None:
    option = OptionSpec(
        spot=100,
        strike=100,
        rate=0.03,
        volatility=0.24,
        maturity=1.5,
        option_type=OptionType.CALL,
    )
    market_price = price_option_black_scholes(option)
    recovered = implied_volatility(market_price=market_price, option=option)
    assert abs(recovered - option.volatility) < 1e-6
