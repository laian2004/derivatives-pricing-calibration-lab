from __future__ import annotations

from derivatives_pricing_calibration_lab.black_scholes import greeks, price_option_black_scholes
from derivatives_pricing_calibration_lab.models import OptionSpec, OptionType


def test_black_scholes_call_matches_reference_value() -> None:
    option = OptionSpec(
        spot=100,
        strike=100,
        rate=0.05,
        volatility=0.2,
        maturity=1.0,
        option_type=OptionType.CALL,
    )
    assert abs(price_option_black_scholes(option) - 10.4506) < 1e-3


def test_black_scholes_put_matches_reference_value() -> None:
    option = OptionSpec(
        spot=100,
        strike=100,
        rate=0.05,
        volatility=0.2,
        maturity=1.0,
        option_type=OptionType.PUT,
    )
    assert abs(price_option_black_scholes(option) - 5.5735) < 1e-3


def test_put_call_parity_holds() -> None:
    call = OptionSpec(
        spot=100,
        strike=100,
        rate=0.05,
        volatility=0.2,
        maturity=1.0,
        option_type=OptionType.CALL,
    )
    put = OptionSpec(
        spot=100,
        strike=100,
        rate=0.05,
        volatility=0.2,
        maturity=1.0,
        option_type=OptionType.PUT,
    )
    parity_gap = price_option_black_scholes(call) - price_option_black_scholes(put) - (100 - 100 * 0.9512294245)
    assert abs(parity_gap) < 1e-4


def test_greeks_have_expected_signs_for_call() -> None:
    option = OptionSpec(
        spot=100,
        strike=100,
        rate=0.05,
        volatility=0.2,
        maturity=1.0,
        option_type=OptionType.CALL,
    )
    values = greeks(option)
    assert 0 < values["delta"] < 1
    assert values["gamma"] > 0
    assert values["vega"] > 0
    assert values["theta"] < 0
    assert values["rho"] > 0
