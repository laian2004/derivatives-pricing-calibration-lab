from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class OptionType(str, Enum):
    CALL = "call"
    PUT = "put"


@dataclass(frozen=True)
class OptionSpec:
    spot: float
    strike: float
    rate: float
    volatility: float
    maturity: float
    dividend_yield: float = 0.0
    option_type: OptionType = OptionType.CALL

    def validate(self) -> None:
        positive = {
            "spot": self.spot,
            "strike": self.strike,
            "volatility": self.volatility,
            "maturity": self.maturity,
        }
        for name, value in positive.items():
            if value <= 0:
                raise ValueError(f"{name} must be positive.")


@dataclass(frozen=True)
class MarketSurfacePoint:
    maturity: float
    strike: float
    implied_volatility: float

    def validate(self) -> None:
        if self.maturity <= 0 or self.strike <= 0 or self.implied_volatility <= 0:
            raise ValueError("Surface points require positive maturity, strike, and implied volatility.")


@dataclass(frozen=True)
class MonteCarloEstimate:
    price: float
    standard_error: float
