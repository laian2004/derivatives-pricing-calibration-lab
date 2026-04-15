from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator

from .models import MarketSurfacePoint


class VolatilitySurface:
    def __init__(self, points: list[MarketSurfacePoint]):
        if len(points) < 3:
            raise ValueError("At least three surface points are required.")
        for point in points:
            point.validate()

        deduped = self._deduplicate_points(points)
        maturities = {point.maturity for point in deduped}
        strikes = {point.strike for point in deduped}
        if len(deduped) < 3 or len(maturities) < 2 or len(strikes) < 2:
            raise ValueError("Surface interpolation requires at least three unique points spanning maturity and strike.")

        self.points = tuple(deduped)
        self._coordinates = np.array([(point.maturity, point.strike) for point in deduped], dtype=float)
        self._vols = np.array([point.implied_volatility for point in deduped], dtype=float)
        self._linear = LinearNDInterpolator(self._coordinates, self._vols, fill_value=np.nan)
        self._nearest = NearestNDInterpolator(self._coordinates, self._vols)

    @staticmethod
    def _deduplicate_points(points: list[MarketSurfacePoint]) -> list[MarketSurfacePoint]:
        grouped: dict[tuple[float, float], list[float]] = {}
        for point in points:
            key = (point.maturity, point.strike)
            grouped.setdefault(key, []).append(point.implied_volatility)

        deduped = [
            MarketSurfacePoint(
                maturity=maturity,
                strike=strike,
                implied_volatility=float(np.mean(vols)),
            )
            for (maturity, strike), vols in grouped.items()
        ]
        return sorted(deduped, key=lambda point: (point.maturity, point.strike))

    @property
    def maturity_bounds(self) -> tuple[float, float]:
        return float(np.min(self._coordinates[:, 0])), float(np.max(self._coordinates[:, 0]))

    @property
    def strike_bounds(self) -> tuple[float, float]:
        return float(np.min(self._coordinates[:, 1])), float(np.max(self._coordinates[:, 1]))

    def implied_vol(self, maturity: float, strike: float) -> float:
        if maturity <= 0 or strike <= 0:
            raise ValueError("maturity and strike must be positive.")

        point = np.array([[maturity, strike]], dtype=float)
        linear_value = float(self._linear(point)[0])
        if not np.isnan(linear_value):
            return linear_value
        return float(self._nearest(point)[0])

    def surface_frame(self, maturity_steps: int = 25, strike_steps: int = 25) -> pd.DataFrame:
        if maturity_steps < 2 or strike_steps < 2:
            raise ValueError("Grid sizes must be at least 2.")

        maturity_min, maturity_max = self.maturity_bounds
        strike_min, strike_max = self.strike_bounds
        maturities = np.linspace(maturity_min, maturity_max, maturity_steps)
        strikes = np.linspace(strike_min, strike_max, strike_steps)

        grid = np.array([[self.implied_vol(maturity, strike) for strike in strikes] for maturity in maturities])
        frame = pd.DataFrame(grid, index=maturities, columns=strikes)
        frame.index.name = "maturity"
        frame.columns.name = "strike"
        return frame
