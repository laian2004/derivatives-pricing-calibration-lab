from __future__ import annotations

from derivatives_pricing_calibration_lab.models import MarketSurfacePoint
from derivatives_pricing_calibration_lab.vol_surface import VolatilitySurface


def build_surface() -> VolatilitySurface:
    points = [
        MarketSurfacePoint(0.25, 90, 0.28),
        MarketSurfacePoint(0.25, 100, 0.24),
        MarketSurfacePoint(0.25, 110, 0.27),
        MarketSurfacePoint(1.0, 90, 0.31),
        MarketSurfacePoint(1.0, 100, 0.26),
        MarketSurfacePoint(1.0, 110, 0.29),
    ]
    return VolatilitySurface(points)


def test_surface_returns_exact_observed_quote() -> None:
    surface = build_surface()
    assert abs(surface.implied_vol(0.25, 100) - 0.24) < 1e-12


def test_surface_interpolates_between_known_points() -> None:
    surface = build_surface()
    interpolated = surface.implied_vol(0.625, 100)
    assert 0.24 < interpolated < 0.26


def test_surface_frame_has_expected_shape() -> None:
    surface = build_surface()
    frame = surface.surface_frame(maturity_steps=5, strike_steps=4)
    assert frame.shape == (5, 4)


def test_surface_uses_nearest_neighbor_outside_observed_region() -> None:
    surface = build_surface()
    # Closest node is (1.0, 110) with vol 0.29
    assert abs(surface.implied_vol(1.5, 115) - 0.29) < 1e-12


def test_surface_deduplicates_identical_market_quotes() -> None:
    points = [
        MarketSurfacePoint(0.5, 100, 0.25),
        MarketSurfacePoint(0.5, 100, 0.27),
        MarketSurfacePoint(1.0, 90, 0.31),
        MarketSurfacePoint(1.0, 110, 0.29),
    ]
    surface = VolatilitySurface(points)
    assert abs(surface.implied_vol(0.5, 100) - 0.26) < 1e-12
