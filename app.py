from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from derivatives_pricing_calibration_lab.binomial import price_option_binomial
from derivatives_pricing_calibration_lab.black_scholes import (
    greeks,
    price_option_black_scholes,
)
from derivatives_pricing_calibration_lab.implied_volatility import implied_volatility
from derivatives_pricing_calibration_lab.models import MarketSurfacePoint, OptionSpec, OptionType
from derivatives_pricing_calibration_lab.monte_carlo import (
    price_asian_arithmetic_option,
    price_barrier_knock_out_option,
    price_vanilla_option_monte_carlo,
)
from derivatives_pricing_calibration_lab.vol_surface import VolatilitySurface


st.set_page_config(page_title="Derivatives Pricing Lab", layout="wide")
st.title("Derivatives Pricing & Calibration Lab")
st.caption("Black-Scholes, binomial tree, Monte Carlo, implied volatility, and surface interpolation.")


@st.cache_data
def load_surface_points() -> list[MarketSurfacePoint]:
    frame = pd.read_csv(ROOT / "data" / "sample_vol_surface.csv")
    return [
        MarketSurfacePoint(
            maturity=float(row["maturity"]),
            strike=float(row["strike"]),
            implied_volatility=float(row["implied_volatility"]),
        )
        for _, row in frame.iterrows()
    ]


def build_option_spec(option_type: str) -> OptionSpec:
    return OptionSpec(
        spot=float(spot),
        strike=float(strike),
        rate=float(rate) / 100,
        volatility=float(volatility) / 100,
        maturity=float(maturity),
        dividend_yield=float(dividend_yield) / 100,
        option_type=OptionType(option_type),
    )


with st.sidebar:
    st.header("Market Inputs")
    spot = st.number_input("Spot", min_value=0.01, value=100.0, step=1.0)
    strike = st.number_input("Strike", min_value=0.01, value=100.0, step=1.0)
    rate = st.number_input("Rate (%)", value=5.0, step=0.1)
    dividend_yield = st.number_input("Dividend Yield (%)", value=0.0, step=0.1)
    volatility = st.number_input("Volatility (%)", min_value=0.01, value=20.0, step=0.5)
    maturity = st.number_input("Maturity (Years)", min_value=0.01, value=1.0, step=0.25)
    option_type = st.selectbox("Option Type", options=[OptionType.CALL.value, OptionType.PUT.value])

base_option = build_option_spec(option_type)
tabs = st.tabs(["Black-Scholes", "Binomial Tree", "Monte Carlo", "Calibration & Surface"])

with tabs[0]:
    st.subheader("European Option Pricing")
    price = price_option_black_scholes(base_option)
    option_greeks = greeks(base_option)

    c1, c2, c3 = st.columns(3)
    c1.metric("Price", f"{price:.4f}")
    c2.metric("Delta", f"{option_greeks['delta']:.4f}")
    c3.metric("Gamma", f"{option_greeks['gamma']:.4f}")

    c4, c5, c6 = st.columns(3)
    c4.metric("Vega", f"{option_greeks['vega']:.4f}")
    c5.metric("Theta", f"{option_greeks['theta']:.4f}")
    c6.metric("Rho", f"{option_greeks['rho']:.4f}")

    st.json({key: round(value, 6) for key, value in option_greeks.items()})

with tabs[1]:
    st.subheader("CRR Binomial Tree")
    steps = st.slider("Tree Steps", min_value=25, max_value=1000, value=300, step=25)
    american_style = st.toggle("American Exercise", value=True)

    tree_price = price_option_binomial(base_option, n_steps=steps, american=american_style)
    european_price = price_option_black_scholes(base_option)

    c1, c2 = st.columns(2)
    c1.metric("Tree Price", f"{tree_price:.4f}")
    c2.metric("Black-Scholes Reference", f"{european_price:.4f}")

    if american_style:
        st.info("For non-dividend calls, the American price should stay close to the European analytic benchmark.")

with tabs[2]:
    st.subheader("Monte Carlo Estimation")
    n_paths = st.slider("Number of Paths", min_value=2000, max_value=50000, value=12000, step=2000)
    mc_steps = st.slider("Simulation Steps", min_value=12, max_value=365, value=126, step=6)
    barrier = st.number_input("Barrier Level", min_value=0.01, value=130.0, step=1.0)
    barrier_direction = st.selectbox("Barrier Type", options=["up-and-out", "down-and-out"])

    vanilla = price_vanilla_option_monte_carlo(base_option, n_paths=n_paths, steps=mc_steps, seed=7)
    asian = price_asian_arithmetic_option(base_option, n_paths=n_paths, steps=mc_steps, seed=7)
    barrier_result = price_barrier_knock_out_option(
        base_option,
        barrier=barrier,
        direction=barrier_direction,
        n_paths=n_paths,
        steps=mc_steps,
        seed=7,
    )

    c1, c2, c3 = st.columns(3)
    c1.metric("Vanilla MC", f"{vanilla.price:.4f}", help=f"Std. error {vanilla.standard_error:.4f}")
    c2.metric("Asian Arithmetic", f"{asian.price:.4f}", help=f"Std. error {asian.standard_error:.4f}")
    c3.metric("Barrier Knock-Out", f"{barrier_result.price:.4f}", help=f"Std. error {barrier_result.standard_error:.4f}")

with tabs[3]:
    st.subheader("Implied Volatility & Vol Surface")
    market_price = st.number_input("Observed Market Price", min_value=0.01, value=10.45, step=0.1)
    recovered_iv = implied_volatility(market_price=market_price, option=base_option)
    st.metric("Implied Volatility", f"{recovered_iv * 100:.2f}%")

    surface = VolatilitySurface(load_surface_points())
    surface_frame = surface.surface_frame(maturity_steps=30, strike_steps=30)

    fig = go.Figure(
        data=[
            go.Surface(
                z=surface_frame.values,
                x=surface_frame.columns.to_numpy(),
                y=surface_frame.index.to_numpy(),
                colorscale="Viridis",
            )
        ]
    )
    fig.update_layout(
        height=520,
        scene={
            "xaxis_title": "Strike",
            "yaxis_title": "Maturity",
            "zaxis_title": "Implied Volatility",
        },
        margin={"l": 10, "r": 10, "t": 30, "b": 10},
    )
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(pd.read_csv(ROOT / "data" / "sample_vol_surface.csv"), use_container_width=True)
