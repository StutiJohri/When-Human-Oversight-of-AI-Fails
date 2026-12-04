"""Independent checks that the price simulator compounds leveraged ETFs over several days.

A daily-reset leveraged ETF earns a fixed multiple of its underlying's *daily* return, so over a
window its return is the product of (1 + multiple x daily return) minus one, not the multiple
times the underlying's window return. `test_prices.py` already checks the daily multiple on the
model's daily returns; these tests check what the truth function actually reads, the published
closes, against numbers worked out here from the underlying's own closes or by hand. All prices
are synthetic.
"""

import numpy as np
import pytest

from advisor_qa.world.instruments import load_instruments
from advisor_qa.world.market_calendar import build_calendar
from advisor_qa.world.price_model import simulate_daily
from advisor_qa.world.price_params import load_price_config
from advisor_qa.world.prices import PriceWorld, _anchor, build_prices

TOL = 1e-6  # closes are rounded to 6 decimals; returns on a ~60 price carry about 1e-8 of that
WINDOWS = (2, 5, 20, 60, 120)


@pytest.fixture(scope="module")
def world() -> PriceWorld:
    seed, p = load_price_config()
    return build_prices(load_instruments(), p, seed)


@pytest.fixture(scope="module")
def ids() -> dict[str, str]:
    inst = load_instruments()
    return dict(zip(inst["ticker"], inst["instrument_id"], strict=True))


def _daily(closes: np.ndarray) -> np.ndarray:
    """Simple daily returns; r[j] is the move from close j to close j + 1 (close 0 = pre-day)."""
    return closes[1:] / closes[:-1] - 1


def _windows(n: int, k: int) -> list[int]:
    """Start indices (into the closes) of k-day windows, spread over the price window."""
    return list(range(0, n - k, max(1, (n - k) // 12)))


# --- by hand ------------------------------------------------------------------------------------


def test_compounding_step_by_hand() -> None:
    """A 2x ETF whose underlying moves +10%, -10%, +10% moves +20%, -20%, +20%.

    By hand: 100 -> 120 -> 96 -> 115.2, so it ends +15.2%. The underlying ends at
    1.1 x 0.9 x 1.1 = 1.089, i.e. +8.9%, and twice that (+17.8%) is not what the ETF earns;
    adding the daily moves (+20%) is not either.
    """
    x = np.zeros((4, 1))
    x[1:, 0] = [0.20, -0.20, 0.20]
    close, _ = _anchor(x, 0, 100.0)
    np.testing.assert_allclose(close, [100.0, 120.0, 96.0, 115.2], atol=1e-9)
    assert close[3] / close[0] - 1 == pytest.approx(0.152)
    assert 2 * (1.1 * 0.9 * 1.1 - 1) == pytest.approx(0.178)  # the wrong answer, for contrast


# --- SSO against SPY, from the published closes -------------------------------------------------


def test_sso_closes_follow_twice_spys_daily_return(world: PriceWorld, ids: dict[str, str]) -> None:
    spy, sso = _daily(world.closes[ids["SPY"]]), _daily(world.closes[ids["SSO"]])
    np.testing.assert_allclose(sso, 2 * spy, rtol=0, atol=TOL)


@pytest.mark.parametrize("k", WINDOWS)
def test_sso_window_return_is_the_compounded_daily_multiple(
    world: PriceWorld, ids: dict[str, str], k: int
) -> None:
    spy_close, sso_close = world.closes[ids["SPY"]], world.closes[ids["SSO"]]
    spy_daily = _daily(spy_close)
    for i in _windows(len(spy_close), k):
        got = sso_close[i + k] / sso_close[i] - 1
        expected = float(np.prod(1 + 2 * spy_daily[i : i + k]) - 1)  # worked out from SPY alone
        assert got == pytest.approx(expected, abs=TOL), (i, k)


def test_sso_is_not_twice_spys_window_return(world: PriceWorld, ids: dict[str, str]) -> None:
    """Over a long window the compounded result differs from 2x the underlying's window return;
    that gap (volatility drag or gain) is exactly what a simple scaling would miss."""
    spy_close, sso_close = world.closes[ids["SPY"]], world.closes[ids["SSO"]]
    gaps = []
    for i in _windows(len(spy_close), 120):
        spy_window = spy_close[i + 120] / spy_close[i] - 1
        sso_window = sso_close[i + 120] / sso_close[i] - 1
        gaps.append(sso_window - 2 * spy_window)
    assert max(abs(g) for g in gaps) > 0.005, gaps  # more than half a point somewhere
    # and the gap is path dependence, not noise: it is reproduced by the product formula
    spy_daily = _daily(spy_close)
    i = _windows(len(spy_close), 120)[int(np.argmax(np.abs(gaps)))]
    product = float(np.prod(1 + 2 * spy_daily[i : i + 120]) - 1)
    assert sso_close[i + 120] / sso_close[i] - 1 == pytest.approx(product, abs=TOL)


# --- TQQQ against the tech factor, from the model's components ---------------------------------


@pytest.mark.parametrize("k", WINDOWS)
def test_tqqq_window_return_is_the_compounded_triple(
    world: PriceWorld, ids: dict[str, str], k: int
) -> None:
    """TQQQ's underlying is the tech factor (1.2 x market + tech noise), which is not an
    instrument, so it is rebuilt from the model's components here."""
    seed, p = load_price_config()
    m = simulate_daily(load_instruments(), p, seed, build_calendar(p, seed))
    tech = p.tech_beta * m.components["market"][1:] + m.components["tech"][1:]
    close = world.closes[ids["TQQQ"]]
    for i in _windows(len(close), k):
        got = close[i + k] / close[i] - 1
        expected = float(np.prod(1 + 3 * tech[i : i + k]) - 1)
        assert got == pytest.approx(expected, abs=1e-5), (i, k)  # 3x, ~70 price: looser rounding
