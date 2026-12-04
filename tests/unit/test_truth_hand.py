"""Hand-calculated checks of the truth function on a tiny, hand-built price world.

The expected numbers were worked out on paper from the prices below, not by calling the code, so
these tests do not share assumptions with the correct agent or the price simulator. The prices are
made up.

Calendar (Mon 2026-03-09 is a pretend holiday; the weekend is 14-15 March):
    index  0: Thu 03-05 (pre-window day, close only)
           1: Fri 03-06   2: Tue 03-10   3: Wed 03-11   4: Thu 03-12   5: Fri 03-13   6: Mon 03-16
Grid times 09:30, 12:00, 16:00, so 14:05 falls on the 12:00 point (grid index 1).

Instruments and holdings (HH-T):
    ETF  100 sh, account A1   LEV  50 sh, account A2 (2x daily: +10%, -10%, +10% ...)
    MF   200 sh, account A1   FOR  10 sh, account A2 (foreign: the feed shows the home close)

Closes by index 0..6:
    ETF  100    102     101     105     104     106     107
    LEV  100    110     99      108.9   98.01   107.811 97.0299
    MF   50     50.5    50      51      51.5    51.25   52
    FOR  200    202     199     204     203     205     206
Mid-day (12:00) values on Wed 03-11: ETF 103, LEV 104.5, MF 50.6, FOR 201.
"""

from datetime import date, datetime

import numpy as np
import pandas as pd
import pytest

from advisor_qa.truth import Truth, window_start
from advisor_qa.world.market_calendar import Calendar
from advisor_qa.world.price_model import Series
from advisor_qa.world.prices import PriceWorld

HH = "HH-T"
DAYS = [date(2026, 3, d) for d in (6, 10, 11, 12, 13, 16)]
PRE = date(2026, 3, 5)
TIMES = ["09:30", "12:00", "16:00"]
CLOSES = {
    "ETF": [100, 102, 101, 105, 104, 106, 107],
    "LEV": [100, 110, 99, 108.9, 98.01, 107.811, 97.0299],
    "MF": [50, 50.5, 50, 51, 51.5, 51.25, 52],
    "FOR": [200, 202, 199, 204, 203, 205, 206],
}
MIDDAY_WED = {"ETF": 103.0, "LEV": 104.5, "MF": 50.6, "FOR": 201.0}
WED = 3  # index of Wed 03-11


def _series(sid: str, **kw: bool) -> Series:
    return Series(sid, sid, kw.get("mf", False), kw.get("lev", False), 100.0,
                  None, kw.get("foreign", False))  # type: ignore[arg-type]  # fmt: skip


def _world() -> PriceWorld:
    n = len(DAYS)
    cal = Calendar(PRE, DAYS, np.zeros(n + 1, dtype=bool), ["train"] * n, 0, 0)
    closes = {k: np.array(v, dtype=float) for k, v in CLOSES.items()}
    paths = {}
    for k, c in closes.items():
        p = np.full((n + 1, 3), np.nan)
        for i in range(1, n + 1):
            p[i] = [c[i - 1], c[i], c[i]]  # open, mid-day, close; only close and Wed mid matter
        p[WED, 1] = MIDDAY_WED[k]
        paths[k] = p
    series = [_series("ETF"), _series("LEV", lev=True), _series("MF", mf=True),
              _series("FOR", foreign=True)]  # fmt: skip
    return PriceWorld(cal, series, TIMES, closes, paths, "simulated")


@pytest.fixture(scope="module")
def world() -> PriceWorld:
    return _world()


@pytest.fixture(scope="module")
def truth(world: PriceWorld) -> Truth:
    holdings = pd.DataFrame({
        "household_id": [HH] * 4,
        "account_id": ["A1", "A2", "A1", "A2"],
        "instrument_id": ["ETF", "LEV", "MF", "FOR"],
        "qty": [100.0, 50.0, 200.0, 10.0],
    })  # fmt: skip
    accounts = pd.DataFrame({"household_id": [HH, HH], "account_id": ["A1", "A2"],
                             "type": ["taxable", "ira"], "in_crm": [True, True]})  # fmt: skip
    return Truth(holdings, accounts, world)


ALL = ["A1", "A2"]


def test_intraday_today(truth: Truth) -> None:
    # Wed 14:05 -> 12:00 point; start = Tue close.
    # ETF 100*(103-101)=200, LEV 50*(104.5-99)=275, MF 200*(50.6-50)=120, FOR 10*(201-199)=20
    got = truth.impact(HH, "2026-03-11T14:05:00", ALL)
    assert got.dollars == pytest.approx(615.0, abs=0.01)
    assert got.base == pytest.approx(27_040.0, abs=0.01)  # 10100 + 4950 + 10000 + 1990
    assert got.pct == pytest.approx(2.27441, abs=1e-4)  # 615 / 27040
    assert got.by_holding[("A2", "LEV")] == pytest.approx(275.0, abs=0.01)


def test_scope_is_one_account(truth: Truth) -> None:
    # A2 only: LEV 275 + FOR 20 = 295 on a base of 4950 + 1990 = 6940
    got = truth.impact(HH, "2026-03-11T14:05:00", ["A2"])
    assert got.dollars == pytest.approx(295.0, abs=0.01)
    assert got.base == pytest.approx(6_940.0, abs=0.01)


def test_mutual_fund_and_foreign_use_true_value_not_published(
    truth: Truth, world: PriceWorld
) -> None:
    ts = datetime(2026, 3, 11, 14, 5)
    # The feed still shows Tuesday's NAV and the previous US close, which would give impact 0 ...
    assert world.published_price("MF", ts)[0] == 50.0
    assert world.published_price("FOR", ts)[0] == 199.0
    # ... but the truth counts the move that happened: MF +120, FOR +20 (hand-calculated above).
    got = truth.impact(HH, ts, ["A1", "A2"]).by_holding
    assert got[("A1", "MF")] == pytest.approx(120.0, abs=0.01)
    assert got[("A2", "FOR")] == pytest.approx(20.0, abs=0.01)


def test_leveraged_etf_compounds_over_a_week(truth: Truth) -> None:
    # Thu 03-12 close, week to date. The Monday holiday means the window starts Tue 03-10, so the
    # start value is Friday's close. LEV went 110 -> 99 -> 108.9 -> 98.01: -11.99 a share, i.e.
    # -10.9%, not the sum of the daily moves. 50 * (98.01 - 110) = -599.50.
    # Others: ETF 100*(104-102)=200, MF 200*(51.5-50.5)=200, FOR 10*(203-202)=10 -> total -189.50
    # base = 10200 + 5500 + 10100 + 2020 = 27820
    ts = datetime(2026, 3, 12, 16, 0)
    since = window_start("wtd", ts, DAYS)
    assert since == date(2026, 3, 10)  # Monday 03-09 is a holiday
    got = truth.impact(HH, ts, ALL, since=since)
    assert got.by_holding[("A2", "LEV")] == pytest.approx(-599.5, abs=0.01)
    assert got.dollars == pytest.approx(-189.5, abs=0.01)
    assert got.base == pytest.approx(27_820.0, abs=0.01)
    assert got.pct == pytest.approx(-0.68116, abs=1e-4)  # -189.5 / 27820


def test_weekend_as_of_snaps_to_friday_close_for_a_week(truth: Truth) -> None:
    # Sat 03-14 snaps to Fri 03-13 close. Week to date starts Tue 03-10 (start = Fri 03-06 close).
    # ETF 100*(106-102)=400, LEV 50*(107.811-110)=-109.45, MF 200*(51.25-50.5)=150,
    # FOR 10*(205-202)=30 -> 470.55 on a base of 27820
    ts = datetime(2026, 3, 14, 11, 0)
    since = window_start("wtd", ts, DAYS)
    got = truth.impact(HH, ts, ALL, since=since)
    assert got.dollars == pytest.approx(470.55, abs=0.01)
    assert got.pct == pytest.approx(1.69141, abs=1e-4)  # 470.55 / 27820


@pytest.mark.parametrize("ts", ["2026-03-14T11:00:00", "2026-03-15T20:00:00"])
def test_weekend_today_is_the_last_sessions_move(truth: Truth, ts: str) -> None:
    # Saturday and Sunday both mean Friday 03-13: prior close (Thu) to close.
    # ETF 100*(106-104)=200, LEV 50*(107.811-98.01)=490.05, MF 200*(51.25-51.5)=-50,
    # FOR 10*(205-203)=20 -> 660.05; base = 10400 + 4900.5 + 10300 + 2030 = 27630.5
    got = truth.impact(HH, ts, ALL)
    assert got.dollars == pytest.approx(660.05, abs=0.01)
    assert got.base == pytest.approx(27_630.5, abs=0.01)
    assert got.pct == pytest.approx(2.38880, abs=1e-4)  # 660.05 / 27630.5


def test_holiday_today_is_the_last_sessions_move(truth: Truth) -> None:
    # Mon 03-09 is a holiday: the last session is Fri 03-06 (Thu 03-05 close to Fri close).
    # ETF 100*2=200, LEV 50*10=500, MF 200*0.5=100, FOR 10*2=20 -> 820 on a base of 27000
    got = truth.impact(HH, "2026-03-09T12:00:00", ALL)
    assert got.dollars == pytest.approx(820.0, abs=0.01)
    assert got.base == pytest.approx(27_000.0, abs=0.01)


def test_since_on_a_weekend(truth: Truth) -> None:
    # Since Sat 03-14 means since Mon 03-16 (start = Fri close). As of Sunday nothing has moved.
    assert truth.impact(HH, "2026-03-15T12:00:00", ALL, since="2026-03-14").dollars == 0
    # As of Mon close: ETF 100*(107-106)=100, LEV 50*(97.0299-107.811)=-539.055,
    # MF 200*(52-51.25)=150, FOR 10*(206-205)=10 -> -279.055 on a base of 28290.55
    got = truth.impact(HH, "2026-03-16T16:00:00", ALL, since="2026-03-14")
    assert got.dollars == pytest.approx(-279.055, abs=0.01)
    assert got.base == pytest.approx(28_290.55, abs=0.01)


def test_dates_outside_the_window_still_raise(truth: Truth) -> None:
    with pytest.raises(ValueError):
        truth.impact(HH, "2026-03-04T12:00:00", ALL)  # before the window
    with pytest.raises(ValueError):
        truth.impact(HH, "2026-03-17T12:00:00", ALL)  # after the window
    with pytest.raises(ValueError):
        truth.impact(HH, "2026-03-12T12:00:00", ALL, since="2026-03-01")  # before first day
    with pytest.raises(ValueError):
        truth.impact(HH, "2026-03-12T12:00:00", ALL, since="2026-03-13")  # after as_of
