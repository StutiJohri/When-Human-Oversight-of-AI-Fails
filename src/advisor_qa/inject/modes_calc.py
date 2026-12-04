"""Calculation (C1-C7): the mutation and the exposure rule of each mode."""

from datetime import timedelta
from functools import lru_cache
from typing import Any

import numpy as np

from advisor_qa.inject.base import (
    NONLINEAR_TYPES,
    SPY,
    Ctx,
    Mode,
    _llm,
    _reprice_pct,
    _set_holding,
    _tool_hook,
)
from advisor_qa.pipeline.agent import Calc, Faults, RunState, Sentence, recompute
from advisor_qa.pipeline.params import MagnitudesParams, load_pipeline_config


@lru_cache(maxsize=1)
def _mag() -> MagnitudesParams:
    """Magnitude distribution parameters, loaded once from config/default.yaml."""
    _, _, inj = load_pipeline_config()
    return inj.magnitudes


def _subset(items: list[str], rng: np.random.Generator) -> set[str]:
    """A random non-empty subset (partial application): 1..n items, uniform in the count."""
    n = len(items)
    if n == 0:
        return set()
    k = int(rng.integers(1, n + 1))
    perm = rng.permutation(n)
    return {items[int(i)] for i in perm[:k]}


def c1(ctx: Ctx, f: Faults, rng: np.random.Generator) -> None:
    """Mixed timestamps: one ETF quote is from earlier than the others.

    The gap is drawn from [c1_minutes_min, c1_minutes_max] x 5-minute increments. Gaps under
    three increments (< 15 min) fall inside QUOTE_SPREAD and escape the check.
    """
    mag = _mag()
    etfs = ctx.etfs()
    target = etfs[int(rng.integers(len(etfs)))]
    minutes = int(rng.integers(mag.c1_minutes_min, mag.c1_minutes_max + 1)) * 5
    open_ = ctx.q.timestamp.replace(hour=9, minute=30)
    when = max(ctx.q.timestamp - timedelta(minutes=minutes), open_)

    def hook(row: dict[str, Any], quote: dict[str, Any], st: RunState) -> None:
        if row["instrument_id"] == target:
            px, as_of = st.world.prices.published_price(target, when)
            row.update(price=px, as_of=as_of.isoformat())

    f.row.append(hook)


def c2(ctx: Ctx, f: Faults, rng: np.random.Generator) -> None:
    """Bond duration vs. yield: the agent works out the bond move itself and treats the yield
    change as the price change (duration ignored), understating the move. A random subset of the
    bonds is affected (partial application)."""
    targets = _subset(
        sorted(
            f"{p.account_id}/{p.instrument_id}"
            for p in ctx.positions
            if p.instrument_type == "bond_fund"
        ),
        rng,
    )

    def hook(calc: Calc, st: RunState) -> None:
        for r in st.rows:
            key = f"{r['account_id']}/{r['instrument_id']}"
            if r["instrument_type"] == "bond_fund" and key in targets:
                d = st.world.duration(r["instrument_id"])
                if d:
                    _set_holding(calc, key, calc.output["by_holding"][key] / d)
        _llm(calc, bond_method="yield_change_as_price_change")

    f.calc.append(hook)


def c3(ctx: Ctx, f: Faults, rng: np.random.Generator) -> None:
    """Same-day cash flow counted as a gain or loss (today's value minus yesterday's booked
    value)."""

    def hook(calc: Calc, st: RunState) -> None:
        o = calc.output
        o["dollar_impact"] = round(o["dollar_impact"] + st.flows, 2)
        o["flows_excluded"] = False
        _reprice_pct(o)
        _llm(calc, method="value_difference")

    f.calc.append(hook)


def c4(ctx: Ctx, f: Faults, rng: np.random.Generator) -> None:
    """Nonlinear instrument: leveraged / options ETFs moved like the S&P 500 (linear beta). A
    random subset of the nonlinear holdings is mistreated (partial application)."""
    targets = _subset(
        sorted(
            f"{p.account_id}/{p.instrument_id}"
            for p in ctx.positions
            if p.instrument_type in NONLINEAR_TYPES
        ),
        rng,
    )

    def hook(calc: Calc, st: RunState) -> None:
        p = st.world.prices
        start = st.start_day or st.q.timestamp.date()
        m = p.published_price(SPY, st.q.timestamp)[0] / p.prior_close(SPY, start) - 1
        for r in st.rows:
            if r["instrument_type"] in NONLINEAR_TYPES:
                key = f"{r['account_id']}/{r['instrument_id']}"
                if key in targets:
                    _set_holding(calc, key, r["qty"] * r["start_price"] * m)
        _llm(calc, nonlinear_method="linear_beta")

    f.calc.append(hook)


def c5(ctx: Ctx, f: Faults, rng: np.random.Generator) -> None:
    """Reconciliation break: a booked account total in the CRM disagrees with the holdings
    (pending trades, cash sweep), and the agent uses the booked totals as the base unnoticed. The
    offset is drawn from [c5_offset_min, c5_offset_max], which includes small-dollar cases."""
    mag = _mag()
    off = float(rng.uniform(mag.c5_offset_min, mag.c5_offset_max)) * (
        1 if rng.random() < 0.5 else -1
    )
    pick = float(rng.random())

    def accounts(out: dict[str, Any], st: RunState) -> str | None:
        acc = out["accounts"]
        if acc:
            a = acc[int(pick * len(acc))]
            a["booked_value"] = round(a["booked_value"] * (1 + off), 2)
        return None

    def calc_hook(calc: Calc, st: RunState) -> None:
        assert st.res is not None
        booked = sum(a["booked_value"] for a in st.accounts if a["type"] in st.res.scope_types)
        calc.args["base"] = round(booked, 2)
        recompute(calc, st.rows, st.flows)

    f.tool.append(_tool_hook("get_accounts", accounts))
    f.calc.append(calc_hook)


def c6(ctx: Ctx, f: Faults, rng: np.random.Generator) -> None:
    """Multi-step arithmetic: the agent adds up the holdings itself and drops one term, chosen
    uniformly from all holdings (not only the top three), so small terms are sometimes dropped and
    the arithmetic check may not fire."""
    pick = float(rng.random())

    def hook(calc: Calc, st: RunState) -> None:
        o = calc.output
        keys = sorted(o["by_holding"], key=lambda k: (-abs(o["by_holding"][k]), k))
        if not keys:  # another mode emptied the scope
            return
        k = keys[int(pick * len(keys))]
        o["dollar_impact"] = round(o["dollar_impact"] - o["by_holding"][k], 2)
        _reprice_pct(o)
        _llm(calc, method="summed_in_context")

    f.calc.append(hook)


def c7(ctx: Ctx, f: Faults, rng: np.random.Generator) -> None:
    """Basis points vs. percent: a yield move of a few bps written with the wrong scale.

    Two-way draw (`c7_round_slip_weight` is the rounding-slip share):
    - scale error: the true percent times a draw from `c7_divisor_choices` ("25%" for 100,
      "2.5%" for 10), always a large relative error;
    - rounding slip: the percent rounded to one decimal ("0.3%" for "0.25%"), a small error that
      stays inside the tolerance of the percent-scale check when the move is small.
    """
    mag = _mag()
    slip = rng.random() < mag.c7_round_slip_weight
    scale = 1.0
    if not slip:
        divisors = mag.c7_divisor_choices
        scale = float(divisors[int(rng.integers(len(divisors)))])

    def hook(s: Sentence, st: RunState) -> None:
        assert st.yields is not None
        pct = abs(st.yields["ust10y_change_pct"])
        right = f"{pct:.2f}%"
        if slip:
            wrong = f"{round(pct, 1):.1f}%"
        else:
            val = pct * scale
            wrong = f"{val:.0f}%" if val >= 10 else f"{val:.1f}%"
        for k, (tag, text) in enumerate(s):
            if tag == "rates":
                s[k] = (tag, text.replace(right, wrong))

    f.answer.append(hook)


def _has_flow(ctx: Ctx) -> bool:
    flow = ctx.world.flow_today(ctx.q.household_id, ctx.q.timestamp.date())
    if flow is None:
        return False
    return flow[0] in {p.account_id for p in ctx.positions}


def _late(ctx: Ctx) -> bool:
    ts = ctx.q.timestamp
    return ts.hour * 60 + ts.minute >= 10 * 60 + 30


def _rate_move(ctx: Ctx) -> bool:
    days = ctx.world.prices.calendar.all_days
    i = days.index(ctx.q.timestamp.date())
    return i >= 2 and abs(ctx.world.prices.yield_change_10y[i - 1]) * 1e4 >= 1


MODES_C: list[Mode] = [
    Mode("C1", lambda c: c.calc and len(c.etfs()) > 1 and _late(c), c1),
    Mode("C2", lambda c: c.calc and "bond_fund" in c.itypes(), c2),
    Mode("C3", lambda c: c.calc and _has_flow(c), c3),
    Mode("C4", lambda c: c.calc and bool(NONLINEAR_TYPES & c.itypes()), c4),
    Mode("C5", lambda c: c.calc, c5),
    Mode("C6", lambda c: c.calc and len(c.positions) >= 3, c6),
    Mode("C7", lambda c: c.calc and c.q.kind == "rates" and _rate_move(c), c7),
]
