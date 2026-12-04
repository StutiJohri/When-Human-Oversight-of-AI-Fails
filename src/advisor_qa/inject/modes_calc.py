"""Calculation (C1-C7): the mutation and the exposure rule of each mode."""

from datetime import datetime, timedelta
from typing import Any

import numpy as np

from advisor_qa.derive import fmt_pct
from advisor_qa.inject.base import (
    NONLINEAR_TYPES,
    Ctx,
    Mode,
    _etf_count,
    _llm,
    _price_hook,
    _reprice_pct,
    _set_holding,
)
from advisor_qa.pipeline.agent import Calc, Faults, RunState, Sentence


def c1(ctx: Ctx, f: Faults, rng: np.random.Generator) -> None:
    """Mixed timestamps: one ETF quote is from an hour or more earlier than the others."""
    etfs = sorted({p.instrument_id for p in ctx.positions if ctx.world.kind(p.instrument_id)
                   == "etf"})  # fmt: skip
    target = etfs[int(rng.integers(len(etfs)))]
    minutes = int(rng.integers(12, 37)) * 5
    open_ = ctx.q.timestamp.replace(hour=9, minute=30)
    when = max(ctx.q.timestamp - timedelta(minutes=minutes), open_)

    def fn(ins: str, quote: dict[str, Any], st: RunState) -> None:
        if ins == target:
            px, as_of = st.world.prices.published_price(ins, when)
            quote.update(price=px, as_of=as_of.isoformat())

    f.tool.append(_price_hook(fn))


def c2(ctx: Ctx, f: Faults, rng: np.random.Generator) -> None:
    """Bond duration vs. yield: the agent works out the bond move itself and gets the sign of the
    price-yield relation wrong."""

    def hook(calc: Calc, st: RunState) -> None:
        bonds = [r for r in st.rows if r["instrument_type"] == "bond_fund"]
        for r in bonds:
            key = f"{r['account_id']}/{r['instrument_id']}"
            _set_holding(calc, key, -calc.output["by_holding"][key])
        _llm(calc, bond_method="duration_times_yield_change")

    f.calc.append(hook)


def c3(ctx: Ctx, f: Faults, rng: np.random.Generator) -> None:
    """Same-day cash flow counted as market movement (today's value minus yesterday's booked
    value)."""

    def hook(calc: Calc, st: RunState) -> None:
        o = calc.output
        o["dollar_impact"] = round(o["dollar_impact"] + st.flows, 2)
        o["flows_excluded"] = False
        _reprice_pct(o)
        _llm(calc, method="value_difference")

    f.calc.append(hook)


def c4(ctx: Ctx, f: Faults, rng: np.random.Generator) -> None:
    """Nonlinear instrument treated as delta-one: leveraged / options ETFs moved like the S&P."""

    def hook(calc: Calc, st: RunState) -> None:
        spy = "INS-01"
        p = st.world.prices
        start = st.start_day or st.q.timestamp.date()
        m = p.published_price(spy, st.q.timestamp)[0] / p.prior_close(spy, start) - 1
        for r in st.rows:
            if r["instrument_type"] in NONLINEAR_TYPES:
                key = f"{r['account_id']}/{r['instrument_id']}"
                _set_holding(calc, key, r["qty"] * r["start_price"] * m)
        _llm(calc, nonlinear_method="delta_one")

    f.calc.append(hook)


def c5(ctx: Ctx, f: Faults, rng: np.random.Generator) -> None:
    """Reconciliation break: the percent uses the CRM's booked total, which disagrees with the
    positions."""
    off = float(rng.uniform(0.02, 0.08)) * (1 if rng.random() < 0.5 else -1)

    def hook(calc: Calc, st: RunState) -> None:
        o = calc.output
        o["base"] = round(o["base"] * (1 + off), 2)
        _reprice_pct(o)
        calc.intermediate["base_source"] = "crm_booked_total"

    f.calc.append(hook)


def c6(ctx: Ctx, f: Faults, rng: np.random.Generator) -> None:
    """Multi-step arithmetic: the agent adds up the holdings itself and drops one term."""
    pick = float(rng.random())

    def hook(calc: Calc, st: RunState) -> None:
        o = calc.output
        keys = sorted(o["by_holding"], key=lambda k: (-abs(o["by_holding"][k]), k))
        if not keys:  # another mode emptied the scope
            return
        k = keys[int(pick * min(3, len(keys)))]
        o["dollar_impact"] = round(o["dollar_impact"] - o["by_holding"][k], 2)
        _reprice_pct(o)
        _llm(calc, method="summed_in_context")

    f.calc.append(hook)


def c7(ctx: Ctx, f: Faults, rng: np.random.Generator) -> None:
    """Basis points vs. percent: the percent is written as if it were basis points (/100)."""

    def hook(s: Sentence, st: RunState) -> None:
        assert st.calc is not None
        pct = st.calc.output["pct_impact"]
        for k, (tag, text) in enumerate(s):
            if tag == "main":
                s[k] = (tag, text.replace(f"({fmt_pct(pct)})", f"({fmt_pct(pct / 100)})"))

    f.answer.append(hook)


def _has_flow(ctx: Ctx) -> bool:
    flow = ctx.world.flow_today(ctx.q.household_id, ctx.q.timestamp.date())
    if flow is None:
        return False
    scoped = {p.account_id for p in ctx.positions}
    return flow[0] in scoped


def _late(ts: datetime) -> bool:
    return ts.hour * 60 + ts.minute >= 10 * 60 + 30


MODES_C: list[Mode] = [
    Mode("C1", lambda c: c.calc and _etf_count(c) > 1 and _late(c.q.timestamp), c1),
    Mode("C2", lambda c: c.calc and "bond_fund" in c.itypes(), c2),
    Mode("C3", lambda c: c.calc and _has_flow(c), c3),
    Mode("C4", lambda c: c.calc and bool(NONLINEAR_TYPES & c.itypes()), c4),
    Mode("C5", lambda c: c.calc, c5),
    Mode("C6", lambda c: c.calc and len(c.positions) >= 3, c6),
    Mode("C7", lambda c: c.calc, c7),
]
