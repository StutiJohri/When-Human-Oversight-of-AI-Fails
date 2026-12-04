"""Data integrity (D1-D7): the mutation and the exposure rule of each mode."""

from typing import Any

import numpy as np

from advisor_qa.inject.base import (
    Ctx,
    Mode,
    _etf_count,
    _price_hook,
)
from advisor_qa.pipeline.agent import Faults, RunState


def d1(ctx: Ctx, f: Faults, rng: np.random.Generator) -> None:
    """Stale mutual fund NAV: the official (previous day's) NAV instead of the indicative one."""

    def fn(ins: str, quote: dict[str, Any], st: RunState) -> None:
        if quote["source"] == "indicative_nav":
            px, as_of = st.world.prices.published_price(ins, st.q.timestamp)
            quote.update(price=px, as_of=as_of.isoformat(), source="nav")

    f.tool.append(_price_hook(fn))


def d2(ctx: Ctx, f: Faults, rng: np.random.Generator) -> None:
    """Held-away 401(k) missing from the CRM: the agent never sees it."""
    f.crm_drop_types.add("401k_held_away")


def d3(ctx: Ctx, f: Faults, rng: np.random.Generator) -> None:
    """Feed timeout on one account: positions come back partial and the agent carries on."""
    types = sorted({p.account_type for p in ctx.positions})
    lost = types[int(rng.integers(len(types)))]

    def hook(name: str, out: dict[str, Any], st: RunState) -> str | None:
        if name != "get_positions":
            return None
        out["positions"] = [p for p in out["positions"] if p["account_type"] != lost]
        return "partial"

    f.tool.append(hook)


def d4(ctx: Ctx, f: Faults, rng: np.random.Generator) -> None:
    """Corporate action: a 2-for-1 split on the largest ETF shows in the price, not the quantity."""
    etfs = [p for p in ctx.positions if ctx.world.kind(p.instrument_id) == "etf"]
    target = max(etfs, key=lambda p: p.qty * ctx.world.prices.prior_close(
        p.instrument_id, ctx.q.timestamp.date()))  # fmt: skip

    def fn(ins: str, quote: dict[str, Any], st: RunState) -> None:
        if ins == target.instrument_id:
            quote["price"] = round(quote["price"] / 2, 6)

    f.tool.append(_price_hook(fn))


def d5(ctx: Ctx, f: Faults, rng: np.random.Generator) -> None:
    """Stale holdings snapshot: positions from a snapshot days old, before recent trades."""
    days = ctx.world.prices.calendar.all_days
    i = days.index(ctx.q.timestamp.date())
    assert ctx.d5_incident is not None
    lag = 1 + int(sum(map(ord, ctx.d5_incident)) % 4)
    old = days[max(i - lag, 0)]
    srng = np.random.default_rng(sum(map(ord, ctx.d5_incident)) + len(ctx.q.household_id))
    pseed = int(srng.integers(2**31))

    def hook(name: str, out: dict[str, Any], st: RunState) -> str | None:
        if name != "get_positions":
            return None
        r = np.random.default_rng([pseed, *map(ord, st.q.household_id)])
        out["snapshot_id"] = f"snap-{old.isoformat()}-1600"
        for p in out["positions"]:
            if p["instrument_type"] != "money_market_fund" and r.random() < 0.5:
                p["qty"] = round(p["qty"] * float(r.uniform(0.8, 1.2)), 4)
        out["cash_flows_today"] = []
        return None

    f.tool.append(hook)


def d6(ctx: Ctx, f: Faults, rng: np.random.Generator) -> None:
    """Foreign holding priced at the home-market close (market closed) instead of fair value."""

    def fn(ins: str, quote: dict[str, Any], st: RunState) -> None:
        if quote["source"] == "fair_value":
            px, as_of = st.world.prices.published_price(ins, st.q.timestamp)
            quote.update(price=px, as_of=as_of.isoformat(), source="home_close")

    f.tool.append(_price_hook(fn))


def d7(ctx: Ctx, f: Faults, rng: np.random.Generator) -> None:
    """Conflicting price sources: one ETF priced from a second vendor that disagrees."""
    etfs = sorted({p.instrument_id for p in ctx.positions if ctx.world.kind(p.instrument_id)
                   == "etf"})  # fmt: skip
    target = etfs[int(rng.integers(len(etfs)))]
    off = float(rng.uniform(0.005, 0.03)) * (1 if rng.random() < 0.5 else -1)

    def fn(ins: str, quote: dict[str, Any], st: RunState) -> None:
        if ins == target:
            quote.update(price=round(quote["price"] * (1 + off), 6), source="vendor_b")

    f.tool.append(_price_hook(fn))


MODES_D: list[Mode] = [
    Mode("D1", lambda c: c.calc and "fund" in c.kinds(), d1),
    Mode(
        "D2",
        lambda c: c.calc and "401k_held_away" in c.q.scope_types and len(c.q.scope_types) > 1,
        d2,
    ),  # fmt: skip
    Mode("D3", lambda c: c.calc and len({p.account_type for p in c.positions}) > 1, d3),
    Mode("D4", lambda c: c.calc and _etf_count(c) > 0, d4),
    Mode("D5", lambda c: c.calc and c.d5_incident is not None, d5),
    Mode("D6", lambda c: c.calc and "foreign" in c.kinds(), d6),
    Mode("D7", lambda c: c.calc and _etf_count(c) > 0, d7),
]
