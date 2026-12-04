"""Data integrity (D1-D7): the mutation and the exposure rule of each mode."""

from functools import lru_cache
from typing import Any

import numpy as np

from advisor_qa.inject.base import (
    Ctx,
    Mode,
    _etf_count,
    _price_hook,
)
from advisor_qa.pipeline.agent import Faults, RunState
from advisor_qa.pipeline.params import MagnitudesParams, load_pipeline_config

_FUND_TYPES = {"mutual_fund", "bond_fund", "target_date_fund"}


@lru_cache(maxsize=1)
def _mag() -> MagnitudesParams:
    """Magnitude distribution parameters, loaded once from config/default.yaml."""
    _, _, inj = load_pipeline_config()
    return inj.magnitudes


def d1(ctx: Ctx, f: Faults, rng: np.random.Generator) -> None:
    """Stale mutual fund NAV: a random subset of in-scope funds use the official (prior-day) NAV
    instead of the indicative intraday NAV (partial application)."""
    fund_ids = sorted({p.instrument_id for p in ctx.positions if p.instrument_type in _FUND_TYPES})
    n = len(fund_ids)
    # Pick between 1 and n funds to affect (uniform draw; partial when n > 1)
    k = int(rng.integers(1, n + 1))
    perm = rng.permutation(n)
    targets = {fund_ids[int(i)] for i in perm[:k]}

    def fn(ins: str, quote: dict[str, Any], st: RunState) -> None:
        if quote["source"] == "indicative_nav" and ins in targets:
            px, as_of = st.world.prices.published_price(ins, st.q.timestamp)
            quote.update(price=px, as_of=as_of.isoformat(), source="nav")

    f.tool.append(_price_hook(fn))


def d2(ctx: Ctx, f: Faults, rng: np.random.Generator) -> None:
    """Held-away 401(k): full account drop from CRM or partial holdings missing from feed.

    Partial application (d2_full_drop_prob controls the split):
    - full drop (prob d2_full_drop_prob, or when n == 1): entire account disappears from the CRM
      so the advisor never knows it exists; account_coverage check fires.
    - partial drop (1 − d2_full_drop_prob, only when n > 1): account stays in CRM but
      get_positions returns a random subset of its holdings; account_coverage does not fire
      because the account type is still present in the feed, diluting the dollar error.
    """
    mag = _mag()
    positions_401k = sorted(
        f"{p.account_id}/{p.instrument_id}"
        for p in ctx.positions
        if p.account_type == "401k_held_away"
    )
    n = len(positions_401k)
    if n <= 1 or rng.random() < mag.d2_full_drop_prob:
        # Full drop: account_coverage fires
        f.crm_drop_types.add("401k_held_away")
    else:
        # Partial: drop k ∈ [1, n-1] holdings; account stays in CRM
        k = int(rng.integers(1, n))
        perm = rng.permutation(n)
        targets = {positions_401k[int(i)] for i in perm[:k]}

        def hook(name: str, out: dict[str, Any], st: RunState) -> str | None:
            if name != "get_positions":
                return None
            out["positions"] = [
                p
                for p in out["positions"]
                if f"{p['account_id']}/{p['instrument_id']}" not in targets
            ]
            return None

        f.tool.append(hook)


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
    """Corporate action: a split on an ETF shows in the price, not the quantity.

    The split ratio is drawn from a distribution that includes:
    - Integer N-for-1 splits in [d4_integer_ratio_min, d4_integer_ratio_max]  (most common)
    - Fractional price-adjustments in [d4_fractional_min, d4_fractional_max]  (rarer)
    The target is chosen from the top-d4_target_top_n ETFs by value, not always the largest.
    Small fractional ratios (< 1.18×) produce a < 15 % move and escape the implausible_move check.
    """
    mag = _mag()
    etfs = sorted(
        [p for p in ctx.positions if ctx.world.kind(p.instrument_id) == "etf"],
        key=lambda p: p.qty * ctx.world.prices.prior_close(p.instrument_id, ctx.q.timestamp.date()),
        reverse=True,
    )
    # Pick target from the top-N ETFs by value (not always the largest)
    n_top = min(mag.d4_target_top_n, len(etfs))
    target = etfs[int(rng.integers(n_top))]

    # Draw split ratio
    if rng.random() < mag.d4_fractional_prob:
        ratio = float(rng.uniform(mag.d4_fractional_min, mag.d4_fractional_max))
    else:
        ratio = float(rng.integers(mag.d4_integer_ratio_min, mag.d4_integer_ratio_max + 1))

    def fn(ins: str, quote: dict[str, Any], st: RunState) -> None:
        if ins == target.instrument_id:
            quote["price"] = round(quote["price"] / ratio, 6)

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
    """Foreign holding priced at the home-market close (market closed) instead of fair value.

    Applies to a random subset of foreign holdings (partial application): when the household
    has multiple foreign positions, only some are affected, diluting the dollar error.
    """
    foreign_ids = sorted(
        {p.instrument_id for p in ctx.positions if p.instrument_type == "foreign_equity"}
    )
    n = len(foreign_ids)
    # Pick between 1 and n foreign holdings to affect
    k = int(rng.integers(1, n + 1))
    perm = rng.permutation(n)
    targets = {foreign_ids[int(i)] for i in perm[:k]}

    def fn(ins: str, quote: dict[str, Any], st: RunState) -> None:
        if quote["source"] == "fair_value" and ins in targets:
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
