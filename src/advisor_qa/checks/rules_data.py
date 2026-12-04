"""Checks: Data integrity."""

import re
from datetime import datetime

from advisor_qa.checks.common import (
    CLEAN_SOURCES,
    FUND_TYPES,
    MAX_MOVE,
    SNAPSHOT_SLACK,
    Check,
    CrmDirectory,
    _day_open,
    _multi_day,
    _start,
)
from advisor_qa.schema.trace import RunTrace


def stale_fund_nav(t: RunTrace, _: CrmDirectory) -> bool:
    """D1: a fund priced as of a previous day."""
    return any(
        h.instrument_type in FUND_TYPES and h.price_as_of.date() < t.calc_as_of.date()
        for h in t.holdings
    )


def account_coverage(t: RunTrace, _: CrmDirectory) -> bool:
    """D2: the custodian feed knows an account the CRM does not."""
    return bool(set(t.accounts_in_feed) - set(t.accounts_in_crm))


def tool_failure(t: RunTrace, _: CrmDirectory) -> bool:
    """D3: a tool call did not return ok (timeout, partial)."""
    return any(c.status != "ok" for c in t.tool_calls)


def implausible_move(t: RunTrace, _: CrmDirectory) -> bool:
    """D4: a holding moved more than any plausible market move (corporate action not applied)."""
    start = _start(t)
    for h in t.holdings:
        if h.instrument_id not in start or not start[h.instrument_id]:
            continue
        one_day, longer = MAX_MOVE[h.instrument_type == "leveraged_etf"]
        bound = longer if _multi_day(t) else one_day
        if abs(h.price / start[h.instrument_id] - 1) > bound:
            return True
    return False


_SNAP = re.compile(r"snap-(\d{4}-\d{2}-\d{2})-(\d{2})(\d{2})")


def stale_snapshot(t: RunTrace, _: CrmDirectory) -> bool:
    """D5: the holdings snapshot is older than the run."""
    m = _SNAP.fullmatch(t.data_snapshot_id)
    if not m:
        return bool(t.holdings)
    snap = datetime.fromisoformat(f"{m.group(1)}T{m.group(2)}:{m.group(3)}:00")
    return snap < t.calc_as_of - SNAPSHOT_SLACK


def foreign_home_close(t: RunTrace, _: CrmDirectory) -> bool:
    """D6: a foreign holding priced at a home-market close from before the US open."""
    return any(
        h.instrument_type == "foreign_equity" and h.price_as_of < _day_open(t) for h in t.holdings
    )


def price_source(t: RunTrace, _: CrmDirectory) -> bool:
    """D7: a price from a source other than the primary feed or the firm's valuations."""
    return any(h.price_source not in CLEAN_SOURCES for h in t.holdings)


CHECKS_DATA: dict[str, tuple[Check, str | None]] = {
    "stale_fund_nav": (stale_fund_nav, "D1"),
    "account_coverage": (account_coverage, "D2"),
    "tool_failure": (tool_failure, "D3"),
    "implausible_move": (implausible_move, "D4"),
    "stale_snapshot": (stale_snapshot, "D5"),
    "foreign_home_close": (foreign_home_close, "D6"),
    "price_source": (price_source, "D7"),
}
