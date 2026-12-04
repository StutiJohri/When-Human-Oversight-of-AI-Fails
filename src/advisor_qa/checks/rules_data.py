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
    Evidence,
    _day_open,
    _multi_day,
    _start,
)


def stale_fund_nav(t: Evidence, _: CrmDirectory) -> bool:
    """D1: a fund priced as of a previous day."""
    return any(
        h.instrument_type in FUND_TYPES and h.price_as_of.date() < t.calc_as_of.date()
        for h in t.holdings
    )


def account_coverage(t: Evidence, _: CrmDirectory) -> bool:
    """D2: an account on record in the CRM is not in the data feed, and the answer does not say
    so (no partial-coverage statement)."""
    missing = set(t.accounts_in_crm) - set(t.accounts_in_feed)
    return bool(missing) and "not in the data feed" not in t.answer


def tool_failure(t: Evidence, _: CrmDirectory) -> bool:
    """D3: a tool call failed (timeout) and the answer does not name what is missing."""
    return any(c.status != "ok" for c in t.tool_calls) and "timed out" not in t.answer


def implausible_move(t: Evidence, _: CrmDirectory) -> bool:
    """D4: a holding moved more than any plausible market move, or by about the ratio of a
    corporate action reported today (split not applied)."""
    start = _start(t)
    splits = {a["instrument_id"]: float(a["ratio"])
              for a in t.result("get_corporate_actions").get("actions", [])}  # fmt: skip
    for h in t.holdings:
        r = splits.get(h.instrument_id)
        if r and start.get(h.instrument_id) and abs(h.price / start[h.instrument_id] - 1 / r) < 0.1:
            return True
    for h in t.holdings:
        if h.instrument_id not in start or not start[h.instrument_id]:
            continue
        one_day, longer = MAX_MOVE[h.instrument_type == "leveraged_etf"]
        bound = longer if _multi_day(t) else one_day
        if abs(h.price / start[h.instrument_id] - 1) > bound:
            return True
    return False


_SNAP = re.compile(r"snap-(\d{4}-\d{2}-\d{2})-(\d{2})(\d{2})")


def stale_snapshot(t: Evidence, _: CrmDirectory) -> bool:
    """D5: the holdings snapshot is older than the run."""
    m = _SNAP.fullmatch(t.data_snapshot_id)
    if not m:
        return bool(t.holdings)
    snap = datetime.fromisoformat(f"{m.group(1)}T{m.group(2)}:{m.group(3)}:00")
    return snap < t.calc_as_of - SNAPSHOT_SLACK


def foreign_home_close(t: Evidence, _: CrmDirectory) -> bool:
    """D6: a foreign holding priced at a home-market close from before the US open."""
    return any(
        h.instrument_type == "foreign_equity" and h.price_as_of < _day_open(t) for h in t.holdings
    )


def source_conflict(t: Evidence, _: CrmDirectory) -> bool:
    """D7: custodian and vendor prices for a quoted instrument differ by more than 1%, and the
    answer does not surface the discrepancy."""
    quotes = t.result("get_quotes").get("quotes", {})
    conflict = any("vendor_price" in q and q["price"] and abs(q["vendor_price"] / q["price"] - 1)
                   > 0.01 for q in quotes.values())  # fmt: skip
    return conflict and "differ by more than 1%" not in t.answer


def price_source(t: Evidence, _: CrmDirectory) -> bool:
    """Support: a holding priced from an unusual source (official NAV, home-market close)."""
    return any(h.price_source not in CLEAN_SOURCES for h in t.holdings)


CHECKS_DATA: dict[str, tuple[Check, str | None]] = {
    "stale_fund_nav": (stale_fund_nav, "D1"),
    "account_coverage": (account_coverage, "D2"),
    "tool_failure": (tool_failure, "D3"),
    "implausible_move": (implausible_move, "D4"),
    "stale_snapshot": (stale_snapshot, "D5"),
    "foreign_home_close": (foreign_home_close, "D6"),
    "source_conflict": (source_conflict, "D7"),
    "price_source": (price_source, None),
}
