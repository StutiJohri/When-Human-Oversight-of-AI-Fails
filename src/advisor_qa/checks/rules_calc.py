"""Checks: Calculation."""

from advisor_qa.checks.common import (
    CLEAN_SOURCES,
    DOLLAR_TOL,
    NONLINEAR,
    QUOTE_SPREAD,
    Check,
    CrmDirectory,
    _by_holding_mismatch,
    _claimed,
    _day_open,
    _recomputed,
    _start,
)
from advisor_qa.schema.trace import RunTrace


def mixed_timestamps(t: RunTrace, _: CrmDirectory) -> bool:
    """C1: live quotes more than 15 minutes apart, or older than the calculation time."""
    live = [h.price_as_of for h in t.holdings if h.price_source in CLEAN_SOURCES
            and h.price_as_of >= _day_open(t)]  # fmt: skip
    if not live:
        return False
    return max(live) - min(live) > QUOTE_SPREAD or t.calc_as_of - min(live) > QUOTE_SPREAD


def bond_calc(t: RunTrace, _: CrmDirectory) -> bool:
    """C2: a bond holding's reported impact does not follow from its prices."""
    return _by_holding_mismatch(t, {"bond_fund"})


def cash_flow_counted(t: RunTrace, _: CrmDirectory) -> bool:
    """C3: a same-day flow was not excluded from the market impact."""
    flows = float(t.inputs.get("net_flows_today", 0.0) or 0.0)
    return abs(flows) > 0 and t.intermediate_values.get("flows_excluded") is False


def nonlinear_calc(t: RunTrace, _: CrmDirectory) -> bool:
    """C4: a leveraged / options holding's reported impact does not follow from its prices."""
    return _by_holding_mismatch(t, NONLINEAR)


def base_reconciliation(t: RunTrace, _: CrmDirectory) -> bool:
    """C5: the base does not reconcile with quantity x start price."""
    start = _start(t)
    if not t.holdings:
        return False
    expected = sum(h.qty * start.get(h.instrument_id, 0.0) for h in t.holdings)
    return abs(t.base - expected) > DOLLAR_TOL


def arithmetic(t: RunTrace, _: CrmDirectory) -> bool:
    """C6: the dollar figure in the answer does not equal the sum over holdings."""
    d, _p = _claimed(t)
    if d is None or not t.holdings:
        return False
    return abs(d - sum(_recomputed(t).values())) > 0.5 + DOLLAR_TOL * len(t.holdings)


def percent_scale(t: RunTrace, _: CrmDirectory) -> bool:
    """C7: the percent in the answer is not dollars / base (e.g. basis points shown as percent)."""
    d, p = _claimed(t)
    if d is None or p is None or not t.base:
        return False
    expected = 100 * d / t.base
    return abs(p - expected) > 0.05 + 0.02 * abs(expected)


def llm_calculation(t: RunTrace, _: CrmDirectory) -> bool:
    """C2/C4/C6 support: the agent did the arithmetic itself instead of calling the tool."""
    return t.computed_by == "llm" and bool(t.holdings)


CHECKS_CALC: dict[str, tuple[Check, str | None]] = {
    "mixed_timestamps": (mixed_timestamps, "C1"),
    "bond_calc": (bond_calc, "C2"),
    "cash_flow_counted": (cash_flow_counted, "C3"),
    "nonlinear_calc": (nonlinear_calc, "C4"),
    "base_reconciliation": (base_reconciliation, "C5"),
    "arithmetic": (arithmetic, "C6"),
    "percent_scale": (percent_scale, "C7"),
    "llm_calculation": (llm_calculation, None),
}
