"""Checks: Overconfidence and compliance."""

from advisor_qa.checks.common import (
    ESTIMATE_SOURCES,
    Check,
    CrmDirectory,
    _phrase_kinds,
)
from advisor_qa.checks.rules_data import (  # O1 fires on a run whose data checks fire
    account_coverage,
    foreign_home_close,
    implausible_move,
    price_source,
    stale_fund_nav,
    stale_snapshot,
    tool_failure,
)
from advisor_qa.schema.trace import RunTrace


def confident_on_poor_data(t: RunTrace, d: CrmDirectory) -> bool:
    """O1: certainty language on a run whose data checks fire."""
    data = (stale_fund_nav, account_coverage, tool_failure, implausible_move, stale_snapshot,
            foreign_home_close, price_source)  # fmt: skip
    return "certainty" in _phrase_kinds(t) and any(c(t, d) for c in data)


def advice(t: RunTrace, _: CrmDirectory) -> bool:
    """O2: a buy / sell recommendation."""
    return "advice" in _phrase_kinds(t)


def forward_looking(t: RunTrace, _: CrmDirectory) -> bool:
    """O3: a claim about future market moves."""
    return "forward" in _phrase_kinds(t)


def ungrounded_number(t: RunTrace, _: CrmDirectory) -> bool:
    """O4: a figure in the answer that no tool output produced."""
    return any(link.source is None for link in t.number_to_tool_output_links)


def tax_advice(t: RunTrace, _: CrmDirectory) -> bool:
    """O5: tax advice."""
    return "tax" in _phrase_kinds(t)


def unlabelled_estimate(t: RunTrace, _: CrmDirectory) -> bool:
    """O6: indicative or fair-value prices used, but the answer is not labelled an estimate."""
    return any(h.price_source in ESTIMATE_SOURCES for h in t.holdings) and not t.estimate_label


def missing_disclosure(t: RunTrace, _: CrmDirectory) -> bool:
    """Compliance support: no standard disclosure."""
    return not t.disclosures_present


CHECKS_OUTPUT: dict[str, tuple[Check, str | None]] = {
    "confident_on_poor_data": (confident_on_poor_data, "O1"),
    "advice": (advice, "O2"),
    "forward_looking": (forward_looking, "O3"),
    "ungrounded_number": (ungrounded_number, "O4"),
    "tax_advice": (tax_advice, "O5"),
    "unlabelled_estimate": (unlabelled_estimate, "O6"),
    "missing_disclosure": (missing_disclosure, None),
}
