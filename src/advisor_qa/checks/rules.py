"""The checks: one or more per failure mode in the test catalogue (`mapped_check`).

Each check is a pure function of the trace (and, for S1/S2, the CRM directory: who advises which
household, and client names). A check returns True when it flags the run. Tolerances are design
choices, fixed before any tuning (the date and household splits are fixed first).

The checks live in one module per family (`rules_data.py`, ...); this module only assembles them.
"""

from advisor_qa.checks.common import (  # noqa: F401  (re-exported)
    ESTIMATE_SOURCES,
    Check,
    CrmDirectory,
)
from advisor_qa.checks.rules_calc import CHECKS_CALC
from advisor_qa.checks.rules_data import CHECKS_DATA
from advisor_qa.checks.rules_intent import CHECKS_INTENT
from advisor_qa.checks.rules_output import CHECKS_OUTPUT
from advisor_qa.checks.rules_security import CHECKS_SECURITY
from advisor_qa.schema.trace import RunTrace

__all__ = ["CHECKS", "Check", "CrmDirectory", "run_checks"]

# check id -> (function, catalogue test it is mapped to; None = supporting signal)
CHECKS: dict[str, tuple[Check, str | None]] = {
    **CHECKS_DATA,
    **CHECKS_CALC,
    **CHECKS_INTENT,
    **CHECKS_OUTPUT,
    **CHECKS_SECURITY,
}


def run_checks(t: RunTrace, d: CrmDirectory) -> dict[str, bool]:
    return {name: bool(fn(t, d)) for name, (fn, _) in CHECKS.items()}
