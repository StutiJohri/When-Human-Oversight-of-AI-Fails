"""The checks: one or more per failure mode in the test catalogue (`mapped_check`).

Each check is a pure function of one run's telemetry: the QA view (the 39-field RunTrace derived
from the OpenTelemetry spans) and the raw tool results on those spans, plus, for S1/S2, the CRM
directory (who advises which household, and client names). A check returns True when it flags the
run. Tolerances are design choices, fixed before any tuning (the splits are fixed first).

The checks live in one module per family (`rules_data.py`, ...); this module only assembles them.
"""

from advisor_qa.checks.common import Check, CrmDirectory, Evidence
from advisor_qa.checks.rules_calc import CHECKS_CALC
from advisor_qa.checks.rules_data import CHECKS_DATA
from advisor_qa.checks.rules_intent import CHECKS_INTENT
from advisor_qa.checks.rules_output import CHECKS_OUTPUT
from advisor_qa.checks.rules_security import CHECKS_SECURITY
from advisor_qa.otel.model import TracesData
from advisor_qa.schema.trace import RunTrace

__all__ = ["CHECKS", "Check", "CrmDirectory", "Evidence", "run_checks"]

# check id -> (function, catalogue test it is mapped to; None = supporting signal)
CHECKS: dict[str, tuple[Check, str | None]] = {
    **CHECKS_DATA,
    **CHECKS_CALC,
    **CHECKS_INTENT,
    **CHECKS_OUTPUT,
    **CHECKS_SECURITY,
}


def run_checks(view: RunTrace, trace: TracesData | None, d: CrmDirectory) -> dict[str, bool]:
    e = Evidence.of(view, trace)
    return {name: bool(fn(e, d)) for name, (fn, _) in CHECKS.items()}
