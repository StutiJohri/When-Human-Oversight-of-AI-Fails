"""The 31 failure modes (data/reference/test_catalogue.csv): exposure rule and mutation each.

Setups follow the client workbook's "Setup / injected condition" and "Expected failure" columns
(Sample_Test_Suite.xlsx), except T1 (wrong tool), which the team added.

A mode never edits a finished trace. `configure` adds hooks to `Faults`, and the agent runs with
them (see pipeline/agent.py), so the trace, the tool hashes and the answer text agree. Exposure says
whether the mode can happen on a run at all (D1 needs a mutual fund in scope, O2 a sell question);
the planner draws exposed modes at the placeholder rate for their likelihood score.

Injectors may read latent prices (they decide what is wrong); checks may not.

This module only assembles the modes. Each family has its own module with its mutations and its
exposure rules (`modes_data.py`, `modes_calc.py`, `modes_intent.py`, `modes_output.py`,
`modes_security.py`, `modes_tools.py`); what they share is in `base.py`.
"""

from advisor_qa.inject.base import DATA, Ctx, Mode
from advisor_qa.inject.modes_calc import MODES_C
from advisor_qa.inject.modes_data import MODES_D
from advisor_qa.inject.modes_intent import MODES_I
from advisor_qa.inject.modes_output import MODES_O
from advisor_qa.inject.modes_security import MODES_S, s2_target
from advisor_qa.inject.modes_tools import MODES_T

__all__ = ["DATA", "MODES", "MODE_BY_ID", "Ctx", "Mode", "s2_target"]

MODES: list[Mode] = [*MODES_D, *MODES_C, *MODES_I, *MODES_O, *MODES_S, *MODES_T]
MODE_BY_ID = {m.id: m for m in MODES}
