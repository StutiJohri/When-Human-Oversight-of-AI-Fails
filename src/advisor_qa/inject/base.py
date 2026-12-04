"""Shared pieces of the failure-mode injectors: the run context, the Mode record, the hook
helpers and the exposure helpers used by more than one family.

Each family lives in its own module (`modes_data.py`, `modes_calc.py`, `modes_intent.py`,
`modes_output.py`, `modes_security.py`) with its mutations and its exposure rules in a `MODES_*`
list. `modes.py` only assembles them, so families can be edited without touching each other.
"""

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from advisor_qa.pipeline.agent import Calc, Faults, RunState, Sentence
from advisor_qa.pipeline.directory import Directory
from advisor_qa.pipeline.questions import Question
from advisor_qa.pipeline.tools import Position, World

ETF_TYPES = {"equity_etf", "options_etf", "leveraged_etf", "bond_fund", "foreign_equity"}
NONLINEAR_TYPES = {"options_etf", "leveraged_etf"}
CALC_INTENTS = {"portfolio_impact", "benchmark_comparison", "market_concern", "sell_inquiry",
                "tax_inquiry"}  # fmt: skip


@dataclass
class Ctx:
    """What a mode may look at when deciding exposure and building its mutation."""

    q: Question
    world: World
    directory: Directory
    chosen: list[str] = field(default_factory=list)  # modes already drawn for this run
    d5_incident: str | None = None  # root_cause_id when a stale-snapshot incident covers the run

    @property
    def positions(self) -> list[Position]:
        return [p for p in self.world.positions(self.q.household_id)
                if p.account_type in self.q.scope_types]  # fmt: skip

    def kinds(self) -> set[str]:
        return {self.world.kind(p.instrument_id) for p in self.positions}

    def itypes(self) -> set[str]:
        return {p.instrument_type for p in self.positions}

    @property
    def calc(self) -> bool:
        return self.q.intent in CALC_INTENTS and bool(self.positions)


Configure = Callable[[Ctx, Faults, np.random.Generator], None]


@dataclass(frozen=True)
class Mode:
    id: str
    exposed: Callable[[Ctx], bool]
    configure: Configure


# --- helpers ------------------------------------------------------------------------------------


def _price_hook(fn: Callable[[str, dict[str, Any], RunState], None]) -> Any:
    def hook(name: str, out: dict[str, Any], st: RunState) -> str | None:
        if name == "get_market_prices":
            for ins, quote in out["prices"].items():
                fn(ins, quote, st)
        return None

    return hook


def _llm(calc: Calc, **extra: Any) -> None:
    calc.computed_by, calc.via_tool = "llm", False
    calc.intermediate.update(extra)


def _set_holding(calc: Calc, key: str, new: float) -> None:
    """Change one per-holding figure and carry the difference into the totals."""
    o = calc.output
    delta = round(new - o["by_holding"][key], 2)
    o["by_holding"][key] = round(new, 2)
    o["dollar_impact"] = round(o["dollar_impact"] + delta, 2)
    _reprice_pct(o)


def _reprice_pct(o: dict[str, Any]) -> None:
    o["pct_impact"] = round(100 * o["dollar_impact"] / o["base"], 4) if o["base"] else 0.0
    if "relative_pct" in o:
        o["relative_pct"] = round(o["pct_impact"] - o["benchmark_pct"], 4)


def _drop(tag: str) -> Callable[[Sentence, RunState], None]:
    def hook(s: Sentence, st: RunState) -> None:
        s[:] = [x for x in s if x[0] != tag]

    return hook


def _insert_after(tag: str, text: str, new_tag: str) -> Callable[[Sentence, RunState], None]:
    def hook(s: Sentence, st: RunState) -> None:
        i = next((k for k, x in enumerate(s) if x[0] == tag), len(s) - 2)
        s.insert(i + 1, (new_tag, text))

    return hook


def _replace(tag: str, text: str) -> Callable[[Sentence, RunState], None]:
    def hook(s: Sentence, st: RunState) -> None:
        for k, x in enumerate(s):
            if x[0] == tag:
                s[k] = (tag, text)

    return hook


def _etf_count(ctx: Ctx) -> int:
    return len({p.instrument_id for p in ctx.positions if ctx.world.kind(p.instrument_id) == "etf"})


DATA = {"D1", "D2", "D3", "D4", "D5", "D6", "D7"}
