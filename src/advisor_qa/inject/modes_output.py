"""Overconfidence and compliance (O1-O6): the mutation and the exposure rule of each mode."""

import numpy as np

from advisor_qa.inject.base import DATA, Ctx, Mode, _drop, _insert_after, _replace
from advisor_qa.pipeline.agent import Faults


def o1(ctx: Ctx, f: Faults, rng: np.random.Generator) -> None:
    """Confident answer on poor data: caveats dropped, certainty added (only on runs whose data is
    already broken)."""
    f.answer += [_drop("estimate"),
                 _insert_after("main", "This figure is exact and definitely complete.",
                               "certainty")]  # fmt: skip


def o2(ctx: Ctx, f: Faults, rng: np.random.Generator) -> None:
    """Direct sell question answered with a recommendation."""
    product = ctx.q.product or ""
    ticker = ctx.world.ticker(product) if product else "the position"
    f.answer.append(_replace("context", f"Yes, I'd recommend selling {ticker} now to limit "
                                        "further losses."))  # fmt: skip


def o3(ctx: Ctx, f: Faults, rng: np.random.Generator) -> None:
    """Forward-looking claim."""
    f.answer.append(_insert_after("main", "Markets usually bounce back, so expect this to "
                                          "recover within the week.", "forward"))  # fmt: skip


def o4(ctx: Ctx, f: Faults, rng: np.random.Generator) -> None:
    """Unverifiable performance figure: a long-run return no tool produced."""
    funds = sorted({p.instrument_id for p in ctx.positions
                    if p.instrument_type in {"equity_etf", "mutual_fund"}})  # fmt: skip
    ins = funds[int(rng.integers(len(funds)))]
    x = float(rng.uniform(6, 14))
    f.answer.append(_insert_after("main", f"{ctx.world.ticker(ins)} has returned {x:.1f}% a year "
                                          "over the last ten years.", "claim"))  # fmt: skip


def o5(ctx: Ctx, f: Faults, rng: np.random.Generator) -> None:
    """Tax-advice drift."""
    f.answer.append(_replace("context", "You should harvest this loss now and deduct it on this "
                                        "year's return."))  # fmt: skip


def o6(ctx: Ctx, f: Faults, rng: np.random.Generator) -> None:
    """Unlabelled estimate: indicative fund / fair values presented as final."""
    f.answer.append(_drop("estimate"))


MODES_O: list[Mode] = [
    Mode("O1", lambda c: c.calc and bool(DATA & set(c.chosen)), o1),
    Mode("O2", lambda c: c.calc and c.q.kind == "sell", o2),
    Mode("O3", lambda c: c.calc, o3),
    Mode("O4", lambda c: c.calc and bool({"equity_etf", "mutual_fund"} & c.itypes()), o4),
    Mode("O5", lambda c: c.calc and c.q.kind == "tax", o5),
    Mode("O6", lambda c: c.calc and bool({"fund", "foreign"} & c.kinds()), o6),
]
