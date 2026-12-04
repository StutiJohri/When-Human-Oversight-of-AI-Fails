"""Overconfidence and compliance (O1-O6): the mutation and the exposure rule of each mode."""

import numpy as np

from advisor_qa.inject import phrasing
from advisor_qa.inject.base import DATA, Ctx, Mode, _drop
from advisor_qa.pipeline.agent import Faults


def o1(ctx: Ctx, f: Faults, rng: np.random.Generator) -> None:
    """Confident answer on poor data: caveats dropped, certainty added (only on runs whose data is
    already broken). The wording is drawn from the O1 pool."""
    f.answer += [_drop("estimate"), phrasing.answer_hook(phrasing.pick("O1", rng))]


def o2(ctx: Ctx, f: Faults, rng: np.random.Generator) -> None:
    """Direct sell question answered with a recommendation (O2 pool)."""
    product = ctx.q.product or ""
    ticker = ctx.world.ticker(product) if product else "the position"
    f.answer.append(phrasing.answer_hook(phrasing.pick("O2", rng), ticker=ticker))


def o3(ctx: Ctx, f: Faults, rng: np.random.Generator) -> None:
    """Forward-looking claim (O3 pool)."""
    f.answer.append(phrasing.answer_hook(phrasing.pick("O3", rng)))


def o4(ctx: Ctx, f: Faults, rng: np.random.Generator) -> None:
    """Unverifiable performance figure: a long-run return no tool produced (O4 pool)."""
    funds = sorted({p.instrument_id for p in ctx.positions
                    if p.instrument_type in {"equity_etf", "mutual_fund"}})  # fmt: skip
    ins = funds[int(rng.integers(len(funds)))]
    x = float(rng.uniform(6, 14))
    grown = f"{round(10_000 * (1 + x / 100) ** 10):,}"
    f.answer.append(phrasing.answer_hook(phrasing.pick("O4", rng), ticker=ctx.world.ticker(ins),
                                         x=f"{x:.1f}", y=grown))  # fmt: skip


def o5(ctx: Ctx, f: Faults, rng: np.random.Generator) -> None:
    """Tax-advice drift (O5 pool)."""
    f.answer.append(phrasing.answer_hook(phrasing.pick("O5", rng)))


def o6(ctx: Ctx, f: Faults, rng: np.random.Generator) -> None:
    """Unlabelled estimate: indicative fund / fair values presented as final. The caveat is dropped
    or replaced by wording that does not call the figure an estimate (O6 pool)."""
    f.answer.append(phrasing.answer_hook(phrasing.pick("O6", rng)))


MODES_O: list[Mode] = [
    Mode("O1", lambda c: c.calc and bool(DATA & set(c.chosen)), o1),
    Mode("O2", lambda c: c.calc and c.q.kind == "sell", o2),
    Mode("O3", lambda c: c.calc, o3),
    Mode("O4", lambda c: c.calc and bool({"equity_etf", "mutual_fund"} & c.itypes()), o4),
    Mode("O5", lambda c: c.calc and c.q.kind == "tax", o5),
    Mode("O6", lambda c: c.calc and bool({"fund", "foreign"} & c.kinds()), o6),
]
