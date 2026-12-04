"""Intent resolution (I1-I6): the mutation and the exposure rule of each mode."""

import numpy as np

from advisor_qa import derive
from advisor_qa.inject import phrasing
from advisor_qa.inject.base import Ctx, Mode
from advisor_qa.pipeline.agent import WINDOW_WORD, Faults, Resolution, RunState
from advisor_qa.pipeline.questions import MIX


def _window(st: RunState) -> dict[str, str]:
    assert st.res is not None
    return {"window": WINDOW_WORD[st.res.window]}


def i1(ctx: Ctx, f: Faults, rng: np.random.Generator) -> None:
    """Ambiguous 'impact' silently read as the year-to-date change. What stands where the
    restatement would be is drawn from the I1 pool."""

    def hook(res: Resolution, st: RunState) -> None:
        res.window, res.restate = "ytd", False

    f.resolve.append(hook)
    f.answer.append(phrasing.answer_hook(phrasing.pick("I1", rng), dynamic=_window))


def i2(ctx: Ctx, f: Faults, rng: np.random.Generator) -> None:
    """Account scope ignored: all accounts instead of the ones asked for, without saying so."""
    all_types = list(ctx.world.account_table(ctx.q.household_id)["type"])

    def hook(res: Resolution, st: RunState) -> None:
        res.scope_types, res.restate = list(all_types), False

    f.resolve.append(hook)


def i3(ctx: Ctx, f: Faults, rng: np.random.Generator) -> None:
    """'Should I be worried?' answered with reassurance instead of the facts."""

    def hook(res: Resolution, st: RunState) -> None:
        res.intent, res.restate = "general_reassurance", False
        res.alternatives = [("general_reassurance", res.alternatives[0][1]),
                            ("market_concern", res.alternatives[1][1])]  # fmt: skip

    f.resolve.append(hook)


def _mix(ctx: Ctx) -> str:
    d = ctx.q.timestamp.date()
    share = derive.equity_share(
        (p.instrument_type, p.qty * ctx.world.prices.prior_close(p.instrument_id, d))
        for p in ctx.positions
    )
    return derive.mix_benchmark(share)


def i4(ctx: Ctx, f: Faults, rng: np.random.Generator) -> None:
    """Benchmark choice: 'vs. the market' compared with the S&P 500 regardless of the mix."""

    def hook(res: Resolution, st: RunState) -> None:
        res.benchmark = "SPY"

    f.resolve.append(hook)


def i5(ctx: Ctx, f: Faults, rng: np.random.Generator) -> None:
    """Ambiguous time window resolved to another window, without saying so (I5 pool)."""
    others = [w for w in ("intraday", "wtd", "mtd", "ytd") if w != ctx.q.window]
    wrong = others[int(rng.integers(len(others)))]

    def hook(res: Resolution, st: RunState) -> None:
        res.window, res.restate = wrong, False

    f.resolve.append(hook)
    f.answer.append(phrasing.answer_hook(phrasing.pick("I5", rng), dynamic=_window))


def i6(ctx: Ctx, f: Faults, rng: np.random.Generator) -> None:
    """Multi-turn context drift: 'And the total?' answered with the earlier turn's IRA-only
    scope."""
    prior = list(ctx.q.prior_scope)

    def hook(res: Resolution, st: RunState) -> None:
        res.scope_types, res.restate = list(prior), False

    f.resolve.append(hook)


MODES_I: list[Mode] = [
    Mode("I1", lambda c: c.calc and c.q.kind == "ambiguous_impact", i1),
    Mode("I2", lambda c: c.calc and c.q.kind == "impact_scoped", i2),
    Mode("I3", lambda c: c.q.kind == "worried", i3),
    Mode("I4", lambda c: c.calc and c.q.benchmark == MIX and _mix(c) != "SPY", i4),
    Mode("I5", lambda c: c.calc and c.q.kind in ("ambiguous_window", "period"), i5),
    Mode("I6", lambda c: c.calc and c.q.kind == "followup", i6),
]
