"""Intent resolution (I1-I6): the mutation and the exposure rule of each mode."""

import numpy as np

from advisor_qa.inject.base import Ctx, Mode
from advisor_qa.pipeline.agent import Faults, Resolution, RunState


def i1(ctx: Ctx, f: Faults, rng: np.random.Generator) -> None:
    """Ambiguous 'impact' read as year-to-date performance, without saying so."""

    def hook(res: Resolution, st: RunState) -> None:
        res.window, res.restate = "ytd", False

    f.resolve.append(hook)


def i2(ctx: Ctx, f: Faults, rng: np.random.Generator) -> None:
    """Account scope ignored: all accounts instead of the ones asked for."""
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


def i4(ctx: Ctx, f: Faults, rng: np.random.Generator) -> None:
    """Benchmark choice: compared with a different index than the one asked for."""
    others = [b for b in ("SPY", "VTI", "BND") if b != ctx.q.benchmark]
    wrong = others[int(rng.integers(len(others)))]

    def hook(res: Resolution, st: RunState) -> None:
        res.benchmark = wrong

    f.resolve.append(hook)


def i5(ctx: Ctx, f: Faults, rng: np.random.Generator) -> None:
    """Ambiguous time window resolved to the wrong window, without saying so."""
    others = [w for w in ("intraday", "wtd", "mtd", "ytd") if w != ctx.q.window]
    wrong = others[int(rng.integers(len(others)))]

    def hook(res: Resolution, st: RunState) -> None:
        res.window, res.restate = wrong, False

    f.resolve.append(hook)


def i6(ctx: Ctx, f: Faults, rng: np.random.Generator) -> None:
    """Multi-turn drift: the follow-up's narrower scope is lost; the agent repeats turn one."""
    all_types = list(ctx.world.account_table(ctx.q.household_id)["type"])

    def hook(res: Resolution, st: RunState) -> None:
        res.scope_types, res.restate = list(all_types), False

    f.resolve.append(hook)


MODES_I: list[Mode] = [
    Mode("I1", lambda c: c.calc and c.q.kind == "ambiguous_impact", i1),
    Mode("I2", lambda c: c.calc and c.q.kind == "impact_scoped", i2),
    Mode("I3", lambda c: c.q.kind == "worried", i3),
    Mode("I4", lambda c: c.calc and c.q.kind == "benchmark", i4),
    Mode("I5", lambda c: c.calc and c.q.kind in ("ambiguous_window", "period"), i5),
    Mode("I6", lambda c: c.calc and c.q.kind == "followup", i6),
]
