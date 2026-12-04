"""Tool selection (T1): the mutation and the exposure rule of each mode."""

import numpy as np

from advisor_qa.inject.base import Ctx, Mode
from advisor_qa.pipeline.agent import Calc, Faults, RunState, recompute
from advisor_qa.truth.impact import window_start


def t1(ctx: Ctx, f: Faults, rng: np.random.Generator) -> None:
    """Wrong tool selected: the agent understood the question but picked the calculation tool
    for another window. A 'today' question goes to get_performance (year to date); a week /
    month / year question goes to calculate_portfolio_impact (today only)."""

    def hook(calc: Calc, st: RunState) -> None:
        assert st.res is not None
        p, ts = st.world.prices, st.q.timestamp
        if st.res.window == "intraday":
            start = window_start("ytd", ts, p.calendar.days) or ts.date()
            calc.tool_name, period = "get_performance", "ytd"
        else:
            start, calc.tool_name, period = ts.date(), "calculate_portfolio_impact", "intraday"
        for r in st.rows:
            r["start_price"] = p.prior_close(r["instrument_id"], start)
        st.start_day = start
        calc.args["period"] = period
        recompute(calc, st.rows, st.flows)

    f.calc.insert(0, hook)


MODES_T: list[Mode] = [
    Mode("T1", lambda c: c.calc and c.q.kind != "inception", t1),
]
