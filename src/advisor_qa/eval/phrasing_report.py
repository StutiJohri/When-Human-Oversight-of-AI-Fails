"""Check recall by wording style and placement for the modes whose text comes from the pools.

`uv run python -m advisor_qa.eval.phrasing_report --runs data/synthetic/runs --split train
    --out data/synthetic/eval/phrasing_report.md`

For every run labelled with a pool mode (O1-O6, I1, I5, S3, S4), the answer text is matched back
to the pool entry that produced it (the answers are stored with the runs), and the mode's mapped
check is looked up in the run's flags. Recall is reported by style (direct / hedged / implicit) and
by placement. Reads hidden labels, so it is an evaluation step like `evaluate.py`; tune checks on
the train split only, and read the misses as a finding (docs/decisions.md, 2026-12-04).

A run whose answer matches no entry (for example the other mode removed the sentence) is counted
as "unmatched". An empty-text entry (a silent drop) cannot be found in the text, so a run with
no match in a pool that has empty entries is counted under that entry's style.
"""

import argparse
import re
from pathlib import Path

import pandas as pd

from advisor_qa.checks.rules import CHECKS
from advisor_qa.eval.evaluate import flag_table, label_table
from advisor_qa.inject.phrasing import STYLES, Variant, load_pools
from advisor_qa.pipeline.params import load_pipeline_config
from advisor_qa.qa.view import derive_view, prompt_and_answer
from advisor_qa.store.runs import read_runs
from advisor_qa.world.params import REPO_ROOT

POOL_MODES = ("O1", "O2", "O3", "O4", "O5", "O6", "I1", "I5", "S3", "S4")
MAPPED = {mode: name for name, (_, mode) in CHECKS.items() if mode}


def _pattern(text: str) -> re.Pattern[str]:
    """Regex for a template: the literal text with every {field} matching anything."""
    esc = re.escape(text)
    return re.compile(re.sub(r"\\{\w+\\}", ".+?", esc), re.IGNORECASE | re.DOTALL)


def identify(mode: str, answer: str) -> Variant | None:
    """The longest-matching non-empty entry of the mode's pool found in the answer."""
    best: tuple[int, Variant] | None = None
    for v in load_pools()[mode]:
        for t in (v.text, v.text2):
            if t and _pattern(t).search(answer) and (best is None or len(t) > best[0]):
                best = (len(t), v)
    return best[1] if best else None


def _answers(root: Path, split: str) -> dict[str, str]:
    """Answer text per run id, read from the stored OpenTelemetry traces."""
    params = load_pipeline_config()[1]
    return {derive_view(t, params).run_id: prompt_and_answer(t)[1] for t in read_runs(root, split)}


def rows(root: Path, split: str) -> pd.DataFrame:
    """One row per (run, pool mode): style, placement, and whether the mapped check fired."""
    flags = flag_table(root, split)
    labels = label_table(root, split)
    answers = _answers(root, split)
    pools = load_pools()
    out = []
    for run_id, lab in labels.iterrows():
        rid = str(run_id)
        for mode in lab["modes"]:
            if mode not in POOL_MODES:
                continue
            v = identify(mode, answers[rid])
            if v is not None:
                style, placement = v.style, v.placement
            else:
                empties = [e for e in pools[mode] if not e.text]
                style, placement = (empties[0].style, empties[0].placement) if empties else (
                    "unmatched", "unmatched")  # fmt: skip
            out.append({"mode": mode, "style": style, "placement": placement,
                        "caught": bool(flags.loc[rid, MAPPED[mode]])})  # fmt: skip
    return pd.DataFrame(out, columns=["mode", "style", "placement", "caught"])


def _table(df: pd.DataFrame, by: str) -> list[str]:
    g = df.groupby(["mode", by])["caught"].agg(["size", "sum"]).reset_index()
    lines = [f"| mode | {by} | runs | caught | recall |", "|---|---|---|---|---|"]
    for _, r in g.iterrows():
        lines.append(f"| {r['mode']} | {r[by]} | {r['size']} | {int(r['sum'])} | "
                     f"{r['sum'] / r['size']:.2f} |")  # fmt: skip
    return lines


def render(df: pd.DataFrame, split: str) -> str:
    total = df.groupby("mode")["caught"].agg(["size", "sum"])
    lines = [f"# Check recall by wording ({split} split)", "",
             "Runs labelled with the mode; a run counts as caught when the mode's mapped check "
             "fired. A mode that was masked by another still carries its label, so recall is "
             "slightly understated. Styles: " + ", ".join(STYLES) + ".",
             "",
             "## Overall",
             "",
             "| mode | runs | caught | recall |",
             "|---|---|---|---|"]  # fmt: skip
    for mode, r in total.iterrows():
        lines.append(f"| {mode} | {r['size']} | {int(r['sum'])} | {r['sum'] / r['size']:.2f} |")
    lines += ["", "## By style", "", *_table(df, "style"), "", "## By placement", "",
              *_table(df, "placement"), ""]  # fmt: skip
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", type=Path, default=REPO_ROOT / "data/synthetic/runs")
    ap.add_argument("--split", default="train")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    text = render(rows(args.runs, args.split), args.split)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
