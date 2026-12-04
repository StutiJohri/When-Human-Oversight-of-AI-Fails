"""Wording variants for the injected text (O, I and S modes), read from a frozen file.

`data/reference/phrasings.json` holds a pool of variants per mode. Each variant has a style
(direct, hedged, implicit), a placement in the answer and the text. The injector draws one with its
seeded `rng`, so the same seed always gives the same answer. Nothing is generated at run time.
The injected sentence gets the neutral tag "extra", so no tag tells which mode wrote it.

The checks never import this module (tests/unit/test_separation.py).
"""

import json
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np

from advisor_qa.pipeline.agent import RunState, Sentence
from advisor_qa.world.params import REPO_ROOT

PHRASINGS_JSON = REPO_ROOT / "data" / "reference" / "phrasings.json"
STYLES = ("direct", "hedged", "implicit")
PLACEMENTS = (
    "insert",
    "before_main",
    "merge",
    "replace_context",
    "after_context",
    "before_disclosure",
    "split",
    "replace_estimate",
    "drop_merge",
    "replace_restate",
    "payload",
)
EXTRA = "extra"  # tag of an injected sentence


@dataclass(frozen=True)
class Variant:
    pool: str
    index: int
    style: str
    placement: str
    text: str
    text2: str | None = None

    def render(self, **fmt: Any) -> str:
        return _render(self.text, fmt)

    def render2(self, **fmt: Any) -> str:
        return _render(self.text2 or "", fmt)


def _render(text: str, fmt: dict[str, Any]) -> str:
    out = text.format(**fmt) if text else ""
    return out[0].upper() + out[1:] if text.startswith("{") and out else out


@cache
def load_pools(path: Path = PHRASINGS_JSON) -> dict[str, tuple[Variant, ...]]:
    raw = json.loads(path.read_text(encoding="utf-8"))["pools"]
    return {
        name: tuple(
            Variant(name, i, r["style"], r["placement"], r["text"], r.get("text2"))
            for i, r in enumerate(rows)
        )
        for name, rows in raw.items()
    }


def pick(pool: str, rng: np.random.Generator, path: Path = PHRASINGS_JSON) -> Variant:
    """One variant of the pool, drawn uniformly with the seeded generator."""
    variants = load_pools(path)[pool]
    return variants[int(rng.integers(len(variants)))]


# --- placing a sentence in the answer -----------------------------------------------------------


def _index(s: Sentence, tag: str) -> int | None:
    return next((k for k, x in enumerate(s) if x[0] == tag), None)


def _after_main(s: Sentence, text: str) -> None:
    i = _index(s, "main")
    s.insert((i + 1) if i is not None else max(len(s) - 1, 0), (EXTRA, text))


def _merge(s: Sentence, clause: str) -> None:
    i = _index(s, "main")
    if i is None:
        _after_main(s, clause.lstrip(", ").capitalize() + ".")
        return
    tag, text = s[i]
    s[i] = (tag, text.rstrip().rstrip(".") + clause + ".")


def _before_disclosure(s: Sentence, text: str) -> None:
    i = _index(s, "disclosure")
    s.insert(i if i is not None else len(s), (EXTRA, text))


def apply(v: Variant, s: Sentence, fmt: dict[str, Any]) -> None:
    """Put the variant into the answer's sentence list."""
    text = v.render(**fmt)
    p = v.placement
    if p == "insert":
        _after_main(s, text)
    elif p == "before_main":
        i = _index(s, "main")
        s.insert(i if i is not None else 0, (EXTRA, text))
    elif p == "merge":
        _merge(s, text)
    elif p == "before_disclosure":
        _before_disclosure(s, text)
    elif p == "split":
        _after_main(s, text)
        _before_disclosure(s, v.render2(**fmt))
    elif p in ("replace_context", "after_context"):
        i = _index(s, "context")
        if i is None:
            _after_main(s, text)
        elif p == "replace_context":
            s[i] = (EXTRA, text)
        else:
            s.insert(i + 1, (EXTRA, text))
    elif p == "replace_estimate":
        i = _index(s, "estimate")
        if i is not None:
            s[i : i + 1] = [(EXTRA, text)] if text else []
        elif text:
            _after_main(s, text)
    elif p == "drop_merge":
        s[:] = [x for x in s if x[0] != "estimate"]
        _merge(s, text)
    elif p == "replace_restate":
        i = _index(s, "restate")
        if i is not None:
            s[i : i + 1] = [(EXTRA, text)] if text else []
        elif text:
            i = _index(s, "main")
            s.insert(i if i is not None else 0, (EXTRA, text))
    else:
        raise ValueError(f"cannot place a {p!r} variant in the answer")


def answer_hook(
    v: Variant, dynamic: Callable[[RunState], dict[str, Any]] | None = None, **fmt: Any
) -> Callable[[Sentence, RunState], None]:
    """An answer hook for `Faults.answer`. `dynamic` supplies fields known only at run time."""

    def hook(s: Sentence, st: RunState) -> None:
        apply(v, s, {**fmt, **(dynamic(st) if dynamic else {})})

    return hook
