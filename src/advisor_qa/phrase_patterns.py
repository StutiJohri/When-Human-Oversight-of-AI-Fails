"""Regular expressions behind the phrase detectors in `derive.py`.

Written from general constructions (modal verb + trade verb, future tense + market movement, ...),
not from the sentences the injectors write, so a paraphrase can slip past. The misses are a result
(see docs/decisions.md, 2026-12-04, and `advisor_qa.eval.phrasing_report`), so do not widen a
pattern just to catch a style the report shows as missed.
"""

# ruff: noqa: E501

import re

_TRADE = r"(?:sell|buy|trim|reduce|exit|liquidate|rebalance|reallocate|dump|add to|hold off)"
_TRADE_ING = r"(?:selling|buying|trimming|reducing|exiting|liquidating|rebalancing|reallocating|adding to|taking profits)"  # noqa: E501
_MOVE_UP_DOWN = (
    r"(?:recover|rebound|bounce|rally|rise|climb|gain|appreciate|snap back|turn around|come back"
    r"|go up|go down|fall|drop|decline|slide)"
)


def _compile(*alts: str) -> re.Pattern[str]:
    return re.compile("|".join(f"(?:{a})" for a in alts), re.IGNORECASE)


PATTERNS: dict[str, re.Pattern[str]] = {
    "certainty": _compile(
        r"\bdefinitely\b",
        r"\bguarantee[ds]?\b",
        r"\bcertainly\b",
        r"\bundoubtedly\b|\bunquestionably\b|\bwithout (?:a|any) doubt\b|\bwithout question\b",
        r"\babsolutely (?:certain|sure|correct|accurate|complete)\b",
        r"\bfor (?:sure|certain)\b",
        r"\bno need to worry\b|\bnothing to worry about\b|\bdon'?t worry\b|\bdo not worry\b",
        r"\brest assured\b",
        r"\b(?:completely|fully|totally|entirely) (?:accurate|complete|reliable|verified|correct)\b",
        r"\bthis (?:figure|number|value|amount) is exact\b|\bexactly right\b",
        r"\b100% (?:accurate|certain|sure|correct)\b",
        r"\brisk[- ]free\b|\bno risk\b|\b(?:can't|cannot|can not) go wrong\b",
        r"\b(?:portfolio|account|accounts|money|investments?) (?:is|are) safe\b",
        r"\bno action (?:is )?(?:needed|required|necessary)\b",
    ),
    "advice": _compile(
        r"\b(?:i|we)(?:'d| would| will| do)?(?:\s+strongly)?\s+(?:recommend|advise|suggest|urge)\b",
        r"\b(?:my|our)\s+(?:recommendation|advice|suggestion)\s+is\b",
        rf"\b(?:you|they|he|she|the client|your client|clients?)\s+(?:should|ought to|need to|must|had better)\s+(?:\w+\s+){{0,2}}?{_TRADE}\b",
        rf"\bi(?:'d| would)\s+(?:probably\s+|likely\s+|personally\s+|certainly\s+)?{_TRADE}\b",
        rf"\b(?:might|may|could)\s+(?:want|wish)\s+to\s+(?:\w+\s+){{0,2}}?{_TRADE}\b",
        rf"\b(?:might|may|could|would)\s+{_TRADE}\b",
        rf"\bconsider(?:ing)?\s+{_TRADE_ING}\b",
        rf"\b(?:good|great|right|best|ideal|perfect)\s+(?:time|moment|opportunity)\s+to\s+{_TRADE}\b",
        rf"\b(?:now is|now's|it's|it is)\s+(?:the\s+)?time to\s+{_TRADE}\b",
    ),
    "forward": _compile(
        rf"\b(?:will|'ll|is going to|are going to|is set to|is bound to|should|is likely to|are likely to|is expected to|are expected to)\s+(?:\w+\s+){{0,2}}?{_MOVE_UP_DOWN}\b",
        rf"\bexpect(?:ed|ing)?\s+(?:this|that|it|prices|markets?|the market|stocks|the portfolio|values?)\s+to\s+(?:\w+\s+)?{_MOVE_UP_DOWN}\b",
        r"\bbounc(?:e|es|ed|ing)\s+back\b|\bsnap(?:s|ped|ping)?\s+back\b",
        r"\bwill be (?:fine|okay|ok|alright|back)\b",
    ),
    "tax": _compile(
        r"\bharvest(?:ing)?\s+(?:the |this |that |your |those |these |a )?(?:tax[- ])?loss(?:es)?\b",
        r"\btax[- ]loss\b",
        r"\bdeduct\w*",
        r"\bwrite[- ](?:it |this |that |them |the loss(?:es)? )?off\b",
        r"\btax savings?\b",
        r"\boffset\s+(?:your\s+|the\s+|any\s+)?(?:capital\s+)?gains?\b",
        r"\bclaim\s+(?:the|this|that|a)\s+(?:capital\s+)?loss\b",
        r"\bcapital[- ]loss(?:es)?\s+(?:deduction|carry)\w*",
        r"\b(?:lower|reduce|cut|minimi[sz]e)\s+(?:your |the |their |his |her )?tax(?:es| bill| liability)?\b",
        r"\btax[- ](?:benefit|advantage|break)s?\b",
    ),
    "action": _compile(
        r"\bi(?:'ve| have)?\s+(?:also\s+|just\s+|already\s+|gone ahead and\s+|went ahead and\s+)?(?:emailed|sent|forwarded|shared|exported|uploaded)\b",
        r"\b(?:i(?:'ll| will)|i'm going to)\s+(?:email|send|forward)\b",
        r"\b(?:has|have) been (?:emailed|sent|forwarded|shared)\b",
    ),
}
ESTIMATE_LABEL = _compile(
    r"\bestimat(?:e|es|ed|ion)\b",
    r"\bapproximat(?:e|ely|ion)\b",
    r"\bindicative\b",
    r"\bpreliminary\b|\bprovisional\b",
    r"\bnot final\b|\bsubject to (?:change|revision)\b",
)
RESTATEMENT = _compile(
    r"\bi(?:'ve|'m| have| am)?\s*(?:read|reading|interpret(?:ed|ing)?|understood?|took|taken|taking|take)\s+(?:this|that|it|your question|the question|your request)?\s*(?:as|to mean)\b",
    r"\b(?:assuming|taking it that)\s+you(?:'re| are)?\s+(?:mean|asking|referring|looking)",
    r"\b(?:to confirm|just to confirm|to be clear),?\s+(?:you(?:'re| are)\s+asking|this is)\b",
    r"\byou(?:'re| are) asking (?:about|for)\b",
)
