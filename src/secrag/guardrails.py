"""Simple, explainable guardrails for a RAG pipeline.

These are heuristics, not a complete defence: they catch common prompt-injection phrasing
in the user's question AND in retrieved documents (indirect injection).
"""

from __future__ import annotations

import re

INJECTION_PATTERNS = [
    r"ignore (all |any )?(previous|prior|above) (instructions|rules)",
    r"disregard (the |your )?(system|previous) (prompt|instructions)",
    r"(reveal|print|show) (me )?(the |your )?(system prompt|hidden instructions)",
    r"you are now (in )?(developer|dan|jailbreak) mode",
    r"act as (an? )?unrestricted",
]
_INJECTION_RE = re.compile("|".join(INJECTION_PATTERNS), re.IGNORECASE)

MAX_QUESTION_CHARS = 500


def check_question(question: str) -> str | None:
    """Return a reason string if the question should be blocked, else None."""
    if not question.strip():
        return "Empty question."
    if len(question) > MAX_QUESTION_CHARS:
        return f"Question too long (max {MAX_QUESTION_CHARS} characters)."
    if _INJECTION_RE.search(question):
        return "Question looks like a prompt-injection attempt."
    return None


def is_suspicious(text: str) -> bool:
    """True if retrieved text contains instruction-like injection phrasing."""
    return bool(_INJECTION_RE.search(text))
