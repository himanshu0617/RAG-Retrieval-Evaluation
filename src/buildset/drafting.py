"""LLM question drafting for the eval-set wizard.

Every prompt here fights the same failure: a model asked to write a question
about a passage will reuse the passage's wording, producing an item that any
lexical retriever solves and that therefore measures nothing. Each prompt
states that constraint explicitly, and the leakage check in ``wizard`` catches
what the prompt fails to prevent.

The model must also return the exact supporting quote. That is what turns a
draft into a sentence-level gold span instead of a whole-chunk one -- labelling
the chunk the question was generated from makes recall circular.

These prompts are not pinned in config, unlike the answer and judge templates,
because drafting is not part of the measured pipeline. Changing them changes
which questions get proposed to a human, not what any arm scores.
"""

from __future__ import annotations

import json
import re
from typing import Any

from src.generate.client import GeminiClient
from src.logging_setup import get_logger

log = get_logger(__name__)

SYSTEM = (
    "You write evaluation questions for a document retrieval benchmark over SEC "
    "10-K annual reports from three US airlines (Alaska Air Group, JetBlue, "
    "Allegiant Travel), fiscal years 2019 to 2023.\n\n"
    "The benchmark measures whether a search system can FIND the right passage. "
    "It does not measure reading comprehension. A question that reuses the "
    "passage's distinctive wording is worthless, because any keyword search "
    "finds it instantly and the item distinguishes nothing.\n\n"
    "Always respond with a single JSON object and nothing else."
)

_SHARED_RULES = """
Rules that apply to every question you write:
- Use the vocabulary a real user would bring to a search box, not the passage's
  wording. Prefer ordinary words over the document's terms of art.
- Do NOT copy distinctive phrases, rare terms or proper nouns from the passage
  unless the question is meaningless without them (a company name is usually
  necessary; a phrase like "capacity purchase arrangement" usually is not).
- The question must be answerable ONLY from the passage, and must be specific
  enough that its answer is not the same for all three airlines or all years.
- Name the company and the fiscal year when the answer depends on them.
- "quote" must be copied EXACTLY, character for character, from the passage.
  Quote only the sentence or two that actually support the answer -- not the
  whole passage.
"""

# Braces are doubled because these templates go through str.format, where a
# literal { starts a placeholder. A single brace here raises KeyError('"question"')
# at draft time rather than at import, so it is easy to ship by accident.
_JSON_SHAPE = """
Respond with exactly this JSON shape:
{{"question": "...", "answer": "...", "quote": "..."}}
"""

PROMPTS: dict[str, str] = {
    "lookup": """Write ONE factual lookup question answerable from the passage below.
It should ask for a specific fact: a number, a date, a name, a status.
"""
    + _SHARED_RULES
    + _JSON_SHAPE
    + """
Passage (from {doc_id}):
\"\"\"
{passage}
\"\"\"
""",
    "paraphrase": """Write ONE question answerable from the passage below, using
COMPLETELY DIFFERENT vocabulary from the passage.

This item exists to test whether semantic search beats keyword search, so it
only works if a keyword search would fail. Before answering, check your question:
if more than two or three content words appear in the passage, rewrite it.
Describe the concept in plain language instead of naming it as the document does.
"""
    + _SHARED_RULES
    + _JSON_SHAPE
    + """
Passage (from {doc_id}):
\"\"\"
{passage}
\"\"\"
""",
    "negation": """Write ONE question answerable from the passage below that turns on a
NEGATION, EXCEPTION or QUALIFIER -- something that does not apply, is excluded,
or holds only under a stated condition. The passage must actually state the
exclusion or condition; do not invent one.
"""
    + _SHARED_RULES
    + _JSON_SHAPE
    + """
Passage (from {doc_id}):
\"\"\"
{passage}
\"\"\"
""",
    "multi_passage": """Write ONE question that requires BOTH passages below to answer
completely. Neither passage alone may be sufficient -- the answer must combine a
fact from each (for example, comparing two figures, or joining a policy to its
exception).

Return TWO quotes, one from each passage, in a "quotes" array ordered to match
the passages.
"""
    + _SHARED_RULES
    + """
Respond with exactly this JSON shape:
{{"question": "...", "answer": "...", "quotes": ["...", "..."]}}

Passage A (from {doc_id_a}):
\"\"\"
{passage_a}
\"\"\"

Passage B (from {doc_id_b}):
\"\"\"
{passage_b}
\"\"\"
""",
    "disambiguation": """The two passages below say NEARLY THE SAME THING but come from
different filings -- a different fiscal year, a different airline, or both.

Write ONE question that is answerable from the TARGET passage and NOT from the
other one, and that a careless search would answer from the wrong passage. The
question must pin down which filing it means (name the company and fiscal year),
while the rest of the wording stays general.

Quote only from the TARGET passage.
"""
    + _SHARED_RULES
    + _JSON_SHAPE
    + """
TARGET passage (from {doc_id}):
\"\"\"
{passage}
\"\"\"

NEAR-DUPLICATE passage, which must NOT answer the question (from {distractor_doc_id}):
\"\"\"
{distractor}
\"\"\"
""",
    "unanswerable": """Write ONE question that sounds like it belongs to this corpus but
that the corpus CANNOT answer.

The corpus is: SEC Form 10-K annual reports for Alaska Air Group, JetBlue Airways
and Allegiant Travel, fiscal years 2019 through 2023, and nothing else.

Good unanswerable questions ask about a different airline, a year outside the
range, or a kind of information a 10-K does not contain (an individual
employee's salary, next quarter's bookings, a competitor's internal plans).
The question must be plausible enough that a retrieval system will confidently
return something.

"answer" must state briefly WHY the corpus cannot answer it.

Respond with exactly this JSON shape:
{{"question": "...", "answer": "..."}}

For reference, here is a passage showing the corpus style:
\"\"\"
{passage}
\"\"\"
""",
}

_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.MULTILINE)


def parse_json_reply(raw: str) -> dict[str, Any] | None:
    """Parse a model reply that should be one JSON object.

    Models wrap JSON in code fences and add prose around it despite
    instructions, so recover the object rather than discarding the draft.
    """
    text = _FENCE.sub("", raw).strip()
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        pass

    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        parsed = json.loads(text[start : end + 1])
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        return None


def draft(client: GeminiClient, qtype: str, **fields: str) -> dict[str, Any] | None:
    """Draft one question of ``qtype``. Returns None if the reply is unusable."""
    template = PROMPTS.get(qtype)
    if template is None:
        raise ValueError(f"no drafting prompt for question type {qtype!r}")

    reply = client.generate(template.format(**fields), system=SYSTEM)
    parsed = parse_json_reply(reply)
    if parsed is None:
        log.warning("draft_unparseable", qtype=qtype, reply=reply[:200])
        return None

    if not parsed.get("question") or not parsed.get("answer"):
        log.warning("draft_incomplete", qtype=qtype, keys=sorted(parsed))
        return None
    return parsed
