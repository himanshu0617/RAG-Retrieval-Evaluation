"""Answer judging: faithfulness and correctness (spec Section 7, secondary).

Only two of the four answer metrics need a model. ``abstention_rate`` and
``false_abstention_rate`` fall straight out of the item type and the
``abstained`` flag the generator already sets, so they are computed
arithmetically here rather than asked of an LLM -- cheaper, exact, and immune
to a judge having an off day.

Faithfulness and correctness are asked in ONE call returning both, because the
judge needs the same question, context and reference for each and splitting
them doubles the quota cost for nothing.

The prompt is versioned. A judge prompt that changes silently makes two runs
incomparable while both still look clean, so PROMPT_VERSION is recorded in the
run artifact alongside the model revision.

These numbers are NOT publishable on their own. Spec Section 7 requires
hand-grading 20 random items per arm and reporting agreement; below 85%
agreement the prompt is broken and its numbers must be withheld. Until that
grading exists, anything derived from this module carries
``judge_agreement: null`` and must be labelled unverified.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

from src.eval.dataset import EvalItem
from src.generate.answer import Answer
from src.generate.client import GeminiClient
from src.index.store import ScoredChunk
from src.logging_setup import get_logger

log = get_logger(__name__)

PROMPT_VERSION = "judge-v1"

SYSTEM = (
    "You grade answers about SEC filings. You are strict, literal, and you "
    "never reward an answer for sounding plausible."
)

PROMPT = """Grade the ANSWER on two independent criteria.

faithful: Is every factual claim in the ANSWER supported by the CONTEXT below?
  Judge support only against the CONTEXT, never your own knowledge. An answer
  that is true in the world but unsupported by the CONTEXT is NOT faithful.

correct: Does the ANSWER convey the same fact as the REFERENCE? Wording,
  rounding and extra detail do not matter. A different number, entity or year
  does.

Reply with JSON only:
{{"faithful": true/false, "correct": true/false, "reason": "one short sentence"}}

CONTEXT:
{context}

QUESTION: {question}

REFERENCE: {reference}

ANSWER: {answer}

JSON:"""


@dataclass(frozen=True)
class Verdict:
    faithful: bool
    correct: bool
    reason: str = ""

    def as_dict(self) -> dict:
        return {"faithful": self.faithful, "correct": self.correct, "reason": self.reason}


def judge_answer(
    client: GeminiClient,
    question: str,
    answer: str,
    context: list[ScoredChunk],
    reference: str,
) -> Verdict:
    """Grade one answer. One API call, both criteria."""
    from src.buildset.drafting import parse_json_reply

    blocks = "\n\n".join(f"[{i}] {s.chunk.text}" for i, s in enumerate(context, start=1))
    reply = client.generate(
        PROMPT.format(context=blocks, question=question, reference=reference, answer=answer),
        system=SYSTEM,
    )
    try:
        data = parse_json_reply(reply)
    except (ValueError, json.JSONDecodeError) as exc:
        # An unparseable verdict is not a failing grade. Recording it as one
        # would let a flaky judge quietly depress an arm's score.
        log.warning("judge_unparseable", error=str(exc), reply=reply[:120])
        raise

    return Verdict(
        faithful=bool(data.get("faithful")),
        correct=bool(data.get("correct")),
        reason=str(data.get("reason", ""))[:200],
    )


def abstention_metrics(items: list[EvalItem], answers: dict[str, Answer]) -> dict[str, float]:
    """Abstention behaviour, computed from labels and flags -- no model needed.

    Split by whether the item is answerable, because the same behaviour is
    correct on one side and a failure on the other. A single "abstention rate"
    over both would average a virtue with a defect.
    """
    unanswerable = [i for i in items if i.type == "unanswerable"]
    answerable = [i for i in items if i.type != "unanswerable"]

    declined_correctly = sum(
        1 for i in unanswerable if (a := answers.get(i.id)) is not None and a.abstained
    )
    declined_wrongly = sum(
        1 for i in answerable if (a := answers.get(i.id)) is not None and a.abstained
    )
    return {
        "unanswerable_items": len(unanswerable),
        "answerable_items": len(answerable),
        "abstention_rate": (
            round(declined_correctly / len(unanswerable), 4) if unanswerable else 0.0
        ),
        "false_abstention_rate": (
            round(declined_wrongly / len(answerable), 4) if answerable else 0.0
        ),
    }


def aggregate_verdicts(verdicts: list[Verdict]) -> dict[str, float | int]:
    n = len(verdicts)
    if n == 0:
        return {"judged": 0, "faithfulness": 0.0, "correctness": 0.0}
    return {
        "judged": n,
        "faithfulness": round(sum(v.faithful for v in verdicts) / n, 4),
        "correctness": round(sum(v.correct for v in verdicts) / n, 4),
    }
