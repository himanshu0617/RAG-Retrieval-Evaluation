"""Automated pre-screen for drafted candidates.

This does NOT replace human review. Drafting and validation share a model, so
a passage misread when writing the question is misread the same way when
checking it -- correlated errors that no amount of automation detects. What
this does is clear the mechanical failures so a human's time goes to the items
where judgement actually matters.

Two LLM checks, both deliberately different tasks from drafting:

``span_sufficiency``
    Given ONLY the gold span -- not the surrounding passage the drafter saw --
    can the question be answered? If not, the label is wrong: the span does not
    support the question, and every recall number computed against it would be
    measuring the retrieval of a passage that does not contain the answer.

``closed_book``
    With no context at all, can the model answer correctly? If it can, the item
    tests parametric knowledge rather than retrieval, and every arm will appear
    to succeed on it for the wrong reason. This check is genuinely uncorrelated
    with drafting, because it never sees the corpus.

Plus deterministic checks that need no model: leakage, span length, and whether
a question about a five-year, three-carrier corpus actually says which filing
it means.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from src.buildset.drafting import parse_json_reply
from src.buildset.wizard import LEAKAGE_THRESHOLD, Candidate
from src.generate.client import GeminiClient
from src.logging_setup import get_logger

log = get_logger(__name__)

# A span shorter than this rarely carries a self-contained fact; much longer and
# the "gold" is really a whole passage, which makes recall easier than intended.
MIN_SPAN_CHARS = 25
MAX_SPAN_CHARS = 1200

TICKER_WORDS = ("alaska", "alk", "air group", "jetblue", "jblu", "allegiant", "algt")
YEAR = re.compile(r"\b(?:19|20)\d{2}\b")

SPAN_SUFFICIENCY_PROMPT = """You are checking a retrieval benchmark label.

Below is a question and the ONLY passage that is supposed to support it. Judge
strictly: can the question be answered from this passage alone, with no other
knowledge?

Answer "yes" only if the passage literally contains the information asked for.
If it merely discusses the topic, or the answer requires arithmetic across
figures not both present, answer "no".

Question: {question}

Passage:
\"\"\"
{span}
\"\"\"

Expected answer: {answer}

Respond with exactly this JSON:
{{"supported": "yes" or "no", "why": "one short sentence"}}
"""

CLOSED_BOOK_PROMPT = """Answer this question from your own knowledge. You have no
documents to consult.

If you do not know the specific fact, say so plainly -- do not guess, and do not
reason from general knowledge about the industry.

Question: {question}

Respond with exactly this JSON:
{{"known": "yes" or "no", "answer": "your answer, or an empty string if unknown"}}
"""


@dataclass
class Verdict:
    candidate_id: str
    problems: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    checks: dict[str, Any] = field(default_factory=dict)

    @property
    def auto_reject(self) -> bool:
        return bool(self.problems)

    @property
    def needs_human(self) -> bool:
        return bool(self.warnings) and not self.problems


def deterministic_checks(cand: Candidate, gold_text: str) -> Verdict:
    """Checks that need no model, so they cost nothing and cannot hallucinate."""
    v = Verdict(candidate_id=cand.candidate_id)

    if cand.type == "unanswerable":
        if cand.gold_spans:
            v.problems.append("unanswerable item carries gold spans")
        return v

    if not cand.gold_spans:
        v.problems.append("answerable item has no gold span")
        return v

    span_len = len(gold_text)
    if span_len < MIN_SPAN_CHARS:
        v.problems.append(f"gold span is only {span_len} chars")
    elif span_len > MAX_SPAN_CHARS:
        v.warnings.append(f"gold span is {span_len} chars -- closer to a passage than a sentence")

    if cand.leakage > LEAKAGE_THRESHOLD:
        v.problems.append(f"leakage {cand.leakage:.2f} above {LEAKAGE_THRESHOLD}")
    elif cand.leakage > LEAKAGE_THRESHOLD * 0.8:
        v.warnings.append(f"leakage {cand.leakage:.2f} approaching threshold")

    # The corpus holds three carriers across five years. A question that names
    # neither usually has several different correct answers, which makes any
    # single gold span arbitrary.
    q = cand.question.lower()
    if not any(w in q for w in TICKER_WORDS):
        v.warnings.append("question names no carrier")
    if not YEAR.search(cand.question) and cand.type != "unanswerable":
        v.warnings.append("question names no year")

    if len(cand.question.split()) < 5:
        v.warnings.append("question is very short")
    if not cand.answer.strip():
        v.problems.append("empty answer")

    return v


def llm_checks(
    client: GeminiClient,
    cand: Candidate,
    gold_text: str,
    verdict: Verdict,
) -> Verdict:
    """Span sufficiency and closed-book leakage."""
    if cand.type == "unanswerable":
        # For these, the useful check is the inverse: the model SHOULD be unable
        # to answer, and a confident correct answer means the item is answerable
        # after all.
        reply = parse_json_reply(client.generate(CLOSED_BOOK_PROMPT.format(question=cand.question)))
        known = (reply or {}).get("known", "").strip().lower() == "yes"
        verdict.checks["closed_book_known"] = known
        if known:
            verdict.warnings.append("model answered an 'unanswerable' question from memory")
        return verdict

    reply = parse_json_reply(
        client.generate(
            SPAN_SUFFICIENCY_PROMPT.format(
                question=cand.question, span=gold_text, answer=cand.answer
            )
        )
    )
    supported = (reply or {}).get("supported", "").strip().lower() == "yes"
    verdict.checks["span_supports_question"] = supported
    verdict.checks["span_why"] = (reply or {}).get("why", "")[:160]
    if reply is None:
        verdict.warnings.append("span-sufficiency check returned nothing parseable")
    elif not supported:
        verdict.problems.append(
            f"gold span does not answer the question: {verdict.checks['span_why']}"
        )
        # Already rejected: the closed-book check cannot change the outcome, so
        # spending a second call on it wastes free-tier quota that other
        # candidates need.
        return verdict

    reply = parse_json_reply(client.generate(CLOSED_BOOK_PROMPT.format(question=cand.question)))
    known = (reply or {}).get("known", "").strip().lower() == "yes"
    verdict.checks["closed_book_known"] = known
    verdict.checks["closed_book_answer"] = (reply or {}).get("answer", "")[:120]
    if known:
        # Answerable without retrieval means every arm scores it for the wrong
        # reason. A warning rather than a rejection, because the model claiming
        # to know is not proof that it does.
        verdict.warnings.append("answerable from model memory without retrieval")

    return verdict


def validate(
    client: GeminiClient,
    cand: Candidate,
    gold_text: str,
    skip_llm: bool = False,
) -> Verdict:
    verdict = deterministic_checks(cand, gold_text)
    if verdict.auto_reject or skip_llm:
        return verdict
    return llm_checks(client, cand, gold_text, verdict)
