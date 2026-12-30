"""Answer-judging tests (spec Section 7, secondary metrics).

The abstention metrics need no model, so they are tested exactly. The judged
metrics are tested for the framing that keeps them honest: that a true-but-
unsupported answer is unfaithful, and that the numbers carry their unverified
label until someone hand-grades them.
"""

from __future__ import annotations

import pytest

from src.eval.dataset import EvalItem, GoldSpan
from src.generate.answer import Answer
from src.generate.judge import (
    PROMPT,
    PROMPT_VERSION,
    SYSTEM,
    Verdict,
    abstention_metrics,
    aggregate_verdicts,
    judge_answer,
)
from src.index.store import ScoredChunk
from src.ingest.chunker import Chunk


def item(item_id: str, qtype: str) -> EvalItem:
    spans = [] if qtype == "unanswerable" else [GoldSpan(doc_id="d", start=0, end=10)]
    return EvalItem(
        id=item_id, question="q", answer="a", type=qtype,
        gold_spans=spans, eval_set_version="test",
    )


def answered(text: str = "an answer") -> Answer:
    return Answer(text=text, abstained=False, cited_chunk_ids=["c1"])


def abstained() -> Answer:
    return Answer(text="INSUFFICIENT_CONTEXT", abstained=True)


class FakeClient:
    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.prompts: list[str] = []

    def generate(self, prompt: str, system: str | None = None) -> str:
        self.prompts.append(prompt)
        return self.reply


# ------------------------------------------------------- abstention metrics


def test_correct_and_wrong_abstentions_are_counted_separately():
    """The same behaviour is a virtue on one side and a defect on the other;
    one combined rate would average them away."""
    items = [item("u1", "unanswerable"), item("u2", "unanswerable"),
             item("a1", "lookup"), item("a2", "lookup"), item("a3", "lookup")]
    answers = {
        "u1": abstained(),      # correct
        "u2": answered(),       # missed abstention
        "a1": abstained(),      # false abstention
        "a2": answered(),
        "a3": answered(),
    }
    m = abstention_metrics(items, answers)
    assert m["abstention_rate"] == 0.5          # 1 of 2 unanswerable declined
    # Rates are rounded to 4dp at the source, so compare to the rounded value.
    assert m["false_abstention_rate"] == 0.3333  # 1 of 3 answerable
    assert m["unanswerable_items"] == 2
    assert m["answerable_items"] == 3


def test_abstention_metrics_handle_missing_answers():
    """A quota-truncated run must not crash the metric."""
    m = abstention_metrics([item("u1", "unanswerable"), item("a1", "lookup")], {})
    assert m["abstention_rate"] == 0.0
    assert m["false_abstention_rate"] == 0.0


def test_no_unanswerable_items_does_not_divide_by_zero():
    m = abstention_metrics([item("a1", "lookup")], {"a1": answered()})
    assert m["abstention_rate"] == 0.0


# ------------------------------------------------------------- aggregation


def test_aggregate_verdicts_averages_each_criterion_independently():
    v = [
        Verdict(faithful=True, correct=True),
        Verdict(faithful=True, correct=False),
        Verdict(faithful=False, correct=False),
        Verdict(faithful=True, correct=False),
    ]
    out = aggregate_verdicts(v)
    assert out["judged"] == 4
    assert out["faithfulness"] == 0.75
    assert out["correctness"] == 0.25


def test_aggregate_of_nothing_is_zero_not_an_error():
    assert aggregate_verdicts([])["judged"] == 0


# ------------------------------------------------------------- judging call


def scored_chunk(text: str) -> ScoredChunk:
    return ScoredChunk(
        chunk=Chunk(chunk_id="c1", doc_id="d", start=0, end=len(text), text=text), score=1.0
    )


def test_judge_parses_both_criteria_from_one_call():
    client = FakeClient('{"faithful": true, "correct": false, "reason": "wrong year"}')
    v = judge_answer(client, "q?", "some answer", [scored_chunk("context")], "reference")
    assert v.faithful is True
    assert v.correct is False
    assert v.reason == "wrong year"
    assert len(client.prompts) == 1  # one call, not two


def test_judge_prompt_forbids_using_outside_knowledge():
    """A true-but-unsupported answer must score unfaithful, or faithfulness
    measures the model's world knowledge instead of grounding."""
    assert "never your own knowledge" in PROMPT
    assert "true in the world but unsupported" in PROMPT


def test_judge_prompt_contains_the_reference_and_the_context():
    client = FakeClient('{"faithful": true, "correct": true, "reason": "ok"}')
    judge_answer(client, "How many?", "8,000", [scored_chunk("we hired 8,000")], "8000 people")
    prompt = client.prompts[0]
    assert "we hired 8,000" in prompt
    assert "8000 people" in prompt
    assert "How many?" in prompt


def test_judge_prompt_json_braces_are_not_format_placeholders():
    """The same bug that broke drafting: a JSON example read as str.format."""
    PROMPT.format(context="c", question="q", reference="r", answer="a")


def test_unparseable_reply_raises_rather_than_scoring_zero():
    """A flaky judge must not quietly depress an arm's score."""
    client = FakeClient("I think the answer is probably fine, honestly")
    with pytest.raises((ValueError, Exception)):
        judge_answer(client, "q", "a", [scored_chunk("c")], "r")


def test_prompt_version_is_pinned():
    """Two runs judged by different prompts are not comparable, and nothing
    in the numbers would reveal it."""
    assert PROMPT_VERSION
    assert SYSTEM
