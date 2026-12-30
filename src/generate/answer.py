"""Grounded generation with citations.

Three things here are deliberate.

*Abstention is a first-class outcome.* The eval set contains unanswerable
items on purpose, and a service that always produces an answer scores worst
exactly where it matters most. The prompt gives the model an explicit way out
and the return type carries it, rather than leaving the caller to pattern-match
on apologetic prose.

*Citations are verified, not trusted.* The model cites bracketed indices into
the context it was given. Those indices are resolved back to chunk ids here,
and any index outside the supplied range is dropped and counted rather than
passed upward. A hallucinated citation is the one failure mode that makes a
RAG answer look MORE trustworthy than it is, so it is measured.

*The context is numbered, not labelled with chunk ids.* Chunk ids encode the
document and character offset, which invites the model to reason about
positions it cannot see and to invent plausible-looking ids. Dense integers
starting at 1 give it nothing to confabulate with.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from src.config import GeminiConfig
from src.generate.client import GeminiClient
from src.index.store import ScoredChunk
from src.logging_setup import get_logger

log = get_logger(__name__)

ABSTAIN_TOKEN = "INSUFFICIENT_CONTEXT"

SYSTEM = (
    "You answer questions about SEC 10-K filings using only the numbered "
    "context passages provided. You never use outside knowledge."
)

PROMPT = """Answer the question using ONLY the numbered passages below.

Rules:
- Cite every claim with the passage number in square brackets, like [2].
- A sentence stating a fact from the passages must carry a citation.
- Use only the numbers shown. Do not invent passage numbers.
- If the passages do not contain the answer, reply with exactly
  {abstain} and nothing else. Do not guess, and do not answer from
  general knowledge about these companies.
- Be concise. Give the answer, not a summary of the passages.

Passages:
{context}

Question: {question}

Answer:"""

_CITATION = re.compile(r"\[(\d+)\]")


@dataclass
class Answer:
    """One grounded answer plus everything needed to audit it."""

    text: str
    abstained: bool
    cited_chunk_ids: list[str] = field(default_factory=list)
    invalid_citations: list[int] = field(default_factory=list)
    uncited: bool = False

    @property
    def is_grounded(self) -> bool:
        """An answer that cites at least one real passage and invents none.

        Abstentions are grounded by definition: declining to answer cannot
        misattribute anything.
        """
        if self.abstained:
            return True
        return bool(self.cited_chunk_ids) and not self.invalid_citations


def format_context(chunks: list[ScoredChunk]) -> str:
    return "\n\n".join(f"[{i}] {s.chunk.text}" for i, s in enumerate(chunks, start=1))


def parse_citations(text: str, n_context: int) -> tuple[list[int], list[int]]:
    """Split cited indices into (valid, invalid), preserving first-seen order.

    Deduplicated: a model that cites [2] five times has used one passage, and
    counting it five times would inflate any citation-density measure built on
    top of this.
    """
    valid: list[int] = []
    invalid: list[int] = []
    for raw in _CITATION.findall(text):
        idx = int(raw)
        bucket = valid if 1 <= idx <= n_context else invalid
        if idx not in bucket:
            bucket.append(idx)
    return valid, invalid


def generate_answer(
    client: GeminiClient,
    question: str,
    chunks: list[ScoredChunk],
) -> Answer:
    """Answer ``question`` from ``chunks``, or abstain.

    Token accounting lives on the client (``client.usage``) and accumulates
    across calls, so it is not duplicated onto each answer.
    """
    if not chunks:
        # Nothing retrieved is not an error and not an answer. Calling the
        # model here would spend a request to ask it about an empty context,
        # whose only correct reply is the abstention we can return for free.
        return Answer(text=ABSTAIN_TOKEN, abstained=True)

    prompt = PROMPT.format(
        abstain=ABSTAIN_TOKEN,
        context=format_context(chunks),
        question=question,
    )
    reply = client.generate(prompt, system=SYSTEM).strip()

    if ABSTAIN_TOKEN in reply:
        return Answer(text=ABSTAIN_TOKEN, abstained=True)

    valid, invalid = parse_citations(reply, len(chunks))
    if invalid:
        log.warning("invalid_citation", cited=invalid, context_size=len(chunks))

    return Answer(
        text=reply,
        abstained=False,
        cited_chunk_ids=[chunks[i - 1].chunk.chunk_id for i in valid],
        invalid_citations=invalid,
        uncited=not valid,
    )


def build_client(config: GeminiConfig, api_key: str | None = None) -> GeminiClient:
    return GeminiClient(config, api_key=api_key)
