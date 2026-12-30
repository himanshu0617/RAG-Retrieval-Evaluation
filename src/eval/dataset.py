"""Eval set and split loading.

Format is fixed by spec Section 6. Two rules are enforced here rather than left
to the eval-set author, because both silently corrupt metrics if broken:

* Unanswerable items carry no gold spans, are excluded from retrieval metrics
  entirely, and are scored only on abstention. An item with no spans that is
  *not* marked unanswerable is a labelling bug, not an unanswerable question.
* ``sufficient`` decides what recall means for an item -- "all" requires every
  span, "any" requires one. A single-span item is unambiguous either way, but a
  multi-span item scored under the wrong rule reports a different number.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

QuestionType = Literal[
    "lookup",
    "paraphrase",
    "multi_passage",
    "disambiguation",
    "negation",
    "unanswerable",
]


class GoldSpan(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    doc_id: str
    start: int = Field(ge=0)
    end: int = Field(gt=0)

    @model_validator(mode="after")
    def _ordered(self) -> GoldSpan:
        if self.end <= self.start:
            raise ValueError(f"span [{self.start}, {self.end}) is empty or inverted")
        return self

    @property
    def length(self) -> int:
        return self.end - self.start


class EvalItem(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    question: str
    type: QuestionType
    answer: str
    gold_spans: list[GoldSpan] = Field(default_factory=list)
    sufficient: Literal["all", "any"] = "all"
    known_distractors: list[GoldSpan] = Field(default_factory=list)
    eval_set_version: str

    @model_validator(mode="after")
    def _unanswerable_iff_no_spans(self) -> EvalItem:
        if self.type == "unanswerable" and self.gold_spans:
            raise ValueError(f"{self.id}: unanswerable item carries gold spans")
        if self.type != "unanswerable" and not self.gold_spans:
            raise ValueError(
                f"{self.id}: answerable item has no gold spans. If it is genuinely "
                "unanswerable, mark type='unanswerable'; otherwise this is a "
                "labelling bug that would silently drop the item from recall."
            )
        return self

    @property
    def is_answerable(self) -> bool:
        return self.type != "unanswerable"

    @property
    def scored_for_retrieval(self) -> bool:
        """Unanswerable items are excluded from retrieval metrics entirely."""
        return self.is_answerable


class Split(BaseModel):
    """Committed dev/test assignment.

    A file, not a seed. Spec Section 9: regenerating the split from a seed makes
    it silently dependent on library version and iteration order, and the test
    split must be the same set of questions for every arm, forever.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    eval_set_version: str
    dev: list[str]
    test: list[str]

    @model_validator(mode="after")
    def _disjoint(self) -> Split:
        overlap = set(self.dev) & set(self.test)
        if overlap:
            raise ValueError(f"dev and test overlap on {sorted(overlap)}")
        return self

    def ids_for(self, split: str) -> list[str]:
        if split == "dev":
            return self.dev
        if split == "test":
            return self.test
        if split == "all":
            return [*self.dev, *self.test]
        raise ValueError(f"unknown split {split!r}")


def load_eval_set(path: Path) -> list[EvalItem]:
    items: list[EvalItem] = []
    with path.open("r", encoding="utf-8") as fh:
        for lineno, raw in enumerate(fh, start=1):
            line = raw.strip()
            if not line:
                continue
            try:
                items.append(EvalItem.model_validate_json(line))
            except Exception as exc:
                raise ValueError(f"{path}:{lineno}: {exc}") from exc

    ids = [i.id for i in items]
    dupes = sorted({i for i in ids if ids.count(i) > 1})
    if dupes:
        raise ValueError(f"{path}: duplicate item ids {dupes}")
    return items


def load_split(path: Path) -> Split:
    with path.open("r", encoding="utf-8") as fh:
        return Split.model_validate(json.load(fh))


def select(items: list[EvalItem], split: Split | None, which: str) -> list[EvalItem]:
    """Filter items to one split, preserving eval-set order."""
    if split is None or which == "all":
        return list(items)
    wanted = set(split.ids_for(which))
    return [i for i in items if i.id in wanted]


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()
