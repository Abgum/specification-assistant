"""The question set: loading and checking."""

from datetime import date
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, model_validator

from tender_assistant.text import squash

QUESTIONS_PATH = Path("evals/questions.yaml")


class Evidence(BaseModel):
    clause: str
    quote: str


class Question(BaseModel):
    id: str
    type: Literal["single", "multi", "numeric", "version", "unanswerable"]
    question: str
    version: date | None
    evidence: list[Evidence]
    expected_answer: str | None
    must_include: list[list[str]]
    reviewed: bool

    @property
    def answerable(self) -> bool:
        return bool(self.evidence)

    @property
    def clauses(self) -> list[str]:
        return [item.clause for item in self.evidence]

    @model_validator(mode="after")
    def _is_consistent(self) -> "Question":
        if self.answerable != (self.expected_answer is not None):
            raise ValueError(f"{self.id}: evidence and expected_answer must come together")
        if self.type == "unanswerable" and self.answerable:
            raise ValueError(f"{self.id}: an unanswerable question cannot have evidence")
        return self


class Dataset(BaseModel):
    spec_key: str
    current_version: date
    questions: list[Question]

    @property
    def reviewed_count(self) -> int:
        return sum(question.reviewed for question in self.questions)

    def expected_version(self, question: Question) -> date:
        return question.version or self.current_version


def load_dataset(path: Path = QUESTIONS_PATH) -> Dataset:
    return Dataset.model_validate(yaml.safe_load(path.read_text("utf-8")))


def quote_is_in(quote: str, clause_text: str) -> bool:
    return squash(quote) in squash(clause_text)
