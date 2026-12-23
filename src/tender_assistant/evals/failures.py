"""Why was an answer wrong? Decided from the trace, not from the answer text."""

from datetime import date
from typing import Literal

from tender_assistant.evals.dataset import Question
from tender_assistant.evals.metrics import clause_matches
from tender_assistant.tracing import Trace

FailureClass = Literal["stale_data", "retrieval_error", "model_error"]


def classify_failure(question: Question, trace: Trace, expected_version: date) -> FailureClass:
    """The first cause in the pipeline wins: a model cannot fix a wrong input."""
    versions = {chunk["version_date"] for chunk in trace.retrieved}
    if versions - {expected_version.isoformat()}:
        return "stale_data"
    numbers = [chunk["number"] for chunk in trace.retrieved]
    if any(not any(clause_matches(e, n) for n in numbers) for e in question.clauses):
        return "retrieval_error"
    return "model_error"
