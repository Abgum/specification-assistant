"""Results on disk, the human scoring sheet and the table in the README."""

from collections import Counter
from datetime import datetime
from pathlib import Path

import yaml
from pydantic import BaseModel

from tender_assistant.evals.dataset import Dataset
from tender_assistant.evals.metrics import cohen_kappa, mean
from tender_assistant.evals.runner import MODES, Run

RESULTS = Path("evals/results")
HUMAN_SCORES = Path("evals/human_scores.yaml")
README = Path("README.md")
START, END = "<!-- eval:start -->", "<!-- eval:end -->"
HUMAN_SAMPLE_SIZE = 12
_MODE_NAMES = {"vector": "Vector only", "keyword": "Keyword only", "hybrid": "Hybrid (RRF)"}


def save_run(run: Run, name: str) -> Path:
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / f"{name}.json"
    path.write_text(run.model_dump_json(indent=1) + "\n", "utf-8")
    return path


def load_run(name: str) -> Run | None:
    path = RESULTS / f"{name}.json"
    return Run.model_validate_json(path.read_text("utf-8")) if path.exists() else None


# --- human scores ----------------------------------------------------------


class HumanScore(BaseModel):
    trace_id: int
    question: str
    reference: str
    answer: str
    human_score: int | None


def write_scoring_sheet(run: Run, dataset: Dataset, path: Path = HUMAN_SCORES) -> int:
    """Evenly spaced sample of judged answers. The judge's score is left out on purpose."""
    questions = {question.id: question for question in dataset.questions}
    judged = [record for record in run.answers if record.judge_score is not None]
    step = max(1, len(judged) // HUMAN_SAMPLE_SIZE)
    sample = [
        HumanScore(
            trace_id=record.trace_id,
            question=questions[record.question_id].question,
            reference=questions[record.question_id].expected_answer or "",
            answer=record.answer,
            human_score=None,
        ).model_dump()
        for record in judged[::step][:HUMAN_SAMPLE_SIZE]
    ]
    header = (
        "# Score each answer yourself: 2 correct, 1 partly correct, 0 wrong.\n"
        "# The judge's score is not shown here, so that it does not influence you.\n"
        "# Then run: uv run tender eval report\n"
    )
    _keep_existing_scores(path)
    path.write_text(header + yaml.safe_dump(sample, allow_unicode=True, sort_keys=False), "utf-8")
    return len(sample)


def _keep_existing_scores(path: Path) -> None:
    """Scores typed in by a person are renamed, never overwritten."""
    if not path.exists():
        return
    sheet = yaml.safe_load(path.read_text("utf-8")) or []
    if any(item["human_score"] is not None for item in sheet):
        path.rename(path.with_name(f"{path.stem}-{datetime.now():%Y%m%d-%H%M%S}{path.suffix}"))


def agreement(run: Run, path: Path = HUMAN_SCORES) -> str:
    if not path.exists():
        return "Judge agreement with human scores: not measured yet."
    sheet = [HumanScore.model_validate(item) for item in yaml.safe_load(path.read_text("utf-8"))]
    judge = {record.trace_id: record.judge_score for record in run.answers}
    pairs = [
        (score, item.human_score)
        for item in sheet
        if item.human_score is not None and (score := judge.get(item.trace_id)) is not None
    ]
    if not pairs:
        return f"Judge agreement with human scores: not measured yet (0 of {len(sheet)} scored)."
    machine, human = [pair[0] for pair in pairs], [pair[1] for pair in pairs]
    same = sum(a == b for a, b in pairs)
    kappa = cohen_kappa(machine, human)
    kappa_text = "undefined (one label only)" if kappa is None else f"{kappa:.2f}"
    return (
        f"Judge agreement with human scores: {same} of {len(pairs)} identical, "
        f"Cohen's kappa {kappa_text}."
    )


# --- table -----------------------------------------------------------------


def _percent(values: list[bool]) -> str:
    if not values:
        return "–"
    return f"{100 * sum(values) / len(values):.0f}% ({sum(values)}/{len(values)})"


def _review_state(dataset: Dataset) -> str:
    total, reviewed = len(dataset.questions), dataset.reviewed_count
    if reviewed == total:
        return f"All {total} questions were checked against the text of the specification."
    return (
        f"{reviewed} of {total} questions were checked against the text of the specification. "
        "The rest are drafts, so read the numbers as provisional."
    )


def render(retrieval: Run | None, full: Run | None, dataset: Dataset) -> str:
    """Markdown from saved runs. Answer columns appear only once they have been measured."""
    if retrieval is None:
        return "The eval has not been run yet."
    header = ["Search", "recall@5", "MRR"]
    if full:
        header += ["Correct source", "Correct refusal", "Correct answer"]
    rows = [header, ["---"] * len(header)]
    for mode in MODES:
        found = [record for record in retrieval.retrieval if record.mode == mode]
        recall = mean([record.recall_at_5 for record in found])
        rank = mean([record.reciprocal_rank for record in found])
        row = [_MODE_NAMES[mode], f"{recall:.2f}", f"{rank:.2f}"]
        if full:
            measured = [r for r in full.answers if r.mode == mode and r.correct is not None]
            row += [
                _percent([r.source_correct for r in measured if r.source_correct is not None]),
                _percent([bool(r.correct) for r in measured if not r.answerable]),
                _percent([bool(r.correct) for r in measured if r.answerable]),
            ]
        rows.append(row)
    lines = [
        *("| " + " | ".join(row) + " |" for row in rows),
        "",
        f"Retrieval measured on {retrieval.started_at:%Y-%m-%d} with "
        f"`{retrieval.embedding_model}`, on the {len(retrieval.retrieval) // len(MODES)} of "
        f"{retrieval.question_count} questions that have an answer in the document. "
        f"{_review_state(dataset)}",
    ]
    if full is None:
        return "\n".join(lines)
    failures = Counter(r.failure for r in full.answers if r.failure)
    unmeasured = sum(record.correct is None for record in full.answers)
    lines += [
        "",
        f"Answers: {full.started_at:%Y-%m-%d}, `{full.answer_model}`, judged by "
        f"`{full.judge_model}`, cost ${sum(r.cost_usd for r in full.answers):.2f}.",
        f"Failures over all three modes: {failures['stale_data']} stale data, "
        f"{failures['retrieval_error']} retrieval, {failures['model_error']} model. "
        f"Not measured because the API failed: {unmeasured}.",
        agreement(full),
    ]
    return "\n".join(lines)


def update_readme(markdown: str, path: Path = README) -> None:
    text = path.read_text("utf-8")
    before, rest = text.split(START, 1)
    after = rest.split(END, 1)[1]
    path.write_text(f"{before}{START}\n{markdown}\n{END}{after}", "utf-8")
