"""Check an offer against the contractor's duties in the specification.

1. Code selects the sentences that oblige the contractor.
2. The model compares them with the offer.
3. Code accepts a verdict only if it can be verified; otherwise a person decides.
"""

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from tender_assistant.compare import StoredClause
from tender_assistant.config import Settings
from tender_assistant.parsing.errors import DocumentError
from tender_assistant.parsing.paragraphs import read_document
from tender_assistant.prompting import DATA_RULE, data_block
from tender_assistant.providers.llm import LLMError, LLMProvider, cost_usd
from tender_assistant.text import squash, tr_lower

BATCH_SIZE = 12
MIN_QUOTE_CHARS = 10

_SENTENCE_END = re.compile(r"(?<=[.;])\s+(?=[A-ZÇĞİÖŞÜ])")
_DUTY = re.compile(
    r"\byüklenici.*\b(?:zorundadır|yükümlüdür|mecburdur|teslim edecektir|sağlayacaktır"
    r"|bulunduracaktır|verecektir|verecek ve)"
    r"|\byükleniciye aittir"
    r"|\byüklenici tarafından.*\b(?:yapılır|hazırlanır|temizlenir|karşılanır|teslim edilir)"
)


@dataclass(frozen=True)
class Requirement:
    number: str
    title: str
    page_label: str
    text: str


def select_requirements(clauses: list[StoredClause]) -> list[Requirement]:
    """Clauses with at least one sentence that puts a duty on the contractor."""
    requirements = []
    for clause in clauses:
        duties = [s for s in _SENTENCE_END.split(clause.rule) if _DUTY.search(tr_lower(s))]
        if duties:
            requirements.append(
                Requirement(clause.number, clause.title, clause.page_label, " ".join(duties))
            )
    return requirements


def read_offer(path: Path) -> str:
    if path.suffix.lower() in {".md", ".txt"}:
        try:
            text = path.read_text("utf-8")
        except UnicodeDecodeError as error:
            raise DocumentError("Teklif dosyası UTF-8 metin değil.") from error
    else:
        text = "\n".join(paragraph.text for paragraph in read_document(path).paragraphs)
    if not text.strip():
        raise DocumentError("Teklif dosyası boş.")
    return text


SYSTEM_PROMPT = f"""\
Bir yapım işi teklifinin, şartnamenin yükleniciye verdiği işleri kapsayıp kapsamadığını ön \
incelemeden geçiriyorsun. Son kararı insan verecek. Her gereklilik için bir sonuç yaz:

- covered: Teklif bu işi açıkça üstleniyor. offer_quote alanına teklifteki ilgili cümleyi \
harfi harfine kopyala.
- missing: Bu işin teklifte yer alması beklenir ama hiç geçmiyor. search_words alanına, iş \
teklifte olsaydı geçmesi beklenecek 1-3 ayırt edici sözcüğü yalın halde yaz.
- unclear: Teklif işe değiniyor ama yetersiz ya da belirsiz.
- not_applicable: Bir teklifte taahhüt edilmesi beklenmeyen hüküm (örneğin yalnızca bir \
uyuşmazlık ya da fesih sırasında doğan yükümlülük).

work alanına istenen işi birkaç sözcükle, reason alanına tek cümlelik gerekçe yaz. Emin değilsen \
unclear seç.
{DATA_RULE}"""


class Verdict(BaseModel):
    requirement_id: int
    work: str
    status: Literal["covered", "missing", "unclear", "not_applicable"]
    offer_quote: str = Field(description="covered değilse boş")
    search_words: list[str] = Field(description="missing değilse boş")
    reason: str


class Verdicts(BaseModel):
    verdicts: list[Verdict]


FindingStatus = Literal["missing", "check", "covered", "not_applicable"]


@dataclass(frozen=True)
class Finding:
    """One requirement with the verified result. Always tied to a clause number."""

    requirement: Requirement
    status: FindingStatus
    work: str
    reason: str
    quote: str = ""


@dataclass
class OfferReport:
    findings: list[Finding] = field(default_factory=list)
    cost_usd: float | None = 0.0

    def of(self, status: FindingStatus) -> list[Finding]:
        return [finding for finding in self.findings if finding.status == status]


def check_offer(
    llm: LLMProvider, settings: Settings, requirements: list[Requirement], offer: str
) -> OfferReport:
    """Raise LLMError only if no batch could be evaluated; otherwise report the gaps."""
    report = OfferReport()
    failures: list[LLMError] = []
    model = settings.llm.answer_model
    for start in range(0, len(requirements), BATCH_SIZE):
        batch = dict(enumerate(requirements[start : start + BATCH_SIZE], start=start + 1))
        items = [
            {"id": key, "madde": r.number, "baslik": r.title, "metin": r.text}
            for key, r in batch.items()
        ]
        message = f"{data_block('gereklilikler', items)}\n\n{data_block('teklif', offer)}"
        verdicts: dict[int, Verdict] = {}
        problem = "Model bu gerekliliği değerlendirmedi."
        try:
            result = llm.complete(model=model, system=SYSTEM_PROMPT, user=message, schema=Verdicts)
        except LLMError as error:
            problem = f"Değerlendirilemedi: {error}"
            failures.append(error)
        else:
            verdicts = {verdict.requirement_id: verdict for verdict in result.output.verdicts}
            cost = cost_usd(settings, model, result.input_tokens, result.output_tokens)
            report.cost_usd = (
                None if cost is None or report.cost_usd is None else report.cost_usd + cost
            )
        for key, requirement in batch.items():
            verdict = verdicts.get(key)
            report.findings.append(
                verify(requirement, verdict, offer)
                if verdict
                else Finding(requirement, "check", requirement.title, problem)
            )
    if failures and len(failures) * BATCH_SIZE >= len(requirements):
        raise failures[0]
    return report


def verify(requirement: Requirement, verdict: Verdict, offer: str) -> Finding:
    """Turn a verdict into a finding. What cannot be verified goes to "check"."""
    text = tr_lower(squash(offer))
    status: FindingStatus = "check"
    reason = verdict.reason
    quote = ""
    if verdict.status == "covered":
        quote = squash(verdict.offer_quote)
        if len(quote) >= MIN_QUOTE_CHARS and tr_lower(quote) in text:
            status = "covered"
        else:
            quote, reason = "", f"Modelin gösterdiği alıntı teklifte yok. {reason}"
    elif verdict.status == "missing":
        words = [tr_lower(word.strip()) for word in verdict.search_words if word.strip()]
        present = [word for word in words if re.search(rf"\b{re.escape(word)}", text)]
        if not words:
            reason = f"Eksik denildi ama aranacak sözcük verilmedi. {reason}"
        elif present:
            reason = f"Eksik denildi ama teklifte “{present[0]}” geçiyor. {reason}"
        else:
            status = "missing"
    elif verdict.status == "not_applicable":
        status = "not_applicable"
    return Finding(requirement, status, verdict.work or requirement.title, reason, quote)
