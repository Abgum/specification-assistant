"""LLM judge: compares an answer with the reference answer and the quoted clause."""

from typing import Literal

from pydantic import BaseModel, Field

from tender_assistant.evals.dataset import Question
from tender_assistant.prompting import DATA_RULE, data_block

JUDGE_PROMPT = f"""\
Bir ihale şartnamesi asistanının cevabını puanlıyorsun. Elinde soru, belgeden alıntı, referans \
cevap ve asistanın cevabı var.

- 2: Doğru ve soruyu tam karşılıyor. Farklı sözcükler kullanması ya da belgeye uygun ek bilgi \
vermesi sorun değil.
- 1: Kısmen doğru: sorunun bir bölümü ya da sonucu değiştiren bir koşul eksik.
- 0: Yanlış, referansla çelişiyor ya da soruyu cevaplamıyor.

Üslubu ve uzunluğu puanlama. reason alanına tek cümlelik gerekçe yaz.
{DATA_RULE}"""


class Verdict(BaseModel):
    reason: str = Field(description="Tek cümlelik gerekçe")
    score: Literal[0, 1, 2]


def build_judge_message(question: Question, answer: str) -> str:
    return data_block(
        "degerlendirme",
        {
            "soru": question.question,
            "belgeden_alinti": [item.quote for item in question.evidence],
            "referans_cevap": question.expected_answer,
            "asistanin_cevabi": answer,
        },
    )
