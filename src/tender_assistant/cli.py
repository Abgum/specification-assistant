"""Command line: ``tender ingest``, ``tender ask``, ``tender serve``, ``tender eval ...``."""

import argparse
import re
import sys
from datetime import date
from pathlib import Path

import uvicorn

from tender_assistant.config import get_settings
from tender_assistant.db import connect, create_schema
from tender_assistant.evals import report, runner
from tender_assistant.evals.dataset import load_dataset
from tender_assistant.ingest import ingest
from tender_assistant.parsing.errors import DocumentError
from tender_assistant.providers.embedding import EmbeddingError, build_embedding_provider
from tender_assistant.providers.llm import build_llm_provider
from tender_assistant.retrieval import DocumentNotFoundError

SPEC_TITLES = {"yigs": "Yapım İşleri Genel Şartnamesi"}
_FILENAME = re.compile(r"(?P<key>[a-z0-9-]+?)-(?P<date>\d{4}-\d{2}-\d{2})\.(?:pdf|docx)")


def main() -> None:
    parser = argparse.ArgumentParser(prog="tender")
    commands = parser.add_subparsers(dest="command", required=True)
    ingest_parser = commands.add_parser("ingest", help="index the documents of a folder")
    ingest_parser.add_argument("folder", type=Path, nargs="?", default=Path("data/raw"))
    serve_parser = commands.add_parser("serve", help="start the web page")
    serve_parser.add_argument("--host", default="127.0.0.1")
    serve_parser.add_argument("--port", type=int, default=8100)
    eval_parser = commands.add_parser("eval", help="measure the system")
    eval_commands = eval_parser.add_subparsers(dest="eval_command", required=True)
    eval_commands.add_parser("retrieval", help="recall and MRR; free")
    full_parser = eval_commands.add_parser("full", help="answers and judge; PAID")
    full_parser.add_argument("--yes", action="store_true", help="skip the cost confirmation")
    eval_commands.add_parser("report", help="write saved results into README.md")
    arguments = parser.parse_args()
    try:
        if arguments.command == "ingest":
            ingest_folder(arguments.folder)
        elif arguments.command == "serve":
            create_schema(get_settings().database_url)
            uvicorn.run("tender_assistant.web.app:app", host=arguments.host, port=arguments.port)
        elif arguments.eval_command == "retrieval":
            eval_retrieval()
        elif arguments.eval_command == "full":
            eval_full(confirmed=arguments.yes)
        else:
            eval_report()
    except (DocumentError, DocumentNotFoundError, EmbeddingError) as error:
        sys.exit(f"Hata: {error}")


def ingest_folder(folder: Path) -> None:
    """Index files named ``<spec>-<YYYY-MM-DD>.pdf|docx``."""
    files = sorted(path for path in folder.glob("*") if _FILENAME.fullmatch(path.name))
    if not files:
        raise DocumentError(f"{folder} içinde <ad>-<YYYY-AA-GG>.pdf|docx biçiminde belge yok.")
    settings = get_settings()
    create_schema(settings.database_url)
    embedder = build_embedding_provider(settings)
    print(f"Embedding modeli hazırlanıyor: {settings.embedding.model}", flush=True)
    embedder.prepare()
    with connect(settings.database_url) as connection:
        for path in files:
            match = _FILENAME.fullmatch(path.name)
            assert match is not None
            print(f"{path.name}: işleniyor (yeni belgede birkaç dakika sürer)", flush=True)
            result = ingest(
                connection,
                embedder,
                path,
                spec_key=match["key"],
                title=SPEC_TITLES.get(match["key"], match["key"]),
                version_date=date.fromisoformat(match["date"]),
                max_chars=settings.chunking.max_chars,
            )
            connection.commit()  # a failure in the next file must not undo this one
            state = (
                f"{result.clause_count} fıkra, {result.chunk_count} parça"
                if result.created
                else "zaten kayıtlı, yeniden işlenmedi"
            )
            print(f"{path.name}: {state}", flush=True)


def eval_retrieval() -> None:
    settings, dataset = get_settings(), load_dataset()
    embedder = runner.prepare(build_embedding_provider(settings), dataset)
    with connect(settings.database_url) as connection:
        run = runner.run_retrieval(connection, embedder, settings, dataset)
    print(f"Kaydedildi: {report.save_run(run, 'retrieval')}")
    eval_report()


def eval_full(*, confirmed: bool) -> None:
    """Show the estimated cost first; nothing is spent before a yes."""
    settings, dataset = get_settings(), load_dataset()
    llm = build_llm_provider(settings)
    embedder = runner.prepare(build_embedding_provider(settings), dataset)
    with connect(settings.database_url) as connection:
        estimate = runner.estimate_cost(connection, embedder, llm, settings, dataset)
    price = "bilinmiyor (config.toml içinde fiyat yok)"
    if estimate.usd is not None:
        price = f"yaklaşık ${estimate.usd:.2f}"
    print(
        f"{estimate.answer_calls} cevap ({settings.llm.answer_model}) ve en çok "
        f"{estimate.judge_calls} judge çağrısı ({settings.llm.judge_model})\n"
        f"Girdi ~{estimate.input_tokens:,} token "
        f"({'API ile sayıldı' if estimate.counted_by_api else 'karakter sayısından tahmin'}), "
        f"çıktı ~{estimate.output_tokens:,} token (varsayım)\n"
        f"Tahmini maliyet: {price}"
    )
    if not confirmed and input("Devam edilsin mi? (evet/hayır) ").strip().lower() != "evet":
        sys.exit("Çalıştırılmadı.")
    run = runner.run_full(embedder, llm, settings, dataset)
    report.save_run(run, "full")
    report.save_run(run, "retrieval")
    count = report.write_scoring_sheet(run, dataset)
    print(f"{count} cevap puanlamanız için {report.HUMAN_SCORES} dosyasına yazıldı.")
    eval_report()


def eval_report() -> None:
    markdown = report.render(report.load_run("retrieval"), report.load_run("full"), load_dataset())
    report.update_readme(markdown)
    print(markdown)
