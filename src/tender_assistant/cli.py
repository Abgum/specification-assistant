"""Command line: ``tender ingest``, ``tender ask``, ``tender serve``, ``tender eval ...``."""

import argparse
import re
import sys
from datetime import date
from pathlib import Path

from tender_assistant.config import get_settings
from tender_assistant.db import connect
from tender_assistant.ingest import ingest
from tender_assistant.parsing.errors import DocumentError
from tender_assistant.providers.embedding import EmbeddingError, build_embedding_provider

SPEC_TITLES = {"yigs": "Yapım İşleri Genel Şartnamesi"}
_FILENAME = re.compile(r"(?P<key>[a-z0-9-]+?)-(?P<date>\d{4}-\d{2}-\d{2})\.(?:pdf|docx)")


def main() -> None:
    parser = argparse.ArgumentParser(prog="tender")
    commands = parser.add_subparsers(dest="command", required=True)
    ingest_parser = commands.add_parser("ingest", help="index the documents of a folder")
    ingest_parser.add_argument("folder", type=Path, nargs="?", default=Path("data/raw"))
    arguments = parser.parse_args()
    try:
        if arguments.command == "ingest":
            ingest_folder(arguments.folder)
    except (DocumentError, EmbeddingError) as error:
        sys.exit(f"Hata: {error}")


def ingest_folder(folder: Path) -> None:
    """Index files named ``<spec>-<YYYY-MM-DD>.pdf|docx``."""
    files = sorted(path for path in folder.glob("*") if _FILENAME.fullmatch(path.name))
    if not files:
        raise DocumentError(f"{folder} içinde <ad>-<YYYY-AA-GG>.pdf|docx biçiminde belge yok.")
    settings = get_settings()
    embedder = build_embedding_provider(settings)
    with connect(settings.database_url) as connection:
        for path in files:
            match = _FILENAME.fullmatch(path.name)
            assert match is not None
            result = ingest(
                connection,
                embedder,
                path,
                spec_key=match["key"],
                title=SPEC_TITLES.get(match["key"], match["key"]),
                version_date=date.fromisoformat(match["date"]),
                max_chars=settings.chunking.max_chars,
            )
            state = (
                f"{result.clause_count} fıkra, {result.chunk_count} parça"
                if result.created
                else "zaten kayıtlı, yeniden işlenmedi"
            )
            print(f"{path.name}: {state}")
