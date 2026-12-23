"""PDF and DOCX files -> paragraphs with page numbers."""

import re
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from zipfile import BadZipFile

import docx
import pdfplumber
from docx.opc.exceptions import PackageNotFoundError
from docx.oxml.ns import qn
from docx.table import Table
from docx.text.paragraph import Paragraph as DocxParagraph
from pdfminer.pdfexceptions import PDFException
from pdfplumber.utils.exceptions import PdfminerException

from tender_assistant.domain import Paragraph, SourceDocument
from tender_assistant.parsing.errors import (
    DocumentError,
    ScannedPdfError,
    UnreadableDocumentError,
)
from tender_assistant.text import squash

MIN_CHARS_PER_PAGE = 50
_ENUMERATOR = re.compile(r"(?:madde\s+\d+|\(?\d+\)|\(?[a-zçğıöşü]\)|\d+\.\d+)", re.IGNORECASE)


def read_document(path: Path) -> SourceDocument:
    readers = {".pdf": read_pdf, ".docx": read_docx}
    reader = readers.get(path.suffix.lower())
    if reader is None:
        raise DocumentError(f"Desteklenmeyen dosya türü: {path.suffix}. PDF ya da DOCX yükleyin.")
    if not path.is_file():
        raise UnreadableDocumentError(f"Dosya bulunamadı: {path}")
    return reader(path)


def read_pdf(path: Path) -> SourceDocument:
    try:
        with pdfplumber.open(path) as pdf:
            char_count = sum(len(page.chars) for page in pdf.pages)
            if char_count < MIN_CHARS_PER_PAGE * len(pdf.pages):
                raise ScannedPdfError(
                    "Bu PDF taranmış görünüyor: metin katmanı yok. "
                    "OCR desteklenmiyor, metin içeren bir PDF ya da DOCX yükleyin."
                )
            lines = list(_pdf_lines(pdf))
            page_count = len(pdf.pages)
    except (PdfminerException, PDFException) as error:
        raise UnreadableDocumentError(f"PDF okunamadı: {path.name}") from error
    return SourceDocument(_join_lines(lines), page_count, pages_are_approximate=False)


def _pdf_lines(pdf: Any) -> Iterator[tuple[str, float, int]]:
    """Yield (text, left edge, page) for body lines.

    Word draws a short rule above footnotes, so everything below that rule is
    dropped. Footnote markers are superscripts and are dropped by font size.
    """
    sizes = Counter(round(char["size"], 1) for page in pdf.pages for char in page.chars)
    body_size = sizes.most_common(1)[0][0]
    for page in pdf.pages:
        body = page.crop((0, 0, page.width, _footnote_top(page))).filter(
            lambda obj: obj["object_type"] != "char" or obj["size"] >= body_size * 0.9
        )
        for line in body.extract_text_lines():
            # A removed footnote marker leaves a gap before the bracket.
            text = squash(line["text"]).replace(" )", ")")
            if text and not text.isdigit():  # a line with only digits is the page number
                yield text, line["x0"], page.page_number


def _footnote_top(page: Any) -> float:
    """Top of the footnote rule (2 inches wide, hairline), or the page bottom."""
    rules = [
        shape["top"]
        for shape in [*page.rects, *page.lines]
        if 130 < shape["width"] < 160 and shape["height"] < 2 and shape["top"] > page.height * 0.4
    ]
    return float(min(rules, default=page.height))


def _join_lines(lines: list[tuple[str, float, int]]) -> list[Paragraph]:
    """Join wrapped lines. The first line of a paragraph is indented.

    If a document has no indentation, a line that starts with an enumerator
    ("(2)", "a)", "Madde 3") starts a paragraph instead.
    """
    margin = Counter(round(x0) for _, x0, _ in lines).most_common(1)[0][0]
    indented = [x0 > margin + 5 for _, x0, _ in lines]
    uses_indent = sum(indented) >= 0.05 * len(lines)
    paragraphs: list[Paragraph] = []
    for (text, _, page), is_indented in zip(lines, indented, strict=True):
        starts = is_indented if uses_indent else bool(_ENUMERATOR.match(text))
        if starts or not paragraphs:
            paragraphs.append(Paragraph(text, page))
        else:
            last = paragraphs[-1]
            paragraphs[-1] = Paragraph(f"{last.text} {text}", last.page)
    return paragraphs


def read_docx(path: Path) -> SourceDocument:
    """Read a DOCX. Pages come from Word's last layout and are approximate."""
    try:
        document = docx.Document(str(path))
    except (PackageNotFoundError, BadZipFile, KeyError, ValueError) as error:
        raise UnreadableDocumentError(f"DOCX okunamadı: {path.name}") from error

    has_page_hints = next(document.element.iter(qn("w:lastRenderedPageBreak")), None) is not None
    page = 1
    paragraphs: list[Paragraph] = []
    for source in _docx_paragraphs(document):
        start_page = page
        seen_text = False
        for node in source._p.iter(qn("w:t"), qn("w:lastRenderedPageBreak")):
            if node.tag == qn("w:lastRenderedPageBreak"):
                page += 1
                if not seen_text:
                    start_page = page
            elif node.text and node.text.strip():
                seen_text = True
        text = squash(source.text)
        if text:
            paragraphs.append(Paragraph(text, start_page if has_page_hints else None))
    if not paragraphs:
        raise UnreadableDocumentError(f"DOCX içinde metin yok: {path.name}")
    return SourceDocument(paragraphs, page if has_page_hints else None, pages_are_approximate=True)


def _docx_paragraphs(document: Any) -> Iterator[DocxParagraph]:
    for block in document.iter_inner_content():
        if isinstance(block, Table):
            for row in block.rows:
                for cell in row.cells:
                    yield from cell.paragraphs
        else:
            yield block
