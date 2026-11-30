"""Unstructured text document parser for .txt, .md, .pdf, .docx, and .xml files."""

from io import BytesIO
from pathlib import Path
import xml.etree.ElementTree as ET
import zipfile

from pypdf import PdfReader

from app.ingestion.validator import TABULAR_EXTENSIONS


class UnsupportedDocumentError(ValueError):
    """Raised when an unstructured document file extension cannot be parsed."""


def parse_document_bytes(filename: str, content: bytes) -> str:
    """
    Extract clean plain text from unstructured document bytes based on file extension.
    
    Unlike .pdf (page streams via pypdf), .docx (ZIP + word/document.xml), or .xml (tag/attribute tree walking), 
    .txt and .md already store readable text directly.  
    """
    ext = Path(filename).suffix.lower().lstrip(".")

    if ext in TABULAR_EXTENSIONS:
        raise UnsupportedDocumentError(
            f"'.{ext}' is a tabular format and belongs to the tabular SQLite flow."
        )

    if ext in {"txt", "md"}:
        return content.decode("utf-8", errors="replace").strip()

    if ext == "pdf":
        return _extract_pdf_text(content)

    if ext == "docx":
        return _extract_docx_text(content)

    if ext == "xml":
        return _extract_xml_text(content)

    raise UnsupportedDocumentError(f"No parser registered for '.{ext}' files.")


def _extract_pdf_text(content: bytes) -> str:
    """Extract text page by page from PDF bytes."""
    pdf_stream = BytesIO(content)
    reader = PdfReader(pdf_stream)

    page_texts: list[str] = []
    for page in reader.pages:
        raw_text = page.extract_text() or ""
        cleaned = raw_text.strip()
        if cleaned:
            page_texts.append(cleaned)

    return "\n\n".join(page_texts)


def _extract_docx_text(content: bytes) -> str:
    """Extract paragraph text from a DOCX zip archive without native dependencies."""
    docx_stream = BytesIO(content)
    with zipfile.ZipFile(docx_stream) as archive:
        xml_bytes = archive.read("word/document.xml")

    root = ET.fromstring(xml_bytes)

    paragraphs: list[str] = []
    for element in root.iter():
        if not element.tag.endswith("}p"):
            continue
        paragraph_text = _helper_extract_paragraph_text(element)
        if paragraph_text:
            paragraphs.append(paragraph_text)

    return "\n\n".join(paragraphs)


def _extract_xml_text(content: bytes) -> str:
    """Extract readable text lines from standalone XML file bytes."""
    if not content.strip():
        return ""

    try:
        root = ET.fromstring(content)
    except ET.ParseError as exc:
        raise ValueError(f"Invalid XML file: {exc}") from exc

    lines: list[str] = []
    for element in root.iter():
        tag_name = _helper_strip_xml_namespace(element.tag)

        attr_parts: list[str] = []
        for key, val in element.attrib.items():
            attr_name = _helper_strip_xml_namespace(key)
            attr_parts.append(f"{attr_name}={val}")

        text_value = (element.text or "").strip()
        if text_value and attr_parts:
            attrs = ", ".join(attr_parts)
            lines.append(f"{tag_name} ({attrs}): {text_value}")
        elif text_value:
            lines.append(f"{tag_name}: {text_value}")
        elif attr_parts:
            attrs = ", ".join(attr_parts)
            lines.append(f"{tag_name}: {attrs}")

        tail_value = (element.tail or "").strip()
        if tail_value:
            lines.append(tail_value)

    return "\n".join(lines)


def _helper_extract_paragraph_text(paragraph_node: ET.Element) -> str:
    """Collect all text runs inside one Word paragraph XML element."""
    text_parts: list[str] = []
    for child in paragraph_node.iter():
        if child.tag.endswith("}t") and child.text:
            text_parts.append(child.text)
    return "".join(text_parts).strip()


def _helper_strip_xml_namespace(tag: str) -> str:
    """Remove '{namespace}' prefix from an XML element tag or attribute name."""
    if "}" in tag:
        return tag.rsplit("}", 1)[1]
    return tag
