"""Pre-parsing upload security guardrails: malware, encryption, macros, ZIP bombs, and moderation."""

import base64
import csv
from io import BytesIO, StringIO
import logging
import re
import shutil
import subprocess
from typing import Any
import zipfile

from openai import OpenAI
from pypdf import PdfReader

from app.ingestion.parser import parse_document_bytes
from app.ingestion.tabular_parser import parse_tabular_bytes
from app.ingestion.validator import TABULAR_EXTENSIONS

logger = logging.getLogger("rag_pipeline.guardrails")

_EXECUTABLE_SIGNATURES: tuple[tuple[bytes, str], ...] = (
    (b"MZ", "Windows PE/EXE/DLL executable"),
    (b"\x7fELF", "Linux ELF executable"),
    (b"\xca\xfe\xba\xbe", "macOS Universal Mach-O binary"),
    (b"\xcf\xfa\xed\xfe", "macOS 64-bit Mach-O binary"),
    (b"\xfe\xed\xfa\xcf", "macOS Mach-O binary"),
    (b"#!", "executable shell script"),
)
_OLE2_MAGIC = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"
_ZIP_MAGIC = (b"PK\x03\x04", b"PK\x05\x06")

_PDF_DANGEROUS_TOKENS_RE = re.compile(
    rb"/(JavaScript|JS|Launch|OpenAction|RichMedia|EmbeddedFile|EmbeddedFiles|SubmitForm|ImportData)\b"
)
_XML_DTD_RE = re.compile(rb"<!(?:DOCTYPE|ENTITY)\b", re.IGNORECASE)
_ARCHIVE_DANGEROUS_EXTENSIONS = (
    ".exe",
    ".dll",
    ".bat",
    ".cmd",
    ".ps1",
    ".vbs",
    ".vbe",
    ".js",
    ".jse",
    ".scr",
    ".hta",
    ".jar",
    ".msi",
    ".com",
)
_CSV_DDE_RE = re.compile(
    r"^[=+\-@\t\r]\s*(?:cmd|powershell|mshta|wscript|cscript|rundll32|regsvr32|bash|sh)\b"
    r"|^[=@]\s*(?:HYPERLINK|IMPORTXML|IMPORTHTML|IMPORTDATA|IMPORTRANGE|WEBSERVICE|EXEC|SYSTEM)\s*\(",
    re.IGNORECASE,
)
_BLOCKED_ILLEGAL_TEXT_RE = re.compile(
    r"\b(?:csam|child\s+pornography|child\s+sexual\s+abuse|how\s+to\s+make\s+a\s+bomb|"
    r"synthesize\s+(?:ricin|sarin|fentanyl|methamphetamine))\b",
    re.IGNORECASE,
)
_IMAGE_SIGNATURES: tuple[tuple[bytes, str], ...] = (
    (b"\x89PNG\r\n\x1a\n", "image/png"),
    (b"\xff\xd8\xff", "image/jpeg"),
    (b"GIF87a", "image/gif"),
    (b"GIF89a", "image/gif"),
)


class GuardrailViolationError(ValueError):
    """Raised when an uploaded file fails security, encryption, or safety checks."""


def _detect_image_mime(raw: bytes) -> str | None:
    for sig, mime in _IMAGE_SIGNATURES:
        if raw.startswith(sig):
            return mime
    if raw.startswith(b"RIFF") and len(raw) >= 12 and raw[8:12] == b"WEBP":
        return "image/webp"
    return None


class UploadGuardrails:
    """Multi-layer upload defense inspecting files before local persistence or parsing."""

    def __init__(
        self,
        enabled: bool = True,
        enable_content_moderation: bool = True,
        moderation_model: str = "omni-moderation-latest",
        moderation_fail_closed: bool = False,
        require_clamav: bool = False,
        max_zip_uncompressed_bytes: int = 100 * 1024 * 1024,
        max_zip_entries: int = 1000,
        max_zip_ratio: float = 100.0,
        max_images_per_document: int = 20,
        max_image_bytes: int = 4 * 1024 * 1024,
        openai_api_key: str = "",
        moderation_client: Any | None = None,
    ) -> None:
        self.enabled = enabled
        self.enable_content_moderation = enable_content_moderation
        self.moderation_model = moderation_model
        self.moderation_fail_closed = moderation_fail_closed
        self.require_clamav = require_clamav
        self.max_zip_uncompressed_bytes = max_zip_uncompressed_bytes
        self.max_zip_entries = max_zip_entries
        self.max_zip_ratio = max_zip_ratio
        self.max_images_per_document = max_images_per_document
        self.max_image_bytes = max_image_bytes

        if moderation_client is not None:
            self._moderation_client = moderation_client
        elif openai_api_key:
            self._moderation_client = OpenAI(api_key=openai_api_key)
        else:
            self._moderation_client = None

    @classmethod
    def from_settings(cls, settings: Any) -> "UploadGuardrails":
        """Build an UploadGuardrails instance from application Settings."""
        return cls(
            enabled=settings.enable_upload_guardrails,
            enable_content_moderation=settings.enable_content_moderation,
            moderation_model=settings.moderation_model,
            moderation_fail_closed=settings.moderation_fail_closed,
            require_clamav=settings.require_clamav,
            max_zip_uncompressed_bytes=settings.max_zip_uncompressed_mb * 1024 * 1024,
            max_images_per_document=settings.max_images_per_document,
            openai_api_key=settings.openai_api_key,
        )

    def inspect_upload(self, filename: str, ext: str, content: bytes) -> None:
        """Run all security, encryption, exploit, and safety checks before saving or parsing."""
        if not self.enabled:
            return

        normalized_ext = ext.lower().lstrip(".")
        self._check_magic_and_structure(normalized_ext, content)
        self._run_malware_scan(filename, content)

        embedded_images: list[tuple[str, bytes]] = []
        if normalized_ext == "pdf":
            embedded_images = self._inspect_pdf(content)
        elif normalized_ext in {"docx", "xlsx"}:
            embedded_images = self._inspect_office_zip(normalized_ext, content)
        elif normalized_ext == "csv":
            self._inspect_csv(content)

        if self.enable_content_moderation:
            extracted_text = self._extract_text_for_moderation(filename, normalized_ext, content)
            self._moderate_content(filename, extracted_text, embedded_images)

    # --- Layer 1: Magic Bytes & Structural Sanity ---

    def _check_magic_and_structure(self, ext: str, content: bytes) -> None:
        for sig, label in _EXECUTABLE_SIGNATURES:
            if content.startswith(sig):
                raise GuardrailViolationError(
                    f"Blocked potentially malicious upload: detected {label}."
                )

        if ext == "pdf":
            if b"%PDF-" not in content[:1024]:
                raise GuardrailViolationError(
                    "Invalid PDF signature: file header does not match '%PDF-'."
                )
            return

        if ext in {"docx", "xlsx"}:
            if content.startswith(_OLE2_MAGIC):
                raise GuardrailViolationError(
                    "Encrypted, password-protected, or legacy binary Office files are not allowed."
                )
            if not content.startswith(_ZIP_MAGIC):
                raise GuardrailViolationError(
                    f"Invalid '.{ext}' archive signature: expected OpenXML ZIP container."
                )
            return

        if ext in {"txt", "md", "csv", "xml"}:
            if b"\x00" in content:
                raise GuardrailViolationError(
                    f"Binary null bytes detected inside '.{ext}' text upload."
                )
            if ext == "xml" and _XML_DTD_RE.search(content):
                raise GuardrailViolationError(
                    "Blocked unsafe XML: DOCTYPE and ENTITY declarations (XXE) are prohibited."
                )

    # --- Layer 2: Local Antivirus Hook (ClamAV if installed) ---

    def _run_malware_scan(self, filename: str, content: bytes) -> None:
        clam_bin = shutil.which("clamdscan") or shutil.which("clamscan")
        if clam_bin is None:
            if self.require_clamav:
                raise GuardrailViolationError(
                    "ClamAV malware scanner is required but not installed on host."
                )
            return

        try:
            proc = subprocess.run(
                [clam_bin, "--no-summary", "-"],
                input=content,
                capture_output=True,
                timeout=15,
                check=False,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            if self.require_clamav:
                raise GuardrailViolationError(f"Malware scan failed: {exc}") from exc
            logger.warning("ClamAV scan error for '%s': %s", filename, exc)
            return

        if proc.returncode == 1:
            detail = proc.stdout.decode("utf-8", errors="replace").strip()
            raise GuardrailViolationError(f"Malware detected in '{filename}': {detail or 'infected'}")
        if proc.returncode >= 2 and self.require_clamav:
            detail = proc.stderr.decode("utf-8", errors="replace").strip()
            raise GuardrailViolationError(f"ClamAV scan failed ({proc.returncode}): {detail}")

    # --- Layer 3: Encryption, Macros, ZIP Bombs, Scripts & Image Extraction ---

    def _inspect_pdf(self, content: bytes) -> list[tuple[str, bytes]]:
        if re.search(rb"/Encrypt\b", content):
            raise GuardrailViolationError("Password-protected or encrypted PDF files are not allowed.")

        match = _PDF_DANGEROUS_TOKENS_RE.search(content)
        if match:
            token = match.group(1).decode("ascii", errors="ignore")
            raise GuardrailViolationError(
                f"Blocked unsafe PDF containing active '/{token}' action or embedded payload."
            )

        try:
            reader = PdfReader(BytesIO(content), strict=False)
        except Exception as exc:
            raise GuardrailViolationError(f"Corrupt or unreadable PDF file: {exc}") from exc

        if reader.is_encrypted:
            raise GuardrailViolationError("Password-protected or encrypted PDF files are not allowed.")

        images: list[tuple[str, bytes]] = []
        for page in reader.pages:
            for image_file in page.images:
                raw_img = bytes(image_file.data)
                mime = _detect_image_mime(raw_img)
                if mime is None:
                    continue
                if len(raw_img) <= self.max_image_bytes:
                    images.append((mime, raw_img))
                if len(images) >= self.max_images_per_document:
                    return images
        return images

    def _inspect_office_zip(self, ext: str, content: bytes) -> list[tuple[str, bytes]]:
        try:
            archive = zipfile.ZipFile(BytesIO(content))
        except zipfile.BadZipFile as exc:
            raise GuardrailViolationError(f"Corrupt or unreadable '.{ext}' archive.") from exc

        images: list[tuple[str, bytes]] = []
        with archive:
            infos = archive.infolist()
            if len(infos) > self.max_zip_entries:
                raise GuardrailViolationError(
                    f"Archive exceeds maximum allowed entry count ({self.max_zip_entries})."
                )

            total_uncompressed = 0
            entry_names: set[str] = set()
            for info in infos:
                name = info.filename
                lower_name = name.lower()
                entry_names.add(lower_name)

                if name.startswith("/") or ".." in name.split("/"):
                    raise GuardrailViolationError(f"Blocked unsafe archive path '{name}'.")
                if info.flag_bits & 0x1:
                    raise GuardrailViolationError(
                        f"Password-protected or encrypted '.{ext}' files are not allowed."
                    )
                if (
                    "vbaproject.bin" in lower_name
                    or "vbadata.xml" in lower_name
                    or "/activex/" in lower_name
                    or lower_name.startswith("activex/")
                    or lower_name.endswith(_ARCHIVE_DANGEROUS_EXTENSIONS)
                ):
                    raise GuardrailViolationError(
                        f"Blocked unsafe '.{ext}' containing macros, ActiveX, or scripts ('{name}')."
                    )

                total_uncompressed += max(0, info.file_size)
                if total_uncompressed > self.max_zip_uncompressed_bytes:
                    raise GuardrailViolationError(
                        "Blocked suspected ZIP bomb: uncompressed size exceeds limit."
                    )

            ratio = total_uncompressed / max(len(content), 1)
            if ratio > self.max_zip_ratio and total_uncompressed > 10 * 1024 * 1024:
                raise GuardrailViolationError(
                    "Blocked suspected ZIP bomb: abnormal compression ratio."
                )

            required_marker = "word/document.xml" if ext == "docx" else "xl/workbook.xml"
            if required_marker not in entry_names:
                raise GuardrailViolationError(
                    f"Invalid '.{ext}' structure: missing '{required_marker}'."
                )

            media_prefix = "word/media/" if ext == "docx" else "xl/media/"
            for info in infos:
                if not info.filename.lower().startswith(media_prefix) or info.is_dir():
                    continue
                if info.file_size > self.max_image_bytes:
                    continue
                raw_img = archive.read(info.filename)
                mime = _detect_image_mime(raw_img)
                if mime is not None:
                    images.append((mime, raw_img))
                if len(images) >= self.max_images_per_document:
                    break

        return images

    @staticmethod
    def _inspect_csv(content: bytes) -> None:
        try:
            text = content.decode("utf-8-sig")
        except UnicodeDecodeError:
            text = content.decode("latin-1")
        for row in csv.reader(StringIO(text)):
            for cell in row:
                if cell and _CSV_DDE_RE.search(cell.strip()):
                    raise GuardrailViolationError(
                        "Blocked CSV containing dangerous spreadsheet formula / DDE injection."
                    )

    # --- Layer 4: Illegal Text & Embedded Image Moderation (Nudity / NSFW / Illicit) ---

    @staticmethod
    def _extract_text_for_moderation(filename: str, ext: str, content: bytes) -> str:
        try:
            if ext in TABULAR_EXTENSIONS:
                tables = parse_tabular_bytes(filename=filename, content=content, document_id="guardrail")
                parts: list[str] = []
                for table in tables:
                    parts.append(" ".join(table.columns))
                    for row in table.rows[:200]:
                        parts.append(" ".join("" if val is None else str(val) for val in row))
                return "\n".join(parts)[:24000]
            return parse_document_bytes(filename=filename, content=content)[:24000]
        except ValueError as exc:
            raise GuardrailViolationError(f"Unparseable '{filename}': {exc}") from exc

    def _moderate_content(
        self,
        filename: str,
        text: str,
        embedded_images: list[tuple[str, bytes]],
    ) -> None:
        if text and _BLOCKED_ILLEGAL_TEXT_RE.search(text):
            raise GuardrailViolationError(
                f"Blocked '{filename}': content matched prohibited illegal/harmful policy terms."
            )

        client = self._moderation_client
        if client is None or not hasattr(client, "moderations"):
            if embedded_images and self.moderation_fail_closed:
                raise GuardrailViolationError(
                    f"Blocked '{filename}': embedded images require content moderation (no API key configured)."
                )
            if embedded_images:
                logger.warning(
                    "Document '%s' contains %d embedded image(s); visual moderation skipped (no moderation client).",
                    filename,
                    len(embedded_images),
                )
            return

        if text.strip():
            for offset in range(0, len(text), 8000):
                segment = text[offset : offset + 8000]
                self._check_moderation_response(
                    filename=filename,
                    payload=segment,
                    client=client,
                )

        for mime, raw_img in embedded_images:
            b64 = base64.b64encode(raw_img).decode("ascii")
            data_url = f"data:{mime};base64,{b64}"
            self._check_moderation_response(
                filename=filename,
                payload=[{"type": "image_url", "image_url": {"url": data_url}}],
                client=client,
            )

    def _check_moderation_response(self, filename: str, payload: Any, client: Any) -> None:
        try:
            response = client.moderations.create(
                model=self.moderation_model,
                input=payload,
            )
        except Exception as exc:
            if self.moderation_fail_closed:
                raise GuardrailViolationError(
                    f"Content moderation service unavailable for '{filename}': {exc}"
                ) from exc
            logger.warning("Content moderation call failed for '%s': %s", filename, exc)
            return

        results = getattr(response, "results", []) or []
        for item in results:
            if not getattr(item, "flagged", False):
                continue
            categories_obj = getattr(item, "categories", None)
            triggered: list[str] = []
            if categories_obj is not None:
                cat_dict = (
                    categories_obj.model_dump()
                    if hasattr(categories_obj, "model_dump")
                    else dict(categories_obj)
                )
                triggered = [name for name, active in cat_dict.items() if active]
            reason = ", ".join(triggered) if triggered else "policy violation"
            raise GuardrailViolationError(
                f"Blocked '{filename}': flagged by safety moderation ({reason})."
            )
