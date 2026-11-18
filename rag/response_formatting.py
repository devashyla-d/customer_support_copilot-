import re
from pathlib import Path


_DOCUMENT_EXTENSIONS = {".pdf", ".docx", ".txt", ".md"}
_INTERNAL_DOCUMENT_ID = r"\b[A-Z]{2,6}(?:-[A-Z]{2,6})+-\d{2,4}\b"
_CHUNK_REFERENCE = re.compile(
    r"(?:,?\s*(?:specifically|particularly)\s+)?"
    r"(?:\(\s*)?\b(?:retrieved\s+)?chunks?(?:\s+(?:number|id|no\.?))?\s*[:#]?\s*"
    r"[\w:-]*\d[\w:-]*(?:\s*\))?",
    re.IGNORECASE,
)
_DOCUMENT_ID_LABEL = re.compile(
    r"\b(?:document|doc)\s+(?:id|identifier|number)\s*[:#]?\s*(?:" + _INTERNAL_DOCUMENT_ID + r")?",
    re.IGNORECASE,
)
_ACCORDING_TO_DOCUMENT = re.compile(
    r"\b(?:according to|as stated in|as described in|per)\s+(?:the\s+)?(?:document|source)\s*[,:]?\s*",
    re.IGNORECASE,
)
_INTERNAL_REFERENCE_LABEL = re.compile(
    r"\b(?:(?:(?:according\s+to|as\s+stated\s+in|as\s+per|per|in)\s+)?"
    r"(?:reference\s+material|retrieved\s+passage)(?:\s*[:#]?\s*\d+)?|"
    r"chunk\s+(?:number|id)(?:\s*[:#]?\s*[\w:-]*\d[\w:-]*)?)\b[,:]?\s*",
    re.IGNORECASE,
)
_BACKEND_TERMS = re.compile(
    r"\b(?:chunks?|embeddings?|vector(?:s| search| retrieval)?|similarity scores?|"
    r"retrieval scores?|retrieved context|chroma\s?db|sqlite)\b",
    re.IGNORECASE,
)
_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+")


def display_document_name(document_name: str) -> str:
    display_name = Path(document_name).name
    extension = Path(display_name).suffix
    while Path(display_name).suffix.lower() in _DOCUMENT_EXTENSIONS:
        display_name = Path(display_name).stem
    display_name = re.sub(r"^\d+_", "", display_name)
    display_name = re.sub(r"\s+", " ", display_name.replace("_", " ")).strip()
    return f"{display_name}{extension.lower()}" if display_name else ""


def scrub_internal_identifiers(text: str) -> str:
    text = _DOCUMENT_ID_LABEL.sub("", text)
    return re.sub(_INTERNAL_DOCUMENT_ID, "", text)


def strip_internal_reference_labels(text: str) -> str:
    return _INTERNAL_REFERENCE_LABEL.sub("", text)


def sanitize_answer(answer: str) -> str:
    answer = strip_internal_reference_labels(answer)
    answer = _CHUNK_REFERENCE.sub("", answer)
    answer = scrub_internal_identifiers(answer)
    answer = _ACCORDING_TO_DOCUMENT.sub("", answer)

    cleaned_lines = []
    for line in answer.splitlines():
        sentences = [
            sentence
            for sentence in _SENTENCE_BOUNDARY.split(line)
            if not _BACKEND_TERMS.search(sentence)
        ]
        cleaned_line = " ".join(sentences)
        cleaned_line = re.sub(r"\(\s*\)", "", cleaned_line)
        cleaned_line = re.sub(r"\s+([,.;:])", r"\1", cleaned_line)
        cleaned_line = re.sub(r"^([\s*\-•]*)[,;:]\s*", r"\1", cleaned_line)
        cleaned_line = re.sub(r"[ \t]{2,}", " ", cleaned_line).rstrip()
        if cleaned_line.strip() or not line.strip():
            cleaned_lines.append(cleaned_line)

    cleaned = re.sub(r"\n{3,}", "\n\n", "\n".join(cleaned_lines)).strip()
    return re.sub(
        r"^([\s*\-•]*)([a-z])",
        lambda match: match.group(1) + match.group(2).upper(),
        cleaned,
    )


def trim_incomplete_ending(answer: str) -> str:
    stripped = answer.rstrip()
    if not stripped or stripped[-1] in ".!?:)\"'`*":
        return answer
    boundaries = list(re.finditer(r"[.!?](?=\s|$)", stripped))
    if not boundaries:
        return answer
    return stripped[: boundaries[-1].end()]


def format_source_links(sources: list[dict]) -> list[tuple[str, str | None]]:
    """Return unique (display name, stored file name) pairs; file name is None for non-documents."""
    links = []
    for source in sources:
        if source.get("source_type") == "customer_context":
            continue
        file_name = Path(str(source.get("document_name", ""))).name
        link = (display_document_name(file_name), file_name or None)
        if link[0] and link not in links:
            links.append(link)
    return links


def format_source_names(sources: list[dict]) -> list[str]:
    return [name for name, _ in format_source_links(sources)]
