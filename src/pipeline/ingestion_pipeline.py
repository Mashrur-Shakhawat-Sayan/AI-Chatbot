import hashlib
import re
from pathlib import Path
from urllib.parse import urlparse

from src.components.document_loader import load_document, load_webpage
from src.components.text_splitter import split_text
from src.components.chroma_store import add_chunks_to_chroma


PROCESSED_DIR = Path("data/processed")


def clean_text_for_utf8(text: str) -> str:
    if not text:
        return ""

    text = text.encode("utf-8", errors="ignore").decode("utf-8", errors="ignore")
    text = text.replace("\x00", " ")
    return text


def make_safe_filename(name: str) -> str:
    name = re.sub(r"[^a-zA-Z0-9._-]", "_", name)
    return name[:120]


def webpage_name_from_url(url: str) -> str:
    parsed = urlparse(url)
    base = f"{parsed.netloc}{parsed.path}"
    base = base.strip("/") or "webpage"
    short_hash = hashlib.md5(url.encode("utf-8")).hexdigest()[:8]
    return make_safe_filename(f"{base}_{short_hash}.html")


def ingest_source(source: str, document_name: str, is_webpage: bool = False):
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    if is_webpage:
        raw_text = load_webpage(source)
    else:
        raw_text = load_document(source)

    raw_text = clean_text_for_utf8(raw_text)

    if not raw_text.strip():
        raise ValueError("No readable text found in the given source.")

    safe_document_name = make_safe_filename(document_name)

    processed_text_path = PROCESSED_DIR / f"{Path(safe_document_name).stem}.txt"
    processed_text_path.write_text(raw_text, encoding="utf-8", errors="ignore")

    chunks = split_text(raw_text)

    chunk_records = []

    for chunk in chunks:
        chunk_records.append(
            {
                "document": safe_document_name,
                "source": source,
                "chunk_id": chunk["chunk_id"],
                "text": clean_text_for_utf8(chunk["text"])
            }
        )

    total_chunks = add_chunks_to_chroma(chunk_records)

    return {
        "document": safe_document_name,
        "total_characters": len(raw_text),
        "total_chunks": total_chunks,
        "status": "success"
    }


def ingest_document(file_path: str):
    document_name = Path(file_path).name
    return ingest_source(
        source=file_path,
        document_name=document_name,
        is_webpage=False
    )


def ingest_webpage(url: str):
    document_name = webpage_name_from_url(url)
    return ingest_source(
        source=url,
        document_name=document_name,
        is_webpage=True
    )