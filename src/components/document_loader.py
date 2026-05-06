from pathlib import Path
from pypdf import PdfReader
import requests
from bs4 import BeautifulSoup


def load_pdf(file_path: str) -> str:
    reader = PdfReader(file_path)
    text = ""

    for page_number, page in enumerate(reader.pages, start=1):
        page_text = page.extract_text()
        if page_text:
            text += f"\n\n[Page {page_number}]\n{page_text}"

    return text.strip()


def load_txt(file_path: str) -> str:
    return Path(file_path).read_text(encoding="utf-8", errors="ignore")


def load_webpage(url: str) -> str:
    try:
        response = requests.get(url, headers={'User-Agent': 'Mozilla/5.0'}, timeout=30)
        response.raise_for_status()

        soup = BeautifulSoup(response.content, "html.parser")

        # Remove script and style elements
        for script_or_style in soup(["script", "style"]):
            script_or_style.decompose()

        return soup.body.get_text(" ", strip=True)
    except Exception as e:
        raise RuntimeError(f"Failed to load webpage content from {url}. Error: {e}") from e


def load_document(file_path: str) -> str:
    path = Path(file_path)
    file_type = path.suffix.lower()

    if file_type == ".pdf":
        return load_pdf(file_path)

    if file_type == ".txt":
        return load_txt(file_path)

    raise ValueError("Only PDF and TXT files are supported in this demo.")