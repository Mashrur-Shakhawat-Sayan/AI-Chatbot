import shutil
from pathlib import Path

from fastapi import FastAPI, File, UploadFile, Request, Form
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.responses import HTMLResponse, RedirectResponse

from src.pipeline.chat_pipeline import answer_question, conversation_memory
from src.pipeline.ingestion_pipeline import ingest_document, ingest_webpage
from src.components.chroma_store import (
    get_chroma_count,
    get_chroma_sources,
    clear_chroma
)


app = FastAPI(title="Local AI Knowledge Chatbot")

app.mount("/static", StaticFiles(directory="static"), name="static")

templates = Jinja2Templates(directory="templates")

RAW_DATA_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")

RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


def get_uploaded_files():
    """
    For the UI, show sources from ChromaDB.
    This includes PDF, TXT, and webpage sources.
    """
    return get_chroma_sources()


def get_chunk_count():
    """
    Count chunks from ChromaDB, not chunks.json.
    """
    return get_chroma_count()


def get_common_context():
    return {
        "uploaded_files": get_uploaded_files(),
        "chunk_count": get_chunk_count()
    }


@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    show_chat = get_chunk_count() > 0

    return templates.TemplateResponse(
        request,
        "index.html",
        {
            "chat_history": conversation_memory,
            "upload_message": None,
            "show_chat_interface": show_chat,
            "selected_mode": getattr(app, "selected_mode", "ollama"),
            **get_common_context()
        }
    )


@app.post("/upload", response_class=HTMLResponse)
async def upload_source(
    request: Request,
    source_type: str = Form(...),
    url: str = Form(None),
    file: UploadFile = File(None)
):
    try:
        if source_type in ["txt", "pdf"]:
            if not file or not file.filename:
                raise ValueError("No file was uploaded.")

            expected_suffix = f".{source_type}"

            if not file.filename.lower().endswith(expected_suffix):
                raise ValueError(
                    f"Invalid file type. Expected a '{expected_suffix}' file."
                )

            allowed_extensions = [".pdf", ".txt"]
            file_suffix = Path(file.filename).suffix.lower()

            if file_suffix not in allowed_extensions:
                raise ValueError("Only PDF and TXT files are supported.")

            safe_filename = Path(file.filename).name
            file_path = RAW_DATA_DIR / safe_filename

            with open(file_path, "wb") as buffer:
                shutil.copyfileobj(file.file, buffer)

            ingest_document(str(file_path))

        elif source_type == "webpage":
            if not url:
                raise ValueError("No URL was provided.")

            if not (url.startswith("http://") or url.startswith("https://")):
                raise ValueError("URL must start with http:// or https://")

            ingest_webpage(url)

        else:
            raise ValueError("Invalid source type specified.")

        return RedirectResponse(url="/", status_code=303)

    except Exception as error:
        show_chat = get_chunk_count() > 0

        return templates.TemplateResponse(
            request,
            "index.html",
            {
                "chat_history": conversation_memory,
                "upload_message": f"Processing failed: {str(error)}",
                "show_chat_interface": show_chat,
                "selected_mode": getattr(app, "selected_mode", "ollama"),
                **get_common_context()
            }
        )


@app.post("/chat", response_class=HTMLResponse)
async def chat(
    request: Request,
    question: str = Form(...),
    use_gemini: str = Form(None)
):
    answer_mode = "gemini" if use_gemini == "on" else "ollama"

    app.selected_mode = answer_mode

    result = answer_question(question, mode=answer_mode)

    return templates.TemplateResponse(
        request,
        "index.html",
        {
            "chat_history": conversation_memory,
            "last_answer": result["answer"],
            "upload_message": None,
            "show_chat_interface": True,
            "selected_mode": answer_mode,
            **get_common_context()
        }
    )


@app.post("/clear")
def clear():
    for file in RAW_DATA_DIR.glob("*"):
        if file.is_file():
            file.unlink()

    for file in PROCESSED_DIR.glob("*"):
        if file.is_file():
            file.unlink()

    clear_chroma()
    conversation_memory.clear()

    return RedirectResponse(url="/", status_code=303)


@app.get("/health")
def health_check():
    return {"status": "healthy"}