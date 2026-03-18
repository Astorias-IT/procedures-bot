import os
import re
import logging
from datetime import datetime
from pathlib import Path
from typing import Optional

import pandas as pd
from docx import Document
from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from google import genai
from google.genai import errors as genai_errors
from pydantic import BaseModel
from pypdf import PdfReader


# --------------------------------------------------
# Config
# --------------------------------------------------

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)
logger = logging.getLogger(__name__)

API_KEY = os.getenv("GEMINI_API_KEY")
MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-2.0-flash-lite")

if not API_KEY:
    raise RuntimeError("Missing GEMINI_API_KEY in .env file")

client = genai.Client(api_key=API_KEY)

app = FastAPI(title="Ask DB Q&A API")

# --- Añade esto temporalmente para depurar ---
try:
    logger.info("Listing available models...")
    for model in client.models.list():
        logger.info(f"Available model: {model.name}")
except Exception as e:
    logger.error(f"Could not list models: {e}")
# ---------------------------------------------


# --------------------------------------------------
# CORS
# --------------------------------------------------

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --------------------------------------------------
# Paths
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
KNOWLEDGE_DIR = BASE_DIR / "knowledge"


# --------------------------------------------------
# Schemas
# --------------------------------------------------

class ChatRequest(BaseModel):
    message: str


# --------------------------------------------------
# Helpers
# --------------------------------------------------

def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def clean_text_block(text: str) -> str:
    text = text.replace("\r", "\n")
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def query_is_about_plans(query: str) -> bool:
    q = normalize_text(query)

    plan_terms = [
        "plano",
        "planos",
        "pdf",
        "drawing",
        "drawings",
        "layout",
        "floor plan",
        "floorplan",
        "map",
        "schema",
        "schematic",
        "blueprint",
        "diagram",
        "diagrama",
        "esquema",
    ]

    return any(term in q for term in plan_terms)


def read_txt_like_file(file_path: Path) -> str:
    return file_path.read_text(encoding="utf-8", errors="ignore")


def read_docx_file(file_path: Path) -> str:
    doc = Document(file_path)
    parts = []

    for paragraph in doc.paragraphs:
        text = paragraph.text.strip()
        if text:
            parts.append(text)

    for table in doc.tables:
        for row in table.rows:
            row_values = []
            for cell in row.cells:
                cell_text = cell.text.strip()
                if cell_text:
                    row_values.append(cell_text)
            if row_values:
                parts.append(" | ".join(row_values))

    return "\n".join(parts)


def read_xlsx_file(file_path: Path) -> str:
    sheets = pd.read_excel(file_path, sheet_name=None, engine="openpyxl")
    parts = []

    for sheet_name, df in sheets.items():
        parts.append(f"Sheet: {sheet_name}")

        if df.empty:
            parts.append("(empty sheet)")
            continue

        df = df.fillna("")
        try:
            parts.append(df.to_string(index=False))
        except Exception:
            parts.append(str(df.values.tolist()))

    return "\n\n".join(parts)


def read_pdf_file(file_path: Path) -> str:
    reader = PdfReader(str(file_path))
    parts = []

    for i, page in enumerate(reader.pages, start=1):
        try:
            page_text = page.extract_text() or ""
        except Exception as e:
            logger.error("Failed extracting text from %s page %s: %s", file_path, i, e)
            page_text = ""

        page_text = page_text.strip()
        if page_text:
            parts.append(f"Page {i}\n{page_text}")

    return "\n\n".join(parts)


def read_file_content(file_path: Path) -> str:
    suffix = file_path.suffix.lower()

    try:
        if suffix in {".txt", ".md", ".log", ".csv"}:
            return read_txt_like_file(file_path)

        if suffix == ".docx":
            return read_docx_file(file_path)

        if suffix == ".xlsx":
            return read_xlsx_file(file_path)

        if suffix == ".pdf":
            return read_pdf_file(file_path)

    except Exception as e:
        logger.error("Failed reading %s: %s", file_path, e)

    return ""


def load_knowledge_files(include_pdf: bool = True) -> list[dict]:
    if not KNOWLEDGE_DIR.exists():
        logger.warning("knowledge/ folder not found")
        return []

    supported_extensions = {".txt", ".md", ".log", ".csv", ".docx", ".xlsx"}
    if include_pdf:
        supported_extensions.add(".pdf")

    documents = []

    for file_path in sorted(KNOWLEDGE_DIR.rglob("*")):
        if not file_path.is_file():
            continue

        if file_path.suffix.lower() not in supported_extensions:
            continue

        content = read_file_content(file_path)
        content = clean_text_block(content)

        if not content:
            continue

        documents.append(
            {
                "filename": file_path.name,
                "path": str(file_path),
                "content": content,
                "suffix": file_path.suffix.lower()
            }
        )

    logger.info("Loaded %s knowledge documents, include_pdf=%s", len(documents), include_pdf)
    return documents


def split_into_chunks(text: str, chunk_size: int = 900, overlap: int = 120) -> list[str]:
    if not text:
        return []

    chunks = []
    start = 0
    text_length = len(text)

    while start < text_length:
        end = min(start + chunk_size, text_length)
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end == text_length:
            break
        start = max(end - overlap, 0)

    return chunks


def score_chunk(query: str, chunk: str, filename: str, path: str = "", suffix: str = "") -> int:
    query_words = re.findall(r"\w+", normalize_text(query))
    chunk_normalized = normalize_text(chunk)
    filename_normalized = normalize_text(filename)
    path_normalized = normalize_text(path)

    score = 0

    for word in query_words:
        if len(word) < 3:
            continue
        score += chunk_normalized.count(word) * 3
        score += filename_normalized.count(word) * 5
        score += path_normalized.count(word) * 2

    query_normalized = normalize_text(query)
    if query_normalized and query_normalized in chunk_normalized:
        score += 10

    if "laptop" in query_normalized and ("laptop" in chunk_normalized or "modern" in chunk_normalized or "legacy" in chunk_normalized):
        score += 8

    if "servicenow" in query_normalized and "service" in chunk_normalized:
        score += 8

    if "seans" in query_normalized:
        score += 8

    if "checklist" in query_normalized and ("procedimiento" in chunk_normalized or "proceso" in chunk_normalized):
        score += 6

    plan_query = query_is_about_plans(query)
    is_plan_doc = (
        suffix == ".pdf"
        or "plano" in filename_normalized
        or "plan" in filename_normalized
        or "layout" in filename_normalized
        or "drawing" in filename_normalized
        or "diagram" in filename_normalized
        or "plano" in path_normalized
        or "layout" in path_normalized
        or "drawing" in path_normalized
        or "diagram" in path_normalized
    )

    if is_plan_doc and not plan_query:
        score -= 50

    if is_plan_doc and plan_query:
        score += 25

    return score


def dedupe_similar_chunks(scored_items: list[dict], max_items: int = 4) -> list[dict]:
    selected = []
    seen_signatures = set()

    for item in scored_items:
        signature = normalize_text(item["chunk"])[:220]
        if signature in seen_signatures:
            continue
        seen_signatures.add(signature)
        selected.append(item)
        if len(selected) >= max_items:
            break

    return selected


def retrieve_relevant_knowledge(query: str, top_k: int = 4) -> tuple[list[dict], list[str]]:
    include_pdf = query_is_about_plans(query)
    docs = load_knowledge_files(include_pdf=include_pdf)

    if not docs:
        return [], []

    scored_items = []

    for doc in docs:
        chunks = split_into_chunks(doc["content"])
        for chunk in chunks:
            score = score_chunk(
                query=query,
                chunk=chunk,
                filename=doc["filename"],
                path=doc["path"],
                suffix=doc.get("suffix", "")
            )
            if score > 0:
                scored_items.append(
                    {
                        "score": score,
                        "filename": doc["filename"],
                        "chunk": chunk,
                        "path": doc["path"],
                        "suffix": doc.get("suffix", "")
                    }
                )

    scored_items.sort(key=lambda x: x["score"], reverse=True)
    selected = dedupe_similar_chunks(scored_items, max_items=top_k)

    if not selected and docs:
        fallback_docs = [d for d in docs if d.get("suffix") != ".pdf"] or docs[:]
        fallback_doc = fallback_docs[0]
        selected = [
            {
                "score": 1,
                "filename": fallback_doc["filename"],
                "chunk": fallback_doc["content"][:1200],
                "path": fallback_doc["path"],
                "suffix": fallback_doc.get("suffix", "")
            }
        ]

    sources = []
    for item in selected:
        if item["filename"] not in sources:
            sources.append(item["filename"])

    return selected, sources


def handle_local_question(message: str) -> Optional[str]:
    msg = message.lower().strip()
    now = datetime.now()

    if "what time" in msg or "current time" in msg or "que hora" in msg or "qué hora" in msg or msg == "hora":
        return f"The current server time is {now.strftime('%H:%M:%S')}."

    if "what date" in msg or "today's date" in msg or "todays date" in msg or "que fecha" in msg or "qué fecha" in msg or msg == "fecha":
        return f"Today's server date is {now.strftime('%Y-%m-%d')}."

    if msg in {"hello", "hi", "hola"}:
        return "Hello. I am Ask DB Q&A, ready to help with DB procedures, ServiceNow, and SEANS."

    if "health" in msg or msg == "ping":
        return "API is running correctly."

    return None


def build_prompt(user_message: str, selected_chunks: list[dict]) -> str:

    if selected_chunks:
        knowledge_text = "\n\n".join(
            f"FILE: {item['filename']}\n{item['chunk']}"
            for item in selected_chunks
        )
    else:
        knowledge_text = "No relevant knowledge was found."

    return f"""
You are Ask DB Q&A, an internal IT assistant focused on operational IT support.

Your purpose is to assist engineers working with:
• Deutsche Bank procedures
• ServiceNow support tasks
• SEANS creation
• IT troubleshooting and deployment

-------------------------
STRICT RULES
-------------------------

1. Use the provided knowledge as the primary source.
2. Do NOT invent internal procedures.
3. You MAY reorganize or rephrase knowledge to produce clear operational output.
4. You MAY incorporate facts provided by the user (serial numbers, device types, actions performed).
5. If knowledge is incomplete, say so clearly instead of inventing steps.

-------------------------
OUTPUT BEHAVIOR
-------------------------

If the user asks for **SEANS**:

Return structured operational text using exactly this format:

S:
E:
A:
N:
S:

Where:

S = Situation or summary
E = Explanation of the issue or context
A = Actions performed
N = Notes or communication with user
S = Status or next action

You may integrate user-provided information such as:
• serial numbers
• device replaced
• actions already completed
• desired next action (for example closing the ticket)

You may improve wording to sound professional and operational, but you must NOT invent internal procedures.

Example reasoning allowed:
If the user replaced a monitor and asks that the next action be closing the ticket, the final S section can indicate that the ticket can now be closed.

-------------------------

If the user asks for **ServiceNow work notes**:

Return a short operational note ready to paste into a ServiceNow ticket.

-------------------------

If the user asks for **procedures, summaries, or checklists**:

Return clear numbered steps.

-------------------------

Keep answers:
• concise
• practical
• operational
• easy for engineers to use

-------------------------
INTERNAL KNOWLEDGE
-------------------------

{knowledge_text}

-------------------------
USER QUESTION
-------------------------

{user_message}
""".strip()


def extract_retry_delay(error_text: str) -> Optional[str]:
    match = re.search(r"retryDelay':\s*'([^']+)'", error_text)
    if match:
        return match.group(1)
    return None


def extract_lines(chunk: str) -> list[str]:
    raw_lines = [line.strip() for line in chunk.splitlines()]
    lines = []

    for line in raw_lines:
        if not line:
            continue
        if len(line) < 2:
            continue
        if line.lower().startswith("file:"):
            continue
        lines.append(line)

    return lines


def make_numbered_list(lines: list[str], limit: int = 6) -> str:
    cleaned = []
    seen = set()

    for line in lines:
        normalized = normalize_text(line)
        if normalized in seen:
            continue
        seen.add(normalized)
        cleaned.append(line)
        if len(cleaned) >= limit:
            break

    if not cleaned:
        return "1. No clear local steps were found."

    return "\n".join(f"{i + 1}. {line}" for i, line in enumerate(cleaned))


def build_local_fallback_answer(message: str, selected_chunks: list[dict]) -> str:
    query = normalize_text(message)
    all_lines = []

    for item in selected_chunks:
        all_lines.extend(extract_lines(item["chunk"]))

    if not all_lines:
        return "I found local knowledge, but there was not enough clean content to build a useful answer."

    if "checklist" in query:
        relevant = [
            line for line in all_lines
            if any(term in normalize_text(line) for term in ["conectar", "encender", "f12", "restore", "proceso", "reinici", "no tocar", "completar", "laptop"])
        ]
        if not relevant:
            relevant = all_lines[:6]

        return (
            "Gemini is not available right now, so this answer comes from local knowledge.\n\n"
            "Troubleshooting checklist before delivering a laptop:\n"
            f"{make_numbered_list(relevant, limit=7)}"
        )

    if "seans" in query:
        return (
            "Gemini is not available right now, so this answer comes from local knowledge.\n\n"
            "Suggested SEANS draft:\n"
            "S: Laptop image deployment and preparation.\n"
            "E: Device checked, image workflow identified, and reimaging path reviewed from local SOP.\n"
            "A: Connected USB, booted device, pressed F12, selected Restore image, and allowed the process to complete without interruption.\n"
            "N: Device left to finish preprovisioning and multiple restarts, then prepared for handover."
        )

    if "servicenow" in query or "work note" in query:
        return (
            "Gemini is not available right now, so this answer comes from local knowledge.\n\n"
            "Suggested ServiceNow work note:\n"
            "Reviewed local SOP and identified laptop request and reimaging guidance. Verified that modern laptop requests use the standard modern request type, while legacy workspace requests use local stock workflow. Relevant ServiceNow links are present in the local SOP."
        )

    if "laptop" in query and ("request" in query or "ask" in query):
        relevant = [
            line for line in all_lines
            if any(term in normalize_text(line) for term in ["xaas", "laptop", "legacy", "modern", "kerpen", "madrid", "stock"])
        ]
        if not relevant:
            relevant = all_lines[:6]

        return (
            "Gemini is not available right now, so this answer comes from local knowledge.\n\n"
            "Based on the SOP, laptop requests follow these paths:\n"
            f"{make_numbered_list(relevant, limit=6)}"
        )

    if "summary" in query or "summarize" in query or "procedure" in query:
        relevant = all_lines[:6]
        return (
            "Gemini is not available right now, so this answer comes from local knowledge.\n\n"
            "Simple summary:\n"
            f"{make_numbered_list(relevant, limit=6)}"
        )

    relevant = all_lines[:6]
    return (
        "Gemini is not available right now, so this answer comes from local knowledge.\n\n"
        "Best local match:\n"
        f"{make_numbered_list(relevant, limit=6)}"
    )


# --------------------------------------------------
# Routes
# --------------------------------------------------

@app.get("/")
def root():
    return {"status": "ok", "app": "Ask DB Q&A API", "model": MODEL_NAME}


@app.post("/chat")
def chat(payload: ChatRequest):
    message = payload.message.strip()
    logger.info("Incoming question: %s", message)

    if not message:
        return JSONResponse(
            status_code=400,
            content={
                "answer": "Message cannot be empty.",
                "source": "system",
                "error_type": "validation_error"
            }
        )

    local_answer = handle_local_question(message)
    if local_answer:
        logger.info("Answered locally")
        return {
            "answer": local_answer,
            "source": "local",
            "sources": []
        }

    selected_chunks, retrieved_sources = retrieve_relevant_knowledge(message, top_k=2)
    prompt = build_prompt(message, selected_chunks)

    try:
        logger.info("Sending request to Gemini using model: %s", MODEL_NAME)

        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=prompt,
        )

        answer = getattr(response, "text", None)

        if not answer:
            logger.warning("Gemini returned no text")
            return JSONResponse(
                status_code=502,
                content={
                    "answer": "The AI service returned an empty response.",
                    "source": "system",
                    "error_type": "empty_model_response",
                    "sources": retrieved_sources
                }
            )

        logger.info("Gemini response received successfully")

        return {
            "answer": answer.strip(),
            "source": "gemini",
            "sources": retrieved_sources
        }

    except genai_errors.ClientError as e:
        error_text = str(e)
        logger.error("Gemini ClientError: %s", error_text)

        if "404" in error_text or "NOT_FOUND" in error_text:
            fallback_answer = build_local_fallback_answer(message, selected_chunks)
            return JSONResponse(
                status_code=404,
                content={
                    "answer": (
                        f"The configured Gemini model '{MODEL_NAME}' was not found or is not supported for generateContent.\n\n"
                        + fallback_answer
                    ),
                    "source": "local_knowledge",
                    "error_type": "model_not_found",
                    "sources": retrieved_sources
                }
            )

        if "429" in error_text or "RESOURCE_EXHAUSTED" in error_text:
            retry_delay = extract_retry_delay(error_text)
            fallback_answer = build_local_fallback_answer(message, selected_chunks)

            content = {
                "answer": fallback_answer,
                "source": "local_knowledge",
                "error_type": "quota_exhausted",
                "sources": retrieved_sources
            }

            if retry_delay:
                content["retry_after"] = retry_delay

            return JSONResponse(
                status_code=429,
                content=content
            )

        return JSONResponse(
            status_code=400,
            content={
                "answer": "The AI service rejected the request.",
                "source": "system",
                "error_type": "client_error",
                "details": error_text,
                "sources": retrieved_sources
            }
        )

    except genai_errors.ServerError as e:
        error_text = str(e)
        logger.error("Gemini ServerError: %s", error_text)

        fallback_answer = build_local_fallback_answer(message, selected_chunks)

        return JSONResponse(
            status_code=503,
            content={
                "answer": fallback_answer,
                "source": "local_knowledge",
                "error_type": "model_unavailable",
                "sources": retrieved_sources
            }
        )

    except Exception as e:
        logger.exception("Unexpected internal error")
        return JSONResponse(
            status_code=500,
            content={
                "answer": "An internal error occurred while processing the request.",
                "source": "system",
                "error_type": "internal_error",
                "details": str(e),
                "sources": retrieved_sources
            }
        )