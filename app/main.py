import os
import re
import logging
from datetime import datetime
from pathlib import Path
from typing import Optional

import pandas as pd
import requests
from docx import Document
from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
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

MODEL_NAME = os.getenv("OLLAMA_MODEL", "qwen2.5:7b")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_URL = os.getenv("OLLAMA_URL", f"{OLLAMA_BASE_URL.rstrip('/')}/api/generate")

DEFAULT_TEMPERATURE = float(os.getenv("OLLAMA_TEMPERATURE", "0.10"))
DEFAULT_NUM_PREDICT = int(os.getenv("OLLAMA_NUM_PREDICT", "280"))
DEFAULT_TOP_K = int(os.getenv("RAG_TOP_K", "6"))
DEFAULT_CHUNK_SIZE = int(os.getenv("RAG_CHUNK_SIZE", "850"))
DEFAULT_CHUNK_OVERLAP = int(os.getenv("RAG_CHUNK_OVERLAP", "140"))
DEFAULT_MAX_CONTEXT_CHARS = int(os.getenv("RAG_MAX_CONTEXT_CHARS", "4500"))

ENABLE_QUERY_EXPANSION = os.getenv("ENABLE_QUERY_EXPANSION", "true").lower() == "true"
ENABLE_KEYWORD_BOOST = os.getenv("ENABLE_KEYWORD_BOOST", "true").lower() == "true"
ENABLE_TITLE_BOOST = os.getenv("ENABLE_TITLE_BOOST", "true").lower() == "true"

app = FastAPI(title="Ask DB Q&A API")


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
# Text helpers
# --------------------------------------------------

def normalize_text(text: str) -> str:
    text = text or ""
    text = text.replace("\u00a0", " ")
    text = text.replace("’", "'").replace("“", '"').replace("”", '"')
    text = re.sub(r"\s+", " ", text.strip().lower())
    return text


def clean_text_block(text: str) -> str:
    text = text or ""
    text = text.replace("\r", "\n")
    text = re.sub(r"\t+", " ", text)
    text = re.sub(r"[ ]{2,}", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def simple_tokenize(text: str) -> list[str]:
    return re.findall(r"[a-zA-Z0-9_./:-]+", normalize_text(text))


def is_heading_line(line: str) -> bool:
    line = line.strip()
    if not line:
        return False
    if len(line) > 120:
        return False

    alpha_count = sum(1 for c in line if c.isalpha())
    upper_count = sum(1 for c in line if c.isupper())
    ends_with_colon = line.endswith(":")
    numbered_heading = bool(re.match(r"^\d+(\.\d+)*[\)\.]?\s+\S+", line))
    title_like = line == line.title() and len(line.split()) <= 10
    mostly_upper = alpha_count > 0 and upper_count >= max(3, int(alpha_count * 0.7))

    return ends_with_colon or numbered_heading or title_like or mostly_upper


def line_looks_like_step(line: str) -> bool:
    line = line.strip()
    if not line:
        return False
    return bool(
        re.match(r"^(\d+[\.\)]|step\s+\d+|[-*•])\s+", line, flags=re.IGNORECASE)
    )


def detect_language(text: str) -> str:
    q = normalize_text(text)
    spanish_markers = [
        "que ", "qué ", "como ", "cómo ", "para ", "hacer ", "ayuda", "entregar",
        "equipo", "usuario", "solicitud", "nota", "pasos", "procedimiento"
    ]
    english_markers = [
        "what ", "how ", "please ", "delivery", "request", "procedure",
        "steps", "user", "ticket", "asset", "laptop"
    ]

    es_score = sum(1 for marker in spanish_markers if marker in q)
    en_score = sum(1 for marker in english_markers if marker in q)

    return "es" if es_score >= en_score else "en"


# --------------------------------------------------
# Query classification
# --------------------------------------------------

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


def query_is_about_seans(query: str) -> bool:
    q = normalize_text(query)

    seans_terms = [
        "seans",
        "make a seans",
        "do a seans",
        "create seans",
        "hacer un seans",
        "armar un seans",
        "completar seans",
        "fill seans",
    ]

    return any(term in q for term in seans_terms)


def query_is_about_servicenow_note(query: str) -> bool:
    q = normalize_text(query)

    note_terms = [
        "servicenow",
        "service now",
        "work note",
        "work notes",
        "paste in servicenow",
        "ticket note",
        "task note",
    ]

    return any(term in q for term in note_terms)


def query_is_procedural(query: str) -> bool:
    q = normalize_text(query)
    terms = [
        "procedure", "process", "steps", "step", "how to",
        "procedimiento", "proceso", "pasos", "como", "cómo",
        "checklist", "instruction", "instructions", "sop"
    ]
    return any(term in q for term in terms)


# --------------------------------------------------
# File readers
# --------------------------------------------------

def read_txt_like_file(file_path: Path) -> str:
    return file_path.read_text(encoding="utf-8", errors="ignore")


def read_docx_file(file_path: Path) -> str:
    doc = Document(file_path)
    parts = []

    for paragraph in doc.paragraphs:
        text = clean_text_block(paragraph.text)
        if text:
            parts.append(text)

    for table_index, table in enumerate(doc.tables, start=1):
        parts.append(f"TABLE {table_index}")
        for row in table.rows:
            row_values = []
            for cell in row.cells:
                cell_text = clean_text_block(cell.text)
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
        df = df.astype(str)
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

        page_text = clean_text_block(page_text)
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


# --------------------------------------------------
# Query expansion and ranking helpers
# --------------------------------------------------

STOPWORDS = {
    "the", "and", "for", "with", "this", "that", "from", "have", "your", "you",
    "are", "was", "were", "into", "about", "need", "want", "does", "done",
    "para", "como", "cómo", "con", "por", "una", "uno", "que", "qué", "del",
    "las", "los", "de", "la", "el", "un", "una", "en", "y", "o", "to", "of",
    "it", "is", "be", "on", "or", "a", "an"
}


def extract_keywords(text: str) -> list[str]:
    words = simple_tokenize(text)
    keywords = []
    seen = set()

    for word in words:
        if len(word) < 3:
            continue
        if word in STOPWORDS:
            continue
        if word not in seen:
            seen.add(word)
            keywords.append(word)

    return keywords


def expand_query_terms(query: str) -> list[str]:
    q = normalize_text(query)
    terms = set(extract_keywords(q))

    if not ENABLE_QUERY_EXPANSION:
        return list(terms)

    synonym_map = {
        "ups": ["ups", "uninterruptible", "power", "battery", "backup", "apc", "shutdown"],
        "battery": ["battery", "backup", "power"],
        "laptop": ["laptop", "notebook", "computer", "device"],
        "desktop": ["desktop", "workstation", "computer", "device"],
        "computer": ["computer", "device", "laptop", "desktop"],
        "servicenow": ["servicenow", "service", "ticket", "ritm", "task", "request"],
        "seans": ["seans", "delivery", "handover", "asset", "handoff"],
        "delivery": ["delivery", "deliver", "delivered", "handover", "issued"],
        "move": ["move", "relocate", "transfer"],
        "asset": ["asset", "serial", "hostname", "device"],
        "procedure": ["procedure", "process", "steps", "instruction", "instructions", "sop"],
        "checklist": ["checklist", "steps", "procedure", "verify", "validation"],
        "printer": ["printer", "print", "queue"],
        "network": ["network", "lan", "wifi", "ethernet", "connectivity"],
    }

    for key, values in synonym_map.items():
        if key in q:
            terms.update(values)

    if "uninterruptible power supply" in q:
        terms.add("ups")

    if "power backup" in q or "battery backup" in q:
        terms.add("ups")

    return list(terms)


def min_window_term_hits(text: str, terms: list[str], window_size: int = 220) -> int:
    if not text or not terms:
        return 0

    best = 0
    for start in range(0, max(1, len(text) - window_size + 1), max(50, window_size // 3)):
        window = text[start:start + window_size]
        hits = sum(1 for term in terms if term in window)
        if hits > best:
            best = hits
    return best


# --------------------------------------------------
# Chunking
# --------------------------------------------------

def split_into_structured_chunks(
    text: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP
) -> list[dict]:
    if not text:
        return []

    text = clean_text_block(text)
    lines = [line.strip() for line in text.splitlines()]
    chunks = []

    current_section = "General"
    buffer = []

    def flush_buffer():
        nonlocal buffer, current_section, chunks

        if not buffer:
            return

        section_text = "\n".join(buffer).strip()
        if not section_text:
            buffer = []
            return

        section_chunks = split_large_text_with_overlap(section_text, chunk_size=chunk_size, overlap=overlap)
        for idx, part in enumerate(section_chunks, start=1):
            chunks.append(
                {
                    "section": current_section,
                    "chunk": part,
                    "chunk_index_in_section": idx,
                    "has_steps": any(line_looks_like_step(line) for line in part.splitlines()),
                }
            )

        buffer = []

    for line in lines:
        if not line:
            if buffer:
                buffer.append("")
            continue

        if is_heading_line(line):
            flush_buffer()
            current_section = line
            continue

        buffer.append(line)

    flush_buffer()

    if not chunks:
        raw_chunks = split_large_text_with_overlap(text, chunk_size=chunk_size, overlap=overlap)
        for idx, part in enumerate(raw_chunks, start=1):
            chunks.append(
                {
                    "section": "General",
                    "chunk": part,
                    "chunk_index_in_section": idx,
                    "has_steps": any(line_looks_like_step(line) for line in part.splitlines()),
                }
            )

    return chunks


def split_large_text_with_overlap(text: str, chunk_size: int, overlap: int) -> list[str]:
    if len(text) <= chunk_size:
        return [text.strip()] if text.strip() else []

    chunks = []
    start = 0
    text_length = len(text)

    while start < text_length:
        end = min(start + chunk_size, text_length)

        if end < text_length:
            split_pos = text.rfind("\n", start, end)
            if split_pos == -1 or split_pos <= start + int(chunk_size * 0.5):
                split_pos = text.rfind(". ", start, end)
            if split_pos != -1 and split_pos > start + int(chunk_size * 0.5):
                end = split_pos + 1

        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)

        if end >= text_length:
            break

        start = max(end - overlap, 0)

    return chunks


# --------------------------------------------------
# Knowledge loading
# --------------------------------------------------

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

        filename = file_path.name
        suffix = file_path.suffix.lower()
        path_str = str(file_path)

        structured_chunks = split_into_structured_chunks(content)

        documents.append(
            {
                "filename": filename,
                "path": path_str,
                "content": content,
                "suffix": suffix,
                "chunks": structured_chunks,
                "keywords": extract_keywords(f"{filename}\n{content[:3000]}")
            }
        )

    logger.info("Loaded %s knowledge documents, include_pdf=%s", len(documents), include_pdf)
    return documents


# --------------------------------------------------
# Scoring
# --------------------------------------------------

def score_chunk(
    query: str,
    chunk_item: dict,
    filename: str,
    path: str = "",
    suffix: str = "",
    doc_keywords: Optional[list[str]] = None
) -> int:
    chunk_text = chunk_item["chunk"]
    section = chunk_item.get("section", "General")
    has_steps = chunk_item.get("has_steps", False)

    query_terms = expand_query_terms(query)
    query_normalized = normalize_text(query)
    chunk_normalized = normalize_text(chunk_text)
    section_normalized = normalize_text(section)
    filename_normalized = normalize_text(filename)
    path_normalized = normalize_text(path)
    doc_keywords = doc_keywords or []

    score = 0

    for term in query_terms:
        if len(term) < 3:
            continue

        chunk_hits = chunk_normalized.count(term)
        section_hits = section_normalized.count(term)
        filename_hits = filename_normalized.count(term)
        path_hits = path_normalized.count(term)

        score += chunk_hits * 4
        if ENABLE_TITLE_BOOST:
            score += section_hits * 9
            score += filename_hits * 8
        else:
            score += section_hits * 4
            score += filename_hits * 4

        score += path_hits * 2

    if query_normalized and query_normalized in chunk_normalized:
        score += 18

    if query_normalized and query_normalized in section_normalized:
        score += 20

    matched_doc_keywords = sum(1 for term in query_terms if term in doc_keywords)
    score += matched_doc_keywords * 2

    proximity_hits = min_window_term_hits(chunk_normalized, query_terms, window_size=240)
    score += proximity_hits * 5

    if query_is_procedural(query):
        if has_steps:
            score += 15
        if any(term in chunk_normalized for term in ["procedure", "steps", "step", "process", "instruction", "instructions", "sop"]):
            score += 12
        if any(line_looks_like_step(line) for line in chunk_text.splitlines()):
            score += 8

    if ENABLE_KEYWORD_BOOST:
        high_value_terms = {
            "seans": 14,
            "servicenow": 12,
            "service": 4,
            "delivery": 10,
            "delivered": 10,
            "deliver": 10,
            "laptop": 8,
            "desktop": 7,
            "legacy": 7,
            "modern": 7,
            "asset": 7,
            "serial": 7,
            "hostname": 7,
            "new joiner": 10,
            "request item": 8,
            "task number": 8,
            "special instructions": 10,
            "user": 5,
            "location": 5,
            "ups": 16,
            "battery": 8,
            "shutdown": 8,
        }

        for term, bonus in high_value_terms.items():
            if term in query_normalized and term in chunk_normalized:
                score += bonus

    if query_is_about_seans(query):
        if any(term in chunk_normalized for term in ["seans", "delivery", "deliver", "asset", "serial", "hostname", "user", "location"]):
            score += 20

    if query_is_about_servicenow_note(query):
        if any(term in chunk_normalized for term in ["task", "request", "ritm", "ticket", "servicenow"]):
            score += 15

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
        score -= 40

    if is_plan_doc and plan_query:
        score += 25

    return score


def dedupe_similar_chunks(scored_items: list[dict], max_items: int = 4) -> list[dict]:
    selected = []
    seen_signatures = set()

    for item in scored_items:
        signature = normalize_text(item["chunk"])[:260]
        if signature in seen_signatures:
            continue

        seen_signatures.add(signature)
        selected.append(item)

        if len(selected) >= max_items:
            break

    return selected


def trim_selected_chunks(selected: list[dict], max_context_chars: int = DEFAULT_MAX_CONTEXT_CHARS) -> list[dict]:
    trimmed = []
    total = 0

    for item in selected:
        block_len = len(item["chunk"]) + len(item.get("section", "")) + len(item["filename"]) + 50
        if total + block_len > max_context_chars and trimmed:
            break

        trimmed.append(item)
        total += block_len

    return trimmed


def retrieve_relevant_knowledge(query: str, top_k: int = DEFAULT_TOP_K) -> tuple[list[dict], list[str]]:
    include_pdf = query_is_about_plans(query)
    docs = load_knowledge_files(include_pdf=include_pdf)

    if not docs:
        return [], []

    scored_items = []

    for doc in docs:
        for chunk_item in doc["chunks"]:
            score = score_chunk(
                query=query,
                chunk_item=chunk_item,
                filename=doc["filename"],
                path=doc["path"],
                suffix=doc.get("suffix", ""),
                doc_keywords=doc.get("keywords", [])
            )

            if score > 0:
                scored_items.append(
                    {
                        "score": score,
                        "filename": doc["filename"],
                        "path": doc["path"],
                        "suffix": doc.get("suffix", ""),
                        "section": chunk_item.get("section", "General"),
                        "chunk": chunk_item["chunk"],
                        "has_steps": chunk_item.get("has_steps", False),
                    }
                )

    scored_items.sort(key=lambda x: x["score"], reverse=True)
    selected = dedupe_similar_chunks(scored_items, max_items=top_k)
    selected = trim_selected_chunks(selected, max_context_chars=DEFAULT_MAX_CONTEXT_CHARS)

    if not selected and docs:
        fallback_docs = [d for d in docs if d.get("suffix") != ".pdf"] or docs[:]
        fallback_doc = fallback_docs[0]
        fallback_chunk = fallback_doc["chunks"][0]["chunk"] if fallback_doc["chunks"] else fallback_doc["content"][:1500]
        fallback_section = fallback_doc["chunks"][0]["section"] if fallback_doc["chunks"] else "General"

        selected = [
            {
                "score": 1,
                "filename": fallback_doc["filename"],
                "chunk": fallback_chunk,
                "path": fallback_doc["path"],
                "suffix": fallback_doc.get("suffix", ""),
                "section": fallback_section,
                "has_steps": False,
            }
        ]

    sources = []
    for item in selected:
        if item["filename"] not in sources:
            sources.append(item["filename"])

    logger.info(
        "Retrieved %s chunks from %s source files for query='%s'",
        len(selected),
        len(sources),
        query
    )

    return selected, sources


# --------------------------------------------------
# Local handling
# --------------------------------------------------

def handle_local_question(message: str) -> Optional[str]:
    msg = message.lower().strip()
    now = datetime.now()

    if "what time" in msg or "current time" in msg or "que hora" in msg or "qué hora" in msg or msg == "hora":
        return f"La hora actual del servidor es {now.strftime('%H:%M:%S')}."

    if "what date" in msg or "today's date" in msg or "todays date" in msg or "que fecha" in msg or "qué fecha" in msg or msg == "fecha":
        return f"La fecha actual del servidor es {now.strftime('%Y-%m-%d')}."

    if msg in {"hello", "hi", "hola"}:
        return "Hola. Soy Ask DB Q&A y estoy listo para ayudarte con procedimientos de DB, ServiceNow y SEANS."

    if "health" in msg or msg == "ping":
        return "La API está funcionando correctamente."

    return None


def detect_intent(user_message: str) -> str:
    if query_is_about_seans(user_message):
        return "seans"
    if query_is_about_servicenow_note(user_message):
        return "servicenow_note"
    return "general"


# --------------------------------------------------
# Prompt building
# --------------------------------------------------

def build_context_block(selected_chunks: list[dict]) -> str:
    if not selected_chunks:
        return "No relevant knowledge."

    parts = []
    for idx, item in enumerate(selected_chunks, start=1):
        section = item.get("section", "General")
        parts.append(
            f"[SOURCE {idx} | FILE: {item['filename']} | SECTION: {section}]\n{item['chunk']}"
        )

    return "\n\n".join(parts)


def build_prompt(user_message: str, selected_chunks: list[dict]) -> str:
    intent = detect_intent(user_message)
    knowledge_text = build_context_block(selected_chunks)
    language = detect_language(user_message)

    common_rules = """
You are an IT support assistant for Deutsche Bank operations.

GLOBAL RULES:
1. Use the provided knowledge first.
2. Use the user message details directly when they contain ticket or delivery data.
3. Do not say "based on the knowledge" or "according to the source".
4. Do not include explanations about your reasoning.
5. Do not include a Sources section.
6. Be concise, practical, and operational.
7. If a field is missing, infer only from the user message and provided knowledge.
8. Never leave required fields empty.
9. Respond in English if the user wrote in English. Respond in Spanish if the user wrote in Spanish.

DOCUMENT READING RULES:
10. Read all provided knowledge carefully before answering.
11. Treat the provided knowledge as extracted internal documents that may contain procedures, headings, tables, partial notes, and fragmented text.
12. Reconstruct the meaning from the provided text even if the formatting is imperfect.
13. If the user asks about a procedure, process, or steps, actively look for:
   - headings
   - numbered steps
   - action verbs
   - operational instructions
   - prerequisites
   - warnings
14. If relevant information is spread across multiple chunks, combine it into one coherent answer.
15. Do not reject the answer just because the wording is not identical to the user's question.
16. Recognize equivalent terms and operational synonyms, for example:
   - UPS = Uninterruptible Power Supply, battery backup, power backup
   - laptop = notebook, device, computer
   - delivery = handover, delivered, issued
17. If the documents contain partial but useful information, provide the best operational answer possible from that information.
18. Only say that information is not found if the retrieved text clearly does not contain enough relevant content.
19. Prefer extracting and organizing what is present in the documents over giving a generic answer.
20. When the user asks for steps, return the steps directly and clearly.
21. If the retrieved text contains actual procedural content, do not answer with a generic definition.
22. Prefer the chunk sections and document headings when inferring document meaning.
""".strip()

    seans_rules = """
TASK:
The user wants a SEANS entry.

SEANS FORMAT RULES:
- Return EXACTLY these five lines and nothing else:
S: ...
E: ...
A: ...
N: ...
S: ...

FIELD MEANING:
- First S = Situation or summary of the request
- E = Equipment or asset details
- A = Action performed
- N = Notes, user, location, ticket details, special instructions
- Final S = Final status or next state

MANDATORY RULES:
- Fill all five fields
- Never leave any field blank
- Do not add bullets
- Do not add markdown
- Use both S lines exactly as shown
- If the user says the computer was already delivered, then A must reflect delivery already completed
- Prefer concrete ticket details such as request, RITM, task number, user, location, hostname, serial, model, and special instructions when available
""".strip()

    servicenow_rules = """
TASK:
The user wants a short ServiceNow work note ready to paste.

RULES:
- Return only the work note text
- No title
- No bullets unless clearly useful
- Keep it concise
- Mention what was done, for whom, and current status
""".strip()

    general_rules_en = """
TASK:
Answer the user's question using the provided knowledge and user message.

RULES:
- Read the full provided knowledge before answering.
- Extract the operational meaning from the text, even if it comes from fragmented document chunks.
- If the user asks for a procedure, process, or steps, return the steps in a clear numbered list.
- If the user asks about a topic like UPS, identify any relevant operational content even if the exact wording is different.
- Combine related details across multiple chunks when needed.
- Do not give a generic or theoretical explanation if operational instructions are present.
- Do not say the information is missing unless the retrieved text is clearly insufficient.
- If the retrieved text contains only partial operational information, say that it is partial and still provide the useful parts.
- If the answer is procedural, prioritize actions, sequence, warnings, and outcomes.
- If no relevant operational information exists in the provided knowledge, answer exactly: Information not found
""".strip()

    general_rules_es = """
TASK:
Responde la pregunta del usuario usando el conocimiento proporcionado y el mensaje del usuario.

RULES:
- Lee todo el conocimiento proporcionado antes de responder.
- Extrae el significado operativo del texto, aunque venga de fragmentos imperfectos.
- Si el usuario pide un procedimiento, proceso o pasos, devuelve los pasos en una lista numerada clara.
- Si el usuario pregunta por un tema como UPS, identifica contenido operativo relevante aunque la redacción no sea idéntica.
- Combina detalles relacionados entre múltiples fragmentos cuando haga falta.
- No des una explicación genérica o teórica si hay instrucciones operativas presentes.
- No digas que falta información salvo que el texto recuperado sea claramente insuficiente.
- Si el texto recuperado tiene información operativa parcial, acláralo y aun así da las partes útiles.
- Si la respuesta es procedural, prioriza acciones, secuencia, advertencias y resultados.
- Si no existe información operativa relevante en el conocimiento proporcionado, responde exactamente: Información no encontrada
""".strip()

    if intent == "seans":
        task_rules = seans_rules
    elif intent == "servicenow_note":
        task_rules = servicenow_rules
    else:
        task_rules = general_rules_es if language == "es" else general_rules_en

    prompt = f"""
{common_rules}

{task_rules}

KNOWLEDGE:
{knowledge_text}

USER MESSAGE:
{user_message}

FINAL ANSWER:
""".strip()

    return prompt


# --------------------------------------------------
# Post-processing and fallbacks
# --------------------------------------------------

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
        return "1. No se encontraron pasos claros en el conocimiento local."

    return "\n".join(f"{i + 1}. {line}" for i, line in enumerate(cleaned))


def extract_ticket_details(message: str) -> dict:
    text = message

    patterns = {
        "request": r"(REQ\d+)",
        "ritm": r"(RITM\d+)",
        "task": r"(TASK\d+)",
        "hostname": r"(?:HOSTNAME|Hostname)\s*:\s*([^\n]+)",
        "serial": r"(?:Serial\s*(?:nº|no|number)?|Serial)\s*:\s*([^\n]+)",
        "user": r"(?:User)\s*:\s*([^\n]+)",
        "location": r"(?:Location|Address)\s*:\s*([^\n]+)",
        "special_instructions": r"(?:Special Instructions)\s*:\s*([^\n]+(?:\n(?![A-Z][a-z]+:).+)*)",
    }

    extracted = {}
    for key, pattern in patterns.items():
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            extracted[key] = clean_text_block(match.group(1))

    return extracted


def build_seans_fallback_from_message(message: str) -> str:
    details = extract_ticket_details(message)

    request = details.get("request", "")
    ritm = details.get("ritm", "")
    task = details.get("task", "")
    hostname = details.get("hostname", "")
    serial = details.get("serial", "")
    user = details.get("user", "")
    location = details.get("location", "")
    special = details.get("special_instructions", "")

    equipment_parts = []
    if hostname:
        equipment_parts.append(f"Hostname {hostname}")
    if serial:
        equipment_parts.append(f"Serial {serial}")
    if not equipment_parts:
        equipment_parts.append("Computer equipment prepared and handled")

    note_parts = []
    if user:
        note_parts.append(f"User {user}")
    if location:
        note_parts.append(f"Location {location}")
    if request:
        note_parts.append(f"Request {request}")
    if ritm:
        note_parts.append(f"RITM {ritm}")
    if task:
        note_parts.append(f"Task {task}")
    if special:
        note_parts.append(f"Special instructions: {special}")

    summary_target = user if user else "the user"

    return (
        f"S: New IT equipment request completed for {summary_target}\n"
        f"E: {', '.join(equipment_parts)}\n"
        f"A: Computer delivered to the user\n"
        f"N: {' , '.join(note_parts) if note_parts else 'Delivery completed'}\n"
        f"S: Delivered"
    )


def ensure_seans_format(answer: str, original_message: str) -> str:
    answer = answer.strip()
    lines = [line.strip() for line in answer.splitlines() if line.strip()]

    extracted = []
    for line in lines:
        if re.match(r"^[SEAN]\s*:", line, flags=re.IGNORECASE):
            label, value = line.split(":", 1)
            label = label.strip().upper()
            value = clean_text_block(value)
            extracted.append((label, value))

    s_values = [value for label, value in extracted if label == "S"]
    e_values = [value for label, value in extracted if label == "E"]
    a_values = [value for label, value in extracted if label == "A"]
    n_values = [value for label, value in extracted if label == "N"]

    fallback = build_seans_fallback_from_message(original_message)
    fallback_map = {}
    fallback_lines = [line.strip() for line in fallback.splitlines() if line.strip()]
    fallback_s_values = []

    for line in fallback_lines:
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        key = key.strip().upper()
        value = value.strip()
        if key == "S":
            fallback_s_values.append(value)
        else:
            fallback_map[key] = value

    first_s = s_values[0] if len(s_values) >= 1 and s_values[0] else (fallback_s_values[0] if fallback_s_values else "Completed request")
    e_value = e_values[0] if e_values and e_values[0] else fallback_map.get("E", "Equipment handled")
    a_value = a_values[0] if a_values and a_values[0] else fallback_map.get("A", "Action completed")
    n_value = n_values[0] if n_values and n_values[0] else fallback_map.get("N", "Task completed")
    final_s = s_values[1] if len(s_values) >= 2 and s_values[1] else (fallback_s_values[1] if len(fallback_s_values) >= 2 else "Delivered")

    return "\n".join([
        f"S: {first_s}",
        f"E: {e_value}",
        f"A: {a_value}",
        f"N: {n_value}",
        f"S: {final_s}",
    ])


def sanitize_model_answer(answer: str, user_message: str) -> str:
    answer = answer.strip()

    answer = re.sub(r"(?im)^sources\s*:.*$", "", answer).strip()
    answer = re.sub(r"(?im)^knowledge\s*:.*$", "", answer).strip()
    answer = re.sub(r"(?im)^final answer\s*:.*$", "", answer).strip()

    if query_is_about_seans(user_message):
        answer = ensure_seans_format(answer, user_message)

    return answer.strip()


def build_local_fallback_answer(message: str, selected_chunks: list[dict]) -> str:
    query = normalize_text(message)
    all_lines = []

    for item in selected_chunks:
        all_lines.extend(extract_lines(item["chunk"]))

    if query_is_about_seans(message):
        return build_seans_fallback_from_message(message)

    if not all_lines:
        return "Encontré conocimiento local, pero no había suficiente contenido limpio para construir una respuesta útil."

    if "checklist" in query:
        relevant = [
            line for line in all_lines
            if any(term in normalize_text(line) for term in ["conectar", "encender", "f12", "restore", "proceso", "reinici", "no tocar", "completar", "laptop"])
        ]
        if not relevant:
            relevant = all_lines[:6]

        return (
            "El modelo local no está disponible en este momento. Esta respuesta sale del conocimiento local.\n\n"
            "Checklist antes de entregar un laptop:\n"
            f"{make_numbered_list(relevant, limit=7)}"
        )

    if "servicenow" in query or "work note" in query:
        return (
            "El modelo local no está disponible en este momento. Esta respuesta sale del conocimiento local.\n\n"
            "Prepared and delivered the computer to the user. Request reviewed and task completed. Delivery completed successfully."
        )

    if "laptop" in query and ("request" in query or "ask" in query):
        relevant = [
            line for line in all_lines
            if any(term in normalize_text(line) for term in ["xaas", "laptop", "legacy", "modern", "kerpen", "madrid", "stock"])
        ]
        if not relevant:
            relevant = all_lines[:6]

        return (
            "El modelo local no está disponible en este momento. Esta respuesta sale del conocimiento local.\n\n"
            "Según el SOP, los pedidos de laptop siguen estos caminos:\n"
            f"{make_numbered_list(relevant, limit=6)}"
        )

    if "summary" in query or "summarize" in query or "procedure" in query or "procedimiento" in query:
        relevant = all_lines[:6]
        return (
            "El modelo local no está disponible en este momento. Esta respuesta sale del conocimiento local.\n\n"
            "Resumen simple:\n"
            f"{make_numbered_list(relevant, limit=6)}"
        )

    relevant = all_lines[:6]
    return (
        "El modelo local no está disponible en este momento. Esta respuesta sale del conocimiento local.\n\n"
        "Mejor coincidencia local:\n"
        f"{make_numbered_list(relevant, limit=6)}"
    )


# --------------------------------------------------
# Ollama
# --------------------------------------------------

def ask_ollama(prompt: str) -> str:
    start_time = datetime.now()
    logger.info("Sending prompt to Ollama, prompt_chars=%s", len(prompt))

    response = requests.post(
        OLLAMA_URL,
        json={
            "model": MODEL_NAME,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": DEFAULT_TEMPERATURE,
                "top_p": 0.85,
                "top_k": 20,
                "repeat_penalty": 1.10,
                "num_predict": DEFAULT_NUM_PREDICT,
                "num_ctx": 2048
            }
        },
        timeout=240
    )

    response.raise_for_status()
    data = response.json()

    elapsed = (datetime.now() - start_time).total_seconds()
    logger.info("Ollama responded in %.2f seconds", elapsed)

    return data.get("response", "").strip()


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

    selected_chunks, retrieved_sources = retrieve_relevant_knowledge(message, top_k=DEFAULT_TOP_K)
    prompt = build_prompt(message, selected_chunks)

    try:
        logger.info("Sending request to Ollama using model: %s", MODEL_NAME)
        answer = ask_ollama(prompt)
        answer = sanitize_model_answer(answer, message)

        if not answer:
            logger.warning("Ollama returned no text")
            fallback_answer = build_local_fallback_answer(message, selected_chunks)
            return JSONResponse(
                status_code=502,
                content={
                    "answer": fallback_answer,
                    "source": "local_knowledge",
                    "error_type": "empty_model_response",
                    "sources": retrieved_sources
                }
            )

        logger.info("Ollama response received successfully")

        return {
            "answer": answer,
            "source": "ollama",
            "sources": retrieved_sources
        }

    except requests.exceptions.ConnectionError:
        logger.exception("Could not connect to Ollama")
        fallback_answer = build_local_fallback_answer(message, selected_chunks)
        return JSONResponse(
            status_code=503,
            content={
                "answer": fallback_answer,
                "source": "local_knowledge",
                "error_type": "ollama_connection_error",
                "sources": retrieved_sources
            }
        )

    except requests.exceptions.Timeout:
        logger.exception("Ollama request timed out")
        fallback_answer = build_local_fallback_answer(message, selected_chunks)
        return JSONResponse(
            status_code=504,
            content={
                "answer": fallback_answer,
                "source": "local_knowledge",
                "error_type": "ollama_timeout",
                "sources": retrieved_sources
            }
        )

    except requests.exceptions.HTTPError as e:
        logger.exception("Ollama HTTP error")
        fallback_answer = build_local_fallback_answer(message, selected_chunks)
        return JSONResponse(
            status_code=502,
            content={
                "answer": fallback_answer,
                "source": "local_knowledge",
                "error_type": "ollama_http_error",
                "details": str(e),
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