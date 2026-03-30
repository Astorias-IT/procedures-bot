# Procedures Bot (Ask DB Q&A)

## Overview

Procedures Bot is a FastAPI-based internal assistant that answers IT operational questions using company knowledge. It applies a lightweight RAG approach: reads local documents, retrieves the most relevant content, and generates structured answers (SEANS).

---

## Purpose

* Centralize IT procedures
* Provide fast, consistent answers
* Standardize ServiceNow work notes (SEANS)
* Reduce hallucinations by prioritizing real docs

---

## Key Features

* Multi-format knowledge: `.docx`, `.xlsx`, `.txt`, `.md`, `.csv`, `.log` (PDF optional)
* Heuristic retrieval (keywords, filenames, headings, synonyms)
* Strict **SEANS** output:

```
S: Situation
E: Equipment/Context
A: Actions
N: Notes
S: Status
```

* Works with **local LLM (Ollama)** or **paid API (OpenRouter, etc.)**

---

## Project Structure

```
procedures-bot/
├── app/
│   ├── main.py
│   ├── services/
│   └── core/
├── knowledge/   # main data source
├── requirements.txt
└── README.md
```

---

## Installation

### 1. Clone

```
git clone https://github.com/Astorias-IT/procedures-bot
cd procedures-bot
```

### 2. Virtual Environment

```
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies

```
pip install -r requirements.txt
```

### 4. Run Backend

```
uvicorn app.main:app --reload
```

API available at:

```
http://localhost:8000
```

---

## Model Options

### Option 1, Local (Ollama)

Install Ollama and pull a model:

```
ollama pull qwen2.5:7b
```

Pros:

* Free
* Private

Cons:

* Slower
* Depends on hardware

---

### Option 2, Paid API (Recommended for performance)

Use providers like OpenRouter.

Set your API key (example):

```
export OPENROUTER_API_KEY="your_key_here"
```

Pros:

* Faster
* Better reasoning

Cons:

* Cost

---

## How It Works

1. Query → `/chat`
2. Scan `/knowledge`
3. Chunk + score content
4. Select best matches
5. Inject into prompt
6. LLM generates SEANS output

---

## Knowledge Management (Critical)

All intelligence comes from:

```
/knowledge
```

### Add

* Drop files into folders
* Use clear names (`laptop_imaging_autopilot.docx`)

### Edit

* Update file directly

### Remove

* Delete file

### Best Practices

* Use step-by-step instructions
* Include real commands
* Avoid vague descriptions

---

## Summary

This is not a generic chatbot.

It is a controlled IT assistant where:

* Knowledge quality = output quality
* Structure is enforced (SEANS)
* Behavior is predictable

The real power is in the `/knowledge` folder.
