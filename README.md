# 🩺📚 Medical PDF → Structured EPUB → Myanmar Translator (v3)

A fast, medical-friendly web application that converts complex **Medical PDF textbooks** into **structured EPUB** files and translates them into **natural, accurate Myanmar** while preserving medical terminology, tables, figures, and formatting.

---

## ✨ What This Software Does (v3)

Add a PDF, EPUB, MOBI or AZW3 → get a structured EPUB → translated into Myanmar (or 7 other languages).

- **Paragraph-precise engine** (`backend/engine.py`): every innermost text block (`<p>`, `<div>`, list items, headings,
  captions) is translated in small JSON batches, 6 batches at a time across the whole book.
- **Checked paragraph by paragraph**: each translation must keep its exact tags and attributes, and every number
  (doses, ranges, years — Burmese digits count) must survive. A damaged paragraph is retried alone, then kept in
  English; nothing breaks the page. Problems are listed in the 📊 Quality check.
- **Book memory**: before translating, the book's key terms are translated once and used identically in every
  chapter. Your own glossary (`term = translation`) always wins.
- **Study edition**: optional English + Myanmar EPUB, each paragraph followed by its translation, for teaching.
- **Pause, resume, never pay twice**: finished paragraphs are saved; pause, quit or crash and it carries on.
- **Library**: translated books stay listed after restarts, with download, quality check, chapter editor,
  figure cropper (for PDF books) and selective proofread.
- **Engines**: Google Gemini (e.g. `gemini-3.8-flash`), any OpenAI-compatible service such as OpenRouter,
  or offline Tencent Hy-MT3 through Ollama.
- Tables, References and Index stay in English by default; the reader's chapter list (TOC) is translated.

## 🛠️ Tech Stack

- **Backend**: Python, FastAPI, Uvicorn
- **PDF / EPUB Processing**: Calibre (`ebook-convert`), PyMuPDF (`fitz`), `ebooklib`, `beautifulsoup4`, `lxml`
- **AI / LLM**: Google GenAI SDK (`google-genai`), OpenAI-compatible REST APIs
- **Frontend**: Vanilla HTML/CSS/JS with `localStorage` settings persistence

---

## 🚀 Quick Start

```bash
# 1. Create and activate virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the web server
uvicorn backend.main:app --reload --port 8000
```

Then open **http://127.0.0.1:8000** in your browser.

---

## 🙏 Acknowledgements

Special thanks to everyone whose work made this project possible:

- **🇲🇲 Saturngod (`Sagar`)** — For the inspiring architecture and vision behind the `Sagar` EPUB translator app.
- **🐍 Python & PyMuPDF (`fitz`)** — Special tribute for powering **v1.01**: world-standard PDF table extraction, clustered 180 DPI Figure-Region Snapshots, running header/footer filtering, and clean line-by-line reference preservation.
- **🤖 Google Gemini & OpenRouter** — For fast, high-quality medical translation capabilities.
- **🧰 FastAPI & ebooklib** — For the clean Python web and EPUB tooling ecosystem.
