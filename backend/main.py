"""
FastAPI backend for the Medical PDF -> Structured EPUB -> Myanmar Translator.
"""

import json
import os
import shutil
import threading
import time
import uuid
from typing import Any, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles

from backend.epub_translator import fix_epub_xhtml
from backend.pdf_to_epub import convert_pdf_to_epub
from backend import engine, hymt

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# The Mac app keeps books in ~/Library/Application Support/Medical EPUB Translator (MTE_WORK_DIR);
# running from the project folder keeps them in workspace_files.
WORK_DIR = os.environ.get("MTE_WORK_DIR") or os.path.join(BASE_DIR, "workspace_files")
APP_VERSION = "3.0.0"
STATIC_DIR = os.path.join(BASE_DIR, "static")

os.makedirs(WORK_DIR, exist_ok=True)
os.makedirs(STATIC_DIR, exist_ok=True)

app = FastAPI(title="Medical PDF/EPUB Myanmar Translator")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

# In-memory job tracker
jobs: dict[str, dict[str, Any]] = {}


@app.get("/api/health")
def api_health():
    return {"app": "medical-epub-translator", "version": APP_VERSION, "code": BASE_DIR}


@app.get("/", response_class=HTMLResponse)
def index():
    index_path = os.path.join(STATIC_DIR, "index.html")
    with open(index_path, "r", encoding="utf-8") as f:
        return HTMLResponse(content=f.read())


@app.post("/api/pdf-to-epub")
async def api_pdf_to_epub(
    file: UploadFile = File(...),
    title: str = Form(""),
    author: str = Form(""),
    pages_per_chapter: int = Form(15),
    engine: str = Form("pymupdf"),
):
    if not file.filename or not (
        file.filename.lower().endswith(".pdf")
        or file.filename.lower().endswith(".azw3")
        or file.filename.lower().endswith(".mobi")
        or file.filename.lower().endswith(".epub")
    ):
        raise HTTPException(status_code=400, detail="Please upload a valid .pdf, .azw3, .mobi, or .epub file.")

    job_id = str(uuid.uuid4())[:8]
    job_dir = os.path.join(WORK_DIR, job_id)
    os.makedirs(job_dir, exist_ok=True)

    pdf_path = os.path.join(job_dir, file.filename)
    base_name = os.path.splitext(file.filename)[0]
    is_epub_to_pdf = file.filename.lower().endswith(".epub")
    out_ext = ".pdf" if is_epub_to_pdf else ".epub"
    epub_filename = f"{base_name}_converted{out_ext}" if is_epub_to_pdf else f"{base_name}_structured.epub"
    epub_path = os.path.join(job_dir, epub_filename)

    with open(pdf_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    jobs[job_id] = {
        "status": "running",
        "step": "pdf_to_epub",
        "current": 0,
        "total": 1,
        "message": "Starting PDF to EPUB conversion...",
        "output_file": epub_filename,
        "output_path": epub_path,
        "source_pdf_path": pdf_path,
        "error": None,
    }

    def _run():
        try:
            def _cb(cur: int, tot: int, msg: str):
                jobs[job_id]["current"] = cur
                jobs[job_id]["total"] = tot
                jobs[job_id]["message"] = msg

            if pdf_path.lower().endswith(".azw3") or pdf_path.lower().endswith(".mobi") or pdf_path.lower().endswith(".epub"):
                import subprocess
                ebook_bin = shutil.which("ebook-convert") or "/Applications/calibre.app/Contents/MacOS/ebook-convert"
                if not os.path.exists(ebook_bin):
                    raise RuntimeError("Calibre ebook-convert not found for conversion.")
                label = "EPUB to PDF" if pdf_path.lower().endswith(".epub") else ("MOBI to EPUB" if pdf_path.lower().endswith(".mobi") else "AZW3 to EPUB")
                _cb(1, 2, f"Converting {label}...")
                subprocess.run([ebook_bin, pdf_path, epub_path], check=True, timeout=180)
                _cb(2, 2, f"{label} conversion complete!")
            else:
                convert_pdf_to_epub(
                    pdf_path=pdf_path,
                    output_epub_path=epub_path,
                    title=title.strip() or None,
                    author=author.strip() or None,
                    pages_per_chapter=max(1, pages_per_chapter),
                    engine=engine,
                    progress_callback=_cb,
                )
            jobs[job_id]["status"] = "completed"
            jobs[job_id]["message"] = "Structured EPUB created successfully!"
        except Exception as e:
            jobs[job_id]["status"] = "failed"
            jobs[job_id]["error"] = str(e)
            jobs[job_id]["message"] = f"Error: {e}"

    threading.Thread(target=_run, daemon=True).start()
    return {"job_id": job_id}


@app.post("/api/fix-epub-xhtml")
async def api_fix_epub_xhtml(
    api_key: str = Form(...),
    model_name: str = Form("gemini-2.5-flash"),
    provider: str = Form("gemini"),
    base_url: str = Form(""),
    source_job_id: str = Form(""),
    local_epub_path: str = Form(""),
    file: Optional[UploadFile] = File(None),
):
    if not api_key.strip():
        raise HTTPException(status_code=400, detail="API Key is required.")
    job_id = str(uuid.uuid4())[:8]
    job_dir = os.path.join(WORK_DIR, job_id)
    os.makedirs(job_dir, exist_ok=True)

    if file and file.filename:
        input_epub_path = os.path.join(job_dir, file.filename)
        with open(input_epub_path, "wb") as f:
            shutil.copyfileobj(file.file, f)
        base_name = os.path.splitext(file.filename)[0]
    elif local_epub_path.strip() and os.path.exists(local_epub_path.strip()):
        input_epub_path = local_epub_path.strip()
        base_name = os.path.splitext(os.path.basename(input_epub_path))[0]
    elif source_job_id and source_job_id in jobs:
        input_epub_path = jobs[source_job_id]["output_path"]
        base_name = os.path.splitext(jobs[source_job_id]["output_file"])[0]
    else:
        raise HTTPException(status_code=400, detail="Provide an EPUB file or completed Step 1 job.")

    out_filename = f"{base_name}_fixed.epub"
    out_path = os.path.join(job_dir, out_filename)
    jobs[job_id] = {
        "status": "running",
        "step": "fix_xhtml",
        "current": 0,
        "total": 1,
        "message": "Cleaning up the PDF layout with AI...",
        "output_file": out_filename,
        "output_path": out_path,
        "source_pdf_path": jobs.get(source_job_id, {}).get("source_pdf_path", "") if source_job_id else "",
        "error": None,
    }

    def _run():
        try:
            def _cb(cur: int, tot: int, msg: str):
                jobs[job_id]["current"] = cur
                jobs[job_id]["total"] = tot
                jobs[job_id]["message"] = msg

            fix_epub_xhtml(
                input_epub_path=input_epub_path,
                output_epub_path=out_path,
                api_key=api_key.strip(),
                model_name=model_name.strip(),
                provider=provider,
                base_url=base_url,
                progress_callback=_cb,
            )
            jobs[job_id]["status"] = "completed"
            jobs[job_id]["message"] = "XHTML Repair completed!"
        except Exception as e:
            jobs[job_id]["status"] = "failed"
            jobs[job_id]["error"] = str(e)
            jobs[job_id]["message"] = f"Error: {e}"

    threading.Thread(target=_run, daemon=True).start()
    return {"job_id": job_id}


# ---------------------------------------------------------------- library of translated books
# Every translation is listed in workspace_files/library.json, so finished books (download, QA, editor,
# figure cropper, proofread) are still there after a restart. API keys are never written to disk.

LIBRARY_PATH = os.path.join(WORK_DIR, "library.json")
_lib_lock = threading.Lock()
_LIB_FIELDS = ("status", "step", "title", "source_name", "input_path", "output_file", "output_path", "study_path",
               "source_pdf_path", "model", "provider", "target", "created", "finished", "paragraphs", "words",
               "seconds", "warnings", "terms", "error", "options")


def _save_library() -> None:
    with _lib_lock:
        books = [{"id": jid, **{k: j.get(k) for k in _LIB_FIELDS}} for jid, j in jobs.items()
                 if j.get("step") == "translate" and j.get("status") in ("completed", "paused", "failed", "running")]
        tmp = LIBRARY_PATH + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(books, f, ensure_ascii=False, indent=1)
        os.replace(tmp, LIBRARY_PATH)


def _load_library() -> None:
    try:
        with open(LIBRARY_PATH, encoding="utf-8") as f:
            books = json.load(f)
    except (OSError, ValueError):
        return
    for b in books:
        jid = b.pop("id", None)
        if not jid or not os.path.exists(b.get("input_path") or ""):
            continue
        if b.get("status") == "running":           # the app was closed mid-way: resumable
            b["status"] = "paused"
        if b.get("status") == "completed" and not os.path.exists(b.get("output_path") or ""):
            continue
        jobs[jid] = {**b, "current": b.get("paragraphs") or 0, "total": b.get("paragraphs") or 0, "eta": None,
                     "message": {"completed": "Translated", "paused": "Paused — tap Resume",
                                 "failed": "Stopped: " + str(b.get("error") or "")}.get(b["status"], ""),
                     "secret": {}, "stop": None}


_load_library()


def _settings_from(opts: dict, secret: dict) -> engine.Settings:
    return engine.Settings(**{k: v for k, v in opts.items() if k in engine.Settings.__dataclass_fields__}, **secret)


def _start_translation(job_id: str) -> None:
    j = jobs[job_id]
    stop = threading.Event()
    j.update(status="running", stop=stop, error=None, message="Starting…", eta=None)
    settings = _settings_from(j["options"], j.get("secret") or {})
    _save_library()

    def _progress(s: dict) -> None:
        j["current"], j["total"] = s.get("done", 0), s.get("total", 0) or 1
        j["eta"] = s.get("eta")
        j["message"] = s.get("stage") or "Translating…"

    def _run():
        try:
            r = engine.translate_book(j["input_path"], j["output_path"], settings, WORK_DIR, _progress, stop)
            j.update(status="completed", message="Translated", finished=time.time(), paragraphs=r["paragraphs"],
                     words=r["words"], seconds=round((j.get("seconds") or 0) + r["seconds"], 1),
                     warnings=r["warnings"], terms=r["terms"], title=r["title"] or j.get("title"),
                     study_path=r["outputs"].get("study"), current=r["paragraphs"], total=r["paragraphs"], eta=0)
        except engine.Paused:
            j.update(status="paused", message="Paused — finished paragraphs are kept. Tap Resume to continue.")
        except Exception as e:
            j.update(status="failed", error=str(e), message=f"Stopped: {e}")
        _save_library()

    threading.Thread(target=_run, daemon=True).start()


def _input_from(file, local_epub_path: str, source_job_id: str, job_dir: str):
    if file and file.filename:
        if not file.filename.lower().endswith(".epub"):
            raise HTTPException(status_code=400, detail="Please choose an .epub file (PDF and MOBI are converted first).")
        path = os.path.join(job_dir, os.path.basename(file.filename))
        with open(path, "wb") as f:
            shutil.copyfileobj(file.file, f)
        return path, os.path.basename(file.filename), ""
    if local_epub_path.strip():
        p = os.path.expanduser(local_epub_path.strip())
        if not os.path.exists(p):
            raise HTTPException(status_code=400, detail="That EPUB path does not exist on this Mac.")
        return p, os.path.basename(p), ""
    if source_job_id and source_job_id in jobs:
        src = jobs[source_job_id]
        if src.get("status") != "completed" or not os.path.exists(src.get("output_path", "")):
            raise HTTPException(status_code=400, detail="The converted EPUB is not ready yet.")
        return src["output_path"], src["output_file"], src.get("source_pdf_path", "")
    raise HTTPException(status_code=400, detail="Add a book first.")


def _options(provider, model_name, base_url, target_language, bilingual_terms, formal, skip_references,
             translate_tables, study_edition, book_memory, glossary, custom_notes) -> dict:
    if hymt.is_hymt(model_name):
        provider = "hymt"
    return {"provider": provider, "model": model_name.strip(), "base_url": base_url.strip(), "target": target_language,
            "bilingual_terms": bilingual_terms, "formal": formal, "skip_references": skip_references,
            "translate_tables": translate_tables, "study_edition": study_edition, "book_memory": book_memory,
            "glossary": glossary, "notes": custom_notes}


@app.post("/api/translate-epub")
async def api_translate_epub(
    api_key: str = Form(""),
    model_name: str = Form("gemini-3.8-flash"),
    provider: str = Form("gemini"),
    base_url: str = Form(""),
    target_language: str = Form("my"),
    bilingual_terms: bool = Form(True),
    formal: bool = Form(True),
    skip_references: bool = Form(True),
    translate_tables: bool = Form(False),
    study_edition: bool = Form(False),
    book_memory: bool = Form(True),
    glossary: str = Form(""),
    custom_notes: str = Form(""),
    source_job_id: str = Form(""),
    local_epub_path: str = Form(""),
    file: Optional[UploadFile] = File(None),
):
    opts = _options(provider, model_name, base_url, target_language, bilingual_terms, formal, skip_references,
                    translate_tables, study_edition, book_memory, glossary, custom_notes)
    if opts["provider"] == "hymt":
        st = hymt.status()
        if not st["model"]:
            raise HTTPException(status_code=400, detail=st["message"])
    elif not api_key.strip():
        raise HTTPException(status_code=400, detail="Enter your API key.")
    job_id = str(uuid.uuid4())[:8]
    job_dir = os.path.join(WORK_DIR, job_id)
    os.makedirs(job_dir, exist_ok=True)
    input_path, source_name, pdf_path = _input_from(file, local_epub_path, source_job_id, job_dir)
    stem = os.path.splitext(source_name)[0]
    for tail in ("_structured", "_myanmar"):
        stem = stem[: -len(tail)] if stem.endswith(tail) else stem
    suffix = "myanmar" if target_language == "my" else target_language
    out_file = f"{stem}_{suffix}.epub"
    jobs[job_id] = {
        "step": "translate", "status": "running", "title": stem, "source_name": source_name,
        "input_path": input_path, "output_file": out_file, "output_path": os.path.join(job_dir, out_file),
        "study_path": None, "source_pdf_path": pdf_path, "model": opts["model"], "provider": opts["provider"],
        "target": target_language, "created": time.time(), "finished": None, "paragraphs": None, "words": None,
        "seconds": 0, "warnings": None, "terms": None, "error": None, "options": opts,
        "secret": {"api_key": api_key.strip()}, "current": 0, "total": 1, "message": "Starting…", "eta": None,
    }
    _start_translation(job_id)
    return {"job_id": job_id}


@app.post("/api/jobs/{job_id}/pause")
def api_pause(job_id: str):
    j = jobs.get(job_id)
    if not j or j.get("status") != "running" or not j.get("stop"):
        raise HTTPException(status_code=400, detail="Nothing is running.")
    j["stop"].set()
    j["message"] = "Pausing after the paragraphs in progress…"
    return {"status": "pausing"}


@app.post("/api/jobs/{job_id}/resume")
def api_resume(job_id: str, api_key: str = Form("")):
    j = jobs.get(job_id)
    if not j or j.get("step") != "translate" or j.get("status") not in ("paused", "failed"):
        raise HTTPException(status_code=400, detail="This book cannot be resumed.")
    if api_key.strip():
        j["secret"] = {"api_key": api_key.strip()}
    if j["options"].get("provider") != "hymt" and not (j.get("secret") or {}).get("api_key"):
        raise HTTPException(status_code=400, detail="Enter your API key, then tap Resume.")
    _start_translation(job_id)
    return {"status": "running"}


@app.post("/api/estimate")
async def api_estimate(
    model_name: str = Form(""),
    target_language: str = Form("my"),
    skip_references: bool = Form(True),
    translate_tables: bool = Form(False),
    source_job_id: str = Form(""),
    local_epub_path: str = Form(""),
    file: Optional[UploadFile] = File(None),
):
    tmp_dir = os.path.join(WORK_DIR, "_estimate")
    os.makedirs(tmp_dir, exist_ok=True)
    path, _, _ = _input_from(file, local_epub_path, source_job_id, tmp_dir)
    s = engine.Settings(model=model_name, target=target_language, skip_references=skip_references,
                        translate_tables=translate_tables)
    try:
        est = engine.estimate(path, s)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Could not read this EPUB: {e}")
    # Time: learnt from earlier books translated with the same model on this Mac.
    rates = [b["seconds"] / b["words"] for b in jobs.values() if b.get("step") == "translate" and
             b.get("status") == "completed" and b.get("model") == model_name and b.get("words") and b.get("seconds")]
    if rates:
        rates.sort()
        est["minutes"] = max(1, round(rates[len(rates) // 2] * est["words"] / 60))
    # Cost: only where the price is known (Gemini 3.8 Flash introductory price to 31 Dec 2026).
    if "gemini-3.8-flash" in model_name:
        tin = est["words"] * 1.4 + est["paragraphs"] * 60
        lo, hi = tin * 0.75 / 1e6 + est["words"] * 3 * 3.75 / 1e6, tin * 0.75 / 1e6 + est["words"] * 6 * 3.75 / 1e6
        est["cost_usd"] = [round(lo, 2), round(hi, 2)]
    return est


@app.get("/api/library")
def api_library():
    books = []
    for jid, j in jobs.items():
        if j.get("step") != "translate":
            continue
        books.append({"id": jid, **{k: j.get(k) for k in _LIB_FIELDS if k not in ("input_path", "output_path", "options")},
                      "has_study": bool(j.get("study_path") and os.path.exists(j.get("study_path") or "")),
                      "has_pdf": bool(j.get("source_pdf_path")), "current": j.get("current"), "total": j.get("total"),
                      "message": j.get("message"), "eta": j.get("eta")})
    books.sort(key=lambda b: -(b.get("created") or 0))
    return {"books": books}


@app.post("/api/library/{job_id}/remove")
def api_library_remove(job_id: str):
    j = jobs.get(job_id)
    if not j or j.get("step") != "translate" or j.get("status") == "running":
        raise HTTPException(status_code=400, detail="Cannot remove this entry now.")
    del jobs[job_id]
    _save_library()
    return {"status": "removed"}


@app.get("/api/jobs/{job_id}")
def api_job_status(job_id: str):
    if job_id not in jobs:
        raise HTTPException(status_code=404, detail="Job not found.")
    j = jobs[job_id]
    return {
        "job_id": job_id,
        "status": j["status"],
        "step": j.get("step"),
        "current": j.get("current", 0),
        "total": j.get("total", 1),
        "message": j.get("message", ""),
        "eta": j.get("eta"),
        "output_file": j.get("output_file"),
        "has_study": bool(j.get("study_path")),
        "warnings": j.get("warnings"),
        "terms": j.get("terms"),
        "error": j.get("error"),
    }


@app.get("/api/download/{job_id}")
def api_download(job_id: str, edition: str = ""):
    if job_id not in jobs:
        raise HTTPException(status_code=404, detail="Job not found.")
    j = jobs[job_id]
    path, name = j.get("output_path", ""), j.get("output_file", "book.epub")
    if edition == "study":
        path = j.get("study_path") or ""
        name = name[:-5] + "_study.epub"
    if j["status"] != "completed" or not os.path.exists(path):
        raise HTTPException(status_code=400, detail="File not ready for download.")
    return FileResponse(path=path, filename=name, media_type="application/epub+zip")


@app.get("/api/jobs/{job_id}/chapters")
def api_list_job_chapters(job_id: str):
    if job_id not in jobs:
        raise HTTPException(status_code=404, detail="Job not found.")
    j = jobs[job_id]
    if j["status"] != "completed" or not os.path.exists(j["output_path"]):
        raise HTTPException(status_code=400, detail="EPUB not ready.")
    from ebooklib import epub, ITEM_DOCUMENT
    from bs4 import BeautifulSoup

    book = epub.read_epub(j["output_path"])
    docs = [item for item in book.get_items() if item.get_type() == ITEM_DOCUMENT]
    chapters = []
    for idx, item in enumerate(docs):
        raw = item.get_content().decode("utf-8", errors="replace")
        soup = BeautifulSoup(raw, "lxml")
        h = soup.find(["h1", "h2", "h3", "title"])
        title = h.get_text(strip=True)[:80] if h else item.get_name()
        chapters.append({"idx": idx, "name": item.get_name(), "title": title or item.get_name()})
    return {"chapters": chapters}


@app.get("/api/jobs/{job_id}/chapters/{idx}")
def api_get_job_chapter(job_id: str, idx: int):
    if job_id not in jobs:
        raise HTTPException(status_code=404, detail="Job not found.")
    j = jobs[job_id]
    if j["status"] != "completed" or not os.path.exists(j["output_path"]):
        raise HTTPException(status_code=400, detail="EPUB not ready.")
    from ebooklib import epub, ITEM_DOCUMENT
    from bs4 import BeautifulSoup

    book = epub.read_epub(j["output_path"])
    docs = [item for item in book.get_items() if item.get_type() == ITEM_DOCUMENT]
    if idx < 0 or idx >= len(docs):
        raise HTTPException(status_code=404, detail="Chapter index out of range.")
    item = docs[idx]
    raw = item.get_content().decode("utf-8", errors="replace")
    soup = BeautifulSoup(raw, "lxml")
    body_html = "".join(str(c) for c in soup.body.children) if soup.body else raw
    import re
    body_html = re.sub(
        r'src="(images/[^"]+)"',
        rf'src="/api/jobs/{job_id}/image?name=\1"',
        body_html,
    )
    return {"idx": idx, "name": item.get_name(), "html": body_html}


@app.get("/api/jobs/{job_id}/image")
def api_get_job_image(job_id: str, name: str):
    from fastapi.responses import Response
    from ebooklib import epub
    if job_id not in jobs:
        raise HTTPException(status_code=404, detail="Job not found.")
    book = epub.read_epub(jobs[job_id]["output_path"])
    for it in book.get_items():
        if it.get_name() == name or it.get_name().endswith(name):
            mt = "image/png" if name.lower().endswith(".png") else "image/jpeg"
            return Response(content=it.get_content(), media_type=mt)
    raise HTTPException(status_code=404, detail="Image not found.")


@app.post("/api/jobs/{job_id}/chapters/{idx}")
def api_save_job_chapter(job_id: str, idx: int, payload: dict):
    if job_id not in jobs:
        raise HTTPException(status_code=404, detail="Job not found.")
    j = jobs[job_id]
    if j["status"] != "completed" or not os.path.exists(j["output_path"]):
        raise HTTPException(status_code=400, detail="EPUB not ready.")
    from ebooklib import epub, ITEM_DOCUMENT
    from bs4 import BeautifulSoup

    book = epub.read_epub(j["output_path"])
    docs = [item for item in book.get_items() if item.get_type() == ITEM_DOCUMENT]
    if idx < 0 or idx >= len(docs):
        raise HTTPException(status_code=404, detail="Chapter index out of range.")
    item = docs[idx]
    raw = item.get_content().decode("utf-8", errors="replace")
    soup = BeautifulSoup(raw, "lxml")
    import re
    clean_html = re.sub(r'src="/api/jobs/[^/]+/image\?name=([^"]+)"', r'src="\1"', payload.get("html", ""))
    new_body = BeautifulSoup(f"<body>{clean_html}</body>", "lxml")
    if soup.body and new_body.body:
        soup.body.clear()
        for child in list(new_body.body.children):
            soup.body.append(child)
        item.set_content(str(soup).encode("utf-8"))
    else:
        item.set_content(f"<html><body>{payload.get('html', '')}</body></html>".encode("utf-8"))

    def _ensure_uids(nodes, counter=None):
        if counter is None:
            counter = [0]
        for node in nodes:
            if isinstance(node, (list, tuple)):
                if len(node) == 2 and not isinstance(node[0], (list, tuple)):
                    sec, children = node
                    if getattr(sec, "uid", None) is None:
                        counter[0] += 1
                        sec.uid = f"nav-{counter[0]}"
                    _ensure_uids(children, counter)
                else:
                    _ensure_uids(node, counter)
            else:
                if getattr(node, "uid", None) is None:
                    counter[0] += 1
                    node.uid = f"nav-{counter[0]}"

    _ensure_uids(book.toc)
    for it in book.get_items():
        c = it.get_content()
        if c is None or (it.get_type() == ITEM_DOCUMENT and not c.strip()):
            it.set_content(b"<html><body></body></html>" if it.get_type() == ITEM_DOCUMENT else b"")

    epub.write_epub(j["output_path"], book, {})
    return {"status": "saved", "idx": idx}


@app.post("/api/clear-checkpoints")
def api_clear_checkpoints():
    """Forget saved paragraph translations (and learnt book terms), so the next run translates afresh."""
    import glob
    removed = 0
    for pattern in ("checkpoints/*.json", "cache/*.jsonl", "memory/*.json"):
        for f in glob.glob(os.path.join(WORK_DIR, pattern)):
            try:
                os.remove(f)
                removed += 1
            except OSError:
                pass
    return {"status": "ok", "removed": removed}


@app.post("/api/restart-server")
def api_restart_server():
    import sys
    def _delayed_restart():
        import time
        time.sleep(0.5)
        os.execv(sys.executable, [sys.executable, "-m", "uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000"])
    threading.Thread(target=_delayed_restart, daemon=True).start()
    return {"status": "restarting"}


@app.get("/api/jobs/{job_id}/qa")
def api_job_qa(job_id: str):
    """Page-by-page check: empty pages, paragraphs still in English, and the translator's own warnings
    (numbers to verify, chunks kept in English because the translation came back damaged)."""
    if job_id not in jobs:
        raise HTTPException(status_code=404, detail="Job not found.")
    j = jobs[job_id]
    if j["status"] != "completed" or not os.path.exists(j["output_path"]):
        raise HTTPException(status_code=400, detail="EPUB not ready for QA.")
    import json as _json
    from ebooklib import epub, ITEM_DOCUMENT, ITEM_IMAGE
    from bs4 import BeautifulSoup
    from backend.epub_translator import _is_reference_section, qa_sidecar_path

    warnings = {}
    try:
        with open(qa_sidecar_path(j["output_path"]), encoding="utf-8") as f:
            warnings = _json.load(f)
    except (OSError, ValueError):
        pass

    book = epub.read_epub(j["output_path"])
    docs = [i for i in book.get_items() if i.get_type() == ITEM_DOCUMENT]
    total_images = len([i for i in book.get_items() if i.get_type() == ITEM_IMAGE])
    pages = []
    total_paras = 0
    flagged = 0
    english_total = 0
    for idx, item in enumerate(docs):
        raw = item.get_content().decode("utf-8", errors="replace")
        soup = BeautifulSoup(raw, "html.parser")
        body = soup.body or soup
        blocks = [t for t in body.find_all(hymt.BLOCK_TAGS)
                  if not t.find(hymt.BLOCK_TAGS) and t.get_text(strip=True)]
        imgs = soup.find_all("img")
        english = len(hymt._translatable_blocks(body))
        total_paras += len(blocks)
        notes = []
        if not blocks and not imgs:
            notes.append("Empty")
        elif english and _is_reference_section(body):
            notes.append("References/Index kept in English")
        elif english:
            english_total += english
            notes.append(f"{english} paragraph{'s' if english != 1 else ''} still in English")
        notes += [w for w in warnings.get(os.path.basename(item.get_name()), []) if w not in notes]
        status = "OK" if not notes or notes == ["References/Index kept in English"] else "; ".join(notes)
        if status != "OK":
            flagged += 1
        pages.append({
            "idx": idx,
            "name": item.get_name(),
            "paragraphs": len(blocks),
            "images": len(imgs),
            "status": status,
        })
    return {
        "total_chapters": len(docs),
        "total_paragraphs": total_paras,
        "total_images": total_images,
        "flagged": flagged,
        "english_paragraphs": english_total,
        "pages": pages,
    }


@app.get("/api/jobs/{job_id}/figures")
def api_list_figures(job_id: str):
    if job_id not in jobs:
        raise HTTPException(status_code=404, detail="Job not found.")
    j = jobs[job_id]
    if j["status"] != "completed" or not os.path.exists(j["output_path"]):
        raise HTTPException(status_code=400, detail="EPUB not ready.")
    import re
    from ebooklib import epub, ITEM_IMAGE

    book = epub.read_epub(j["output_path"])
    figs = []
    for it in book.get_items():
        if it.get_type() == ITEM_IMAGE:
            name = it.get_name()
            m = re.search(r"p(\d+)_fig", name)
            page_num = int(m.group(1)) if m else 1
            figs.append({"name": name, "page_num": page_num})
    return {"figures": figs, "has_pdf": bool(j.get("source_pdf_path") and os.path.exists(j.get("source_pdf_path", "")))}


@app.get("/api/jobs/{job_id}/page-preview/{page_num}")
def api_page_preview(job_id: str, page_num: int):
    from fastapi.responses import Response
    import fitz

    if job_id not in jobs:
        raise HTTPException(status_code=404, detail="Job not found.")
    pdf_path = jobs[job_id].get("source_pdf_path", "")
    if not pdf_path or not os.path.exists(pdf_path):
        raise HTTPException(status_code=404, detail="Source PDF not found.")
    doc = fitz.open(pdf_path)
    idx = max(0, min(page_num - 1, len(doc) - 1))
    pix = doc[idx].get_pixmap(dpi=120)
    return Response(content=pix.tobytes("png"), media_type="image/png")


@app.post("/api/jobs/{job_id}/recrop-figure")
def api_recrop_figure(job_id: str, payload: dict):
    import fitz, json
    from ebooklib import epub, ITEM_DOCUMENT

    if job_id not in jobs:
        raise HTTPException(status_code=404, detail="Job not found.")
    j = jobs[job_id]
    pdf_path = j.get("source_pdf_path", "")
    if not pdf_path or not os.path.exists(pdf_path):
        raise HTTPException(status_code=404, detail="Source PDF not found.")

    img_name = payload["img_name"]
    page_num = int(payload["page_num"])
    x0_pct = float(payload["x0_pct"])
    y0_pct = float(payload["y0_pct"])
    x1_pct = float(payload["x1_pct"])
    y1_pct = float(payload["y1_pct"])

    doc = fitz.open(pdf_path)
    page = doc[max(0, min(page_num - 1, len(doc) - 1))]
    r = page.rect
    clip = fitz.Rect(
        r.x0 + min(x0_pct, x1_pct) * r.width,
        r.y0 + min(y0_pct, y1_pct) * r.height,
        r.x0 + max(x0_pct, x1_pct) * r.width,
        r.y0 + max(y0_pct, y1_pct) * r.height,
    )
    new_png = page.get_pixmap(clip=clip, dpi=180).tobytes("png")
    as_new = bool(payload.get("as_new", False))

    book = epub.read_epub(j["output_path"])
    saved_name = img_name
    if as_new:
        import time
        from bs4 import BeautifulSoup
        saved_name = f"images/p{page_num}_fig_extra_{int(time.time()) % 10000}.png"
        new_item = epub.EpubItem(
            uid=f"img_{page_num}_extra_{int(time.time()) % 10000}",
            file_name=saved_name,
            media_type="image/png",
            content=new_png,
        )
        book.add_item(new_item)
        for doc_it in book.get_items():
            if doc_it.get_type() == ITEM_DOCUMENT:
                raw = doc_it.get_content().decode("utf-8", errors="replace")
                if img_name in raw:
                    soup = BeautifulSoup(raw, "lxml")
                    target_img = soup.find("img", src=lambda s: s and img_name in s)
                    if target_img:
                        fig_tag = target_img.find_parent("figure") or target_img
                        new_fig = BeautifulSoup(
                            f'<figure style="margin:0.8em 0;text-align:center;page-break-inside:avoid;"><img src="{saved_name}" alt="Figure p.{page_num}" style="width:100%;max-width:100%;height:auto;display:block;margin:0 auto;"/></figure>',
                            "lxml",
                        ).figure
                        fig_tag.insert_after(new_fig)
                        doc_it.set_content(str(soup).encode("utf-8"))
                        break
    else:
        for it in book.get_items():
            if it.get_name() == img_name:
                it.set_content(new_png)
                break

    # Log user crop preference for future learning
    pref_path = os.path.join(WORK_DIR, "crop_preferences.jsonl")
    with open(pref_path, "a", encoding="utf-8") as f:
        f.write(json.dumps({"img": img_name, "page": page_num, "box": [x0_pct, y0_pct, x1_pct, y1_pct]}) + "\n")

    def _ensure_uids(nodes, counter=None):
        if counter is None:
            counter = [0]
        for node in nodes:
            if isinstance(node, (list, tuple)):
                if len(node) == 2 and not isinstance(node[0], (list, tuple)):
                    sec, children = node
                    if getattr(sec, "uid", None) is None:
                        counter[0] += 1
                        sec.uid = f"nav-{counter[0]}"
                    _ensure_uids(children, counter)
                else:
                    _ensure_uids(node, counter)
            else:
                if getattr(node, "uid", None) is None:
                    counter[0] += 1
                    node.uid = f"nav-{counter[0]}"

    _ensure_uids(book.toc)
    for it in book.get_items():
        c = it.get_content()
        if c is None or (it.get_type() == ITEM_DOCUMENT and not c.strip()):
            it.set_content(b"<html><body></body></html>" if it.get_type() == ITEM_DOCUMENT else b"")
    epub.write_epub(j["output_path"], book, {})
    return {"status": "cropped", "img_name": img_name}


@app.post("/api/selective-proofread")
async def api_selective_proofread(
    job_id: str = Form(""),
    api_key: str = Form(""),
    model_name: str = Form("google/gemini-2.5-pro"),
    provider: str = Form("openai_compatible"),
    base_url: str = Form("https://openrouter.ai/api/v1"),
):
    if not job_id or job_id not in jobs:
        raise HTTPException(status_code=404, detail="Completed translation job not found.")
    src_job = jobs[job_id]
    if src_job["status"] != "completed" or not os.path.exists(src_job["output_path"]):
        raise HTTPException(status_code=400, detail="Source EPUB is not ready.")

    from backend.selective_proofread import selective_proofread_epub

    new_job_id = str(uuid.uuid4())[:8]
    out_dir = os.path.join(WORK_DIR, new_job_id)
    os.makedirs(out_dir, exist_ok=True)
    base_name = os.path.splitext(src_job["output_file"])[0]
    output_filename = f"{base_name}_proofread.epub"
    output_path = os.path.join(out_dir, output_filename)

    jobs[new_job_id] = {
        "status": "running",
        "step": "selective_proofread",
        "current": 0,
        "total": 1,
        "message": "Scanning draft EPUB for flagged paragraphs...",
        "output_file": output_filename,
        "output_path": output_path,
        "error": None,
    }

    def _run():
        try:
            def _cb(cur, tot, msg):
                jobs[new_job_id]["current"] = cur
                jobs[new_job_id]["total"] = max(tot, 1)
                jobs[new_job_id]["message"] = msg

            selective_proofread_epub(
                draft_epub_path=src_job["output_path"],
                output_epub_path=output_path,
                api_key=api_key.strip(),
                model_name=model_name.strip(),
                provider=provider.strip(),
                base_url=base_url.strip(),
                progress_callback=_cb,
            )
            jobs[new_job_id]["status"] = "completed"
            jobs[new_job_id]["message"] = "Selective Proofreading completed!"
        except Exception as e:
            jobs[new_job_id]["status"] = "failed"
            jobs[new_job_id]["error"] = str(e)
            jobs[new_job_id]["message"] = f"Error: {e}"

    threading.Thread(target=_run, daemon=True).start()
    return {"job_id": new_job_id}


# ---------------------------------------------------------------- Offline Hy-MT3 (Ollama)

@app.get("/api/hymt/status")
def api_hymt_status():
    return hymt.status()


@app.post("/api/hymt/pull")
def api_hymt_pull():
    for jid, j in jobs.items():
        if j.get("step") == "hymt_pull" and j.get("status") == "running":
            return {"job_id": jid}
    job_id = str(uuid.uuid4())[:8]
    jobs[job_id] = {
        "status": "running", "step": "hymt_pull", "current": 0, "total": 100,
        "message": "Starting Hy-MT3 download...", "output_file": "", "output_path": "", "error": None,
    }

    def _run():
        try:
            def _cb(pct: int, msg: str):
                if pct >= 0:
                    jobs[job_id]["current"] = pct
                jobs[job_id]["message"] = f"Downloading Hy-MT3: {msg} {str(pct) + '%' if pct >= 0 else ''}".strip()
            name = hymt.pull_model(_cb)
            jobs[job_id].update(status="completed", current=100, message=f"Hy-MT3 is ready ({name}).")
        except Exception as e:
            jobs[job_id].update(status="failed", error=str(e), message=f"Error: {e}")

    threading.Thread(target=_run, daemon=True).start()
    return {"job_id": job_id}
