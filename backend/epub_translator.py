"""
Step-by-step Medical EPUB Translator (English -> Myanmar)
Preserves HTML structure, tables, figures, annotations, and supports
bilingual medical terminology + resumable chapter checkpoints.
"""

import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Callable, Optional

import requests
from bs4 import BeautifulSoup
from ebooklib import ITEM_DOCUMENT, epub
from google import genai
from google.genai import types

from backend import hymt


SKIP_SECTION_PATTERN = re.compile(
    r"^\s*(references|bibliography|further\s+reading|suggested\s+reading|index|acknowledgments?|glossary\s+of\s+abbreviations)\s*$",
    re.IGNORECASE,
)


def _is_reference_section(body_soup: BeautifulSoup) -> bool:
    """Detect if a chapter/section is a References or Index section that should not be translated."""
    first_heading = body_soup.find(["h1", "h2", "h3"])
    if first_heading:
        heading_text = first_heading.get_text(" ", strip=True)
        if SKIP_SECTION_PATTERN.match(heading_text):
            return True
    # Also detect citation-heavy split pages (e.g. Springer/Wiley References without heading)
    items = body_soup.find_all(["p", "li"])
    if len(items) >= 5:
        cit_hits = 0
        for it in items[:20]:
            txt = it.get_text(" ", strip=True)
            if re.search(r"\b(et al\.|doi:|pp\.|Vol\.|PMID)\b", txt) or re.match(r"^\d+\.\s+[A-Z][a-z]+", txt):
                cit_hits += 1
        if cit_hits / min(len(items), 20) >= 0.5:
            return True
    return False


def _build_system_prompt(bilingual_terms: bool, custom_notes: str = "", target_language: str = "my") -> str:
    lang_name = "Hindi (हिन्दी)" if target_language == "hi" else "Myanmar (Burmese)"
    example_term = (
        "'मायोकार्डियल इन्फार्क्शन (Myocardial Infarction)'"
        if target_language == "hi"
        else "'နှလုံးကြွက်သားပုပ်ခြင်း (Myocardial Infarction)'"
    )
    bilingual_rule = (
        f"For key medical, anatomical, pharmacological, and clinical terms, "
        f"provide the {lang_name} translation followed by the original English term in parentheses, "
        f"e.g., {example_term}. "
        f"Keep drug names, chemical formulas, lab units (mg/dL, mmol/L), and abbreviations (ECG, CT, MRI) in English."
        if bilingual_terms
        else f"Translate medical terms naturally into {lang_name}, keeping drug names, lab units, and standard abbreviations in English."
    )
    extra = f"\nAdditional user instructions:\n{custom_notes}" if custom_notes.strip() else ""
    return (
        f"You are an expert medical textbook translator fluent in both English and {lang_name}.\n"
        f"Your task is to translate the provided XHTML body content from English into clear, accurate, "
        f"academic {lang_name} suitable for physicians and medical students.\n\n"
        "MEDICAL TEXTBOOK PROTOCOL:\n"
        "1. Preserve ALL HTML tags, attributes, classes, IDs, <table>, <tr>, <th>, <td>, <figure>, <img>, "
        "<div class='annotation'>, <h1>-<h6>, <p>, <ul>, <ol>, <li>, etc. EXACTLY as they are.\n"
        "2. Translate ONLY the human-readable text inside the tags. Do NOT translate tag names, attributes, or image src paths.\n"
        "3. Major Chapter Headings (<h1>, <h2>): Translate clearly and keep the English heading in parentheses if helpful.\n"
        "4. Tables: Preserve ALL <table>, <thead>, <tbody>, <tr>, <th>, and <td> structures and their cell contents EXACTLY in original English — do NOT translate inside tables.\n"
        "5. Broken PDF Line Wraps: Merge fragmented <p> lines that belong to the same sentence/paragraph.\n"
        "6. Figures & Diagrams: Keep <img> tags untouched; translate <figcaption> and figure descriptions.\n"
        "7. Citations & References: Keep inline citations like [1, 2] or (Smith et al., 2023) AND any numbered bibliography/reference entries untouched in English — do NOT translate references.\n"
        "8. " + bilingual_rule + " Never transliterate or alter CD markers (CD34, CD45, ZAP70), fluorochromes (FITC, PE, APC, PerCP), gene symbols (BCR-ABL, FLT3), or drug names — keep them exact in English.\n"
        "9. Never repeat phrases in a loop and never output Chinese/Japanese characters.\n"
        "10. Output ONLY the translated HTML fragment. Do not wrap in markdown code fences (no ```html)."
        + extra
    )


def _chunk_body_elements(body_soup: BeautifulSoup, max_chars: int = 6000) -> list[str]:
    """Split <body> children into manageable HTML chunks without breaking tags."""
    def _iter_parts(node):
        for child in node.children:
            s = str(child)
            if not s.strip():
                continue
            if len(s) > max_chars and getattr(child, "name", None) in ("div", "section", "article", "main"):
                yield from _iter_parts(child)
            else:
                yield s

    chunks: list[str] = []
    current: list[str] = []
    current_len = 0

    for s in _iter_parts(body_soup):
        if current_len + len(s) > max_chars and current:
            chunks.append("".join(current))
            current = [s]
            current_len = len(s)
        else:
            current.append(s)
            current_len += len(s)

    if current:
        chunks.append("".join(current))
    return chunks


# ---------------------------------------------------------------- quality guards (from the v2 "MedTranslate" app)
# Each translated chunk is checked before it goes into the book:
#  - structure: images, tables, figures and headings must survive, and the text must not be cut short;
#    a damaged chunk is retried once, then the English original is kept (never a broken page)
#  - numbers: every number in the English (doses, ranges, years, figure numbers) should appear in the
#    translation; missing ones are listed in the QA check for review

_NUM_RE = re.compile(r"(?<![A-Za-z0-9])\d+(?:[.,]\d+)*(?![A-Za-z0-9])")
_MY_DIGITS = str.maketrans("\u1040\u1041\u1042\u1043\u1044\u1045\u1046\u1047\u1048\u1049", "0123456789")
_GUARD_TAGS = ("img", "table", "figure", "h1", "h2", "h3", "h4", "h5", "h6")


def _visible_text(html_fragment: str) -> str:
    return BeautifulSoup(html_fragment, "html.parser").get_text(" ", strip=True)


def _numbers(text: str) -> list:
    out = []
    for tok in _NUM_RE.findall(text.translate(_MY_DIGITS)):
        out.append(tok.replace(",", "") if re.fullmatch(r"\d{1,3}(,\d{3})+", tok) else tok)
    return out


def _structure_problem(src_html: str, out_html: str) -> str:
    """'' when the translated chunk looks whole, otherwise a short reason."""
    src = BeautifulSoup(src_html, "html.parser")
    out = BeautifulSoup(out_html, "html.parser")
    lost = [t for t in _GUARD_TAGS if len(out.find_all(t)) < len(src.find_all(t))]
    if lost:
        return "lost " + ", ".join(lost)
    s_len = len(src.get_text(" ", strip=True))
    o_len = len(out.get_text(" ", strip=True))
    if s_len > 200 and o_len < 0.35 * s_len:
        return "text cut short"
    return ""


def _missing_numbers(src_html: str, out_html: str) -> list:
    from collections import Counter
    missing = Counter(_numbers(_visible_text(src_html))) - Counter(_numbers(_visible_text(out_html)))
    return sorted(missing.keys())


def qa_sidecar_path(output_epub_path: str) -> str:
    return output_epub_path + ".qa.json"


def _strip_code_fences(text: str) -> str:
    text = text.strip()
    text = re.sub(r"```(?:html|xhtml|xml)?\s*", "", text)
    text = text.replace("```", "")
    # Strip leaked CJK characters from cheap multilingual models
    text = re.sub(r"[\u4e00-\u9fff]+", "", text)
    # Collapse short-word repetition loops (e.g. 'par par par par')
    text = re.sub(r"(\b\w+\b\s+)\1{3,}", r"\1", text)
    # Collapse long-phrase repetition loops (15+ chars repeated 3+ times)
    text = re.sub(r"(.{15,}?)\1{2,}", r"\1", text)
    return text.strip()


def _call_llm(
    prompt_text: str,
    system_prompt: str,
    api_key: str,
    model_name: str,
    provider: str = "gemini",
    base_url: str = "",
) -> str:
    """Call Gemini, an OpenAI-compatible provider, or offline Hy-MT3 (Ollama), with retry on 429/503."""
    if hymt.is_hymt(model_name):
        return hymt.ollama_chat(prompt_text, system_prompt)
    if provider in ("openai_compatible", "openai-compatible", "custom", "openrouter"):
        provider = "openai"
    if provider == "gemini" and model_name.startswith("google/"):
        model_name = model_name.split("/", 1)[1]
    last_err = None
    for attempt in range(6):
        try:
            if provider == "openai":
                url = (base_url.strip().rstrip("/") or "https://api.openai.com/v1") + "/chat/completions"
                headers = {
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36",
                }
                payload = {
                    "model": model_name,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": prompt_text},
                    ],
                    "temperature": 0.2,
                    "frequency_penalty": 0.3,
                }
                resp = requests.post(url, headers=headers, json=payload, timeout=180)
                resp.raise_for_status()
                data = resp.json()
                if "choices" not in data:
                    err_msg = data.get("error", {}).get("message") if isinstance(data.get("error"), dict) else str(data)
                    raise RuntimeError(f"API error: {err_msg}")
                return data["choices"][0]["message"]["content"]

            client = genai.Client(api_key=api_key)
            response = client.models.generate_content(
                model=model_name,
                contents=prompt_text,
                config=types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    temperature=0.2,
                ),
            )
            return response.text or prompt_text
        except Exception as e:
            last_err = e
            err_str = str(e)
            if any(
                code in err_str
                for code in ("503", "502", "504", "429", "UNAVAILABLE", "RESOURCE_EXHAUSTED", "timed out", "Timeout", "ConnectionError", "Too Many Requests")
            ) and attempt < 5:
                time.sleep(min(60, 5 * (2 ** attempt)))
                continue
            raise
    raise last_err


def fix_epub_xhtml(
    input_epub_path: str,
    output_epub_path: str,
    api_key: str,
    model_name: str = "gemini-2.5-flash",
    provider: str = "gemini",
    base_url: str = "",
    progress_callback: Optional[Callable[[int, int, str], None]] = None,
) -> str:
    """
    Sagar's 'Fix with AI': Restructure broken PDF-converted HTML into clean,
    well-formed XHTML (fixing fragmented tables/paragraphs) WITHOUT translating.
    """
    fix_prompt = (
        "You are an expert EPUB/XHTML editor. Restructure the provided HTML body content into clean, "
        "semantic, rich-text-compatible XHTML WITHOUT translating any text.\n"
        "1. Fix broken or fragmented <p> tags caused by PDF line wraps.\n"
        "2. Clean up fragmented <table> structures while keeping all data intact.\n"
        "3. Preserve all <img> tags, src paths, and <figure> elements.\n"
        "4. Output ONLY the cleaned HTML fragment (no ```html fences)."
    )
    book = epub.read_epub(input_epub_path)
    doc_items = [item for item in book.get_items() if item.get_type() == ITEM_DOCUMENT]
    total = len(doc_items)

    for idx, item in enumerate(doc_items):
        item_name = item.get_name()
        if progress_callback:
            progress_callback(idx + 1, total, f"Fixing XHTML: {item_name} ({idx + 1}/{total})...")
        raw_html = item.get_content().decode("utf-8", errors="replace")
        soup = BeautifulSoup(raw_html, "lxml")
        body = soup.body
        if not body or not body.get_text(strip=True):
            continue
        chunks = _chunk_body_elements(body)
        fixed_parts = [None] * len(chunks)
        with ThreadPoolExecutor(max_workers=10) as executor:
            future_to_idx = {
                executor.submit(
                    _call_llm, chunk, fix_prompt, api_key, model_name, provider, base_url
                ): c_idx
                for c_idx, chunk in enumerate(chunks)
            }
            for future in as_completed(future_to_idx):
                c_idx = future_to_idx[future]
                fixed_parts[c_idx] = _strip_code_fences(future.result())
        new_body = BeautifulSoup(f"<body>{''.join(fixed_parts)}</body>", "lxml")
        body.clear()
        if new_body.body:
            for child in list(new_body.body.children):
                body.append(child)
        item.set_content(str(soup).encode("utf-8"))

    def _ensure_toc_uids_fix(nodes, counter=None):
        if counter is None:
            counter = [0]
        for node in nodes:
            if isinstance(node, (list, tuple)):
                if len(node) == 2 and not isinstance(node[0], (list, tuple)):
                    sec, children = node
                    if getattr(sec, "uid", None) is None:
                        counter[0] += 1
                        sec.uid = f"nav-{counter[0]}"
                    _ensure_toc_uids_fix(children, counter)
                else:
                    _ensure_toc_uids_fix(node, counter)
            else:
                if getattr(node, "uid", None) is None:
                    counter[0] += 1
                    node.uid = f"nav-{counter[0]}"

    _ensure_toc_uids_fix(book.toc)
    for item in book.get_items():
        content = item.get_content()
        if content is None or (item.get_type() == ITEM_DOCUMENT and not content.strip()):
            item.set_content(b"<html><body></body></html>" if item.get_type() == ITEM_DOCUMENT else b"")

    epub.write_epub(output_epub_path, book, {})
    return output_epub_path


def translate_epub(
    input_epub_path: str,
    output_epub_path: str,
    api_key: str,
    model_name: str = "gemini-2.5-flash",
    provider: str = "gemini",
    base_url: str = "",
    bilingual_terms: bool = True,
    skip_references: bool = True,
    selected_chapters: Optional[list[int]] = None,
    custom_notes: str = "",
    checkpoint_path: Optional[str] = None,
    target_language: str = "my",
    progress_callback: Optional[Callable[[int, int, str], None]] = None,
) -> str:
    """
    Translate an EPUB file chapter-by-chapter into Myanmar.
    Supports Gemini or OpenAI-compatible providers, chapter selection, and checkpoints.
    """
    system_prompt = _build_system_prompt(bilingual_terms, custom_notes, target_language)
    offline = hymt.is_hymt(model_name)
    if offline:
        hymt.resolve_model()  # fail fast with a clear message if Ollama/Hy-MT3 is not ready

    book = epub.read_epub(input_epub_path)
    doc_items = [item for item in book.get_items() if item.get_type() == ITEM_DOCUMENT]
    total_chapters = len(doc_items)

    completed: dict[str, str] = {}
    if checkpoint_path and os.path.exists(checkpoint_path):
        try:
            with open(checkpoint_path, "r", encoding="utf-8") as f:
                completed = json.load(f)
        except Exception:
            completed = {}

    import threading
    ckpt_lock = threading.Lock()
    qa_warnings: dict = {}

    def _warn(chapter: str, msg: str) -> None:
        with ckpt_lock:
            qa_warnings.setdefault(chapter, []).append(msg)
    done_chapters = [0]

    def _process_chapter(idx: int, item):
        if selected_chapters is not None and idx not in selected_chapters:
            return
        item_name = item.get_name()
        if item_name in completed:
            item.set_content(completed[item_name].encode("utf-8"))
            with ckpt_lock:
                done_chapters[0] += 1
                if progress_callback:
                    progress_callback(done_chapters[0], total_chapters, f"Resumed {item_name} ({done_chapters[0]}/{total_chapters})")
            return

        raw_html = item.get_content().decode("utf-8", errors="replace")
        soup = BeautifulSoup(raw_html, "lxml")
        body = soup.body

        if not body or not body.get_text(strip=True):
            return

        if skip_references and _is_reference_section(body):
            with ckpt_lock:
                done_chapters[0] += 1
                if progress_callback:
                    progress_callback(done_chapters[0], total_chapters, f"Skipping References/Index: {item_name}")
            return

        chunks = _chunk_body_elements(body)
        translated_parts: list[str] = [""] * len(chunks)

        def _translate_one(c_idx: int, chunk_html: str) -> tuple[int, str]:
            if offline:
                return c_idx, hymt.translate_html_chunk(chunk_html, target_language, bilingual_terms, custom_notes)
            out = ""
            problem = "empty answer"
            for _attempt in range(2):
                out = _strip_code_fences(_call_llm(chunk_html, system_prompt, api_key, model_name, provider, base_url) or "")
                problem = _structure_problem(chunk_html, out) if out else "empty answer"
                if not problem:
                    break
            if problem:
                _warn(item_name, f"Part {c_idx + 1}: kept in English ({problem} in the translation, twice).")
                return c_idx, chunk_html
            missing = _missing_numbers(chunk_html, out)
            if missing:
                _warn(item_name, f"Part {c_idx + 1}: check numbers {', '.join(missing[:8])}" + (" …" if len(missing) > 8 else ""))
            return c_idx, out

        max_workers = min(6, max(1, len(chunks)))
        completed_chunks = 0
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = [pool.submit(_translate_one, i, ch) for i, ch in enumerate(chunks)]
            for fut in as_completed(futures):
                c_idx, out_html = fut.result()
                translated_parts[c_idx] = out_html
                completed_chunks += 1
                if progress_callback:
                    progress_callback(
                        done_chapters[0] + 1,
                        total_chapters,
                        f"Translating {item_name} ({done_chapters[0] + 1}/{total_chapters}) — chunk {completed_chunks}/{len(chunks)}...",
                    )

        # Replace body contents with translated HTML
        new_body_soup = BeautifulSoup(f"<body>{''.join(translated_parts)}</body>", "lxml")
        body.clear()
        if new_body_soup.body:
            for child in list(new_body_soup.body.children):
                body.append(child)

        final_html = str(soup)
        item.set_content(final_html.encode("utf-8"))
        with ckpt_lock:
            done_chapters[0] += 1
            completed[item_name] = final_html
            if checkpoint_path:
                with open(checkpoint_path, "w", encoding="utf-8") as f:
                    json.dump(completed, f, ensure_ascii=False)

    with ThreadPoolExecutor(max_workers=2) as chap_pool:
        chap_futures = [chap_pool.submit(_process_chapter, idx, item) for idx, item in enumerate(doc_items)]
        for fut in as_completed(chap_futures):
            fut.result()

    def _ensure_toc_uids(nodes, counter=None):
        if counter is None:
            counter = [0]
        for node in nodes:
            if isinstance(node, (list, tuple)):
                if len(node) == 2 and not isinstance(node[0], (list, tuple)):
                    sec, children = node
                    if getattr(sec, "uid", None) is None:
                        counter[0] += 1
                        sec.uid = f"nav-{counter[0]}"
                    _ensure_toc_uids(children, counter)
                else:
                    _ensure_toc_uids(node, counter)
            else:
                if getattr(node, "uid", None) is None:
                    counter[0] += 1
                    node.uid = f"nav-{counter[0]}"

    _ensure_toc_uids(book.toc)

    for item in book.get_items():
        content = item.get_content()
        if content is None or (item.get_type() == ITEM_DOCUMENT and not content.strip()):
            if item.get_type() == ITEM_DOCUMENT:
                item.set_content(b"<html><body></body></html>")
            else:
                item.set_content(b"")

    book.set_language(target_language)
    epub.write_epub(output_epub_path, book, {})
    try:
        with open(qa_sidecar_path(output_epub_path), "w", encoding="utf-8") as f:
            json.dump(qa_warnings, f, ensure_ascii=False, indent=1)
    except OSError:
        pass
    return output_epub_path
