"""
Shared helpers: LLM calls, reference-section detection, XHTML clean-up (v3 engine: backend/engine.py)
Step-by-step Medical EPUB Translator (English -> Myanmar)
Preserves HTML structure, tables, figures, annotations, and supports
bilingual medical terminology + resumable chapter checkpoints.
"""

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
    json_mode: bool = False,
) -> str:
    """Call Gemini, an OpenAI-compatible provider, or offline Hy-MT3 (Ollama), with retry on 429/503.
    json_mode asks Gemini for a JSON answer (the v3 engine sends and expects JSON)."""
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
                    response_mime_type="application/json" if json_mode else None,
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
