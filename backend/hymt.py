"""
Offline translation with Tencent Hy-MT3 1.8B running in the local Ollama app.

Hy-MT3 is a small dedicated translation model (8K context, no system prompt),
so instead of sending whole HTML chunks with a long system prompt we translate
one block (paragraph, heading, list item, caption) at a time using Tencent's
recommended prompt template. Tables, code and references stay in English.
"""

import json
import re
import threading
from typing import Callable, Optional

import requests
from bs4 import BeautifulSoup, NavigableString, Tag

OLLAMA_URL = "http://127.0.0.1:11434"
HYMT_PULL_NAME = "hf.co/tencent/Hy-MT3-1.8B-GGUF:Q4_K_M"

LANG_NAMES = {"my": "Burmese", "hi": "Hindi", "en": "English", "zh": "Chinese"}

# Many books (Calibre/InDesign exports) put paragraphs in <div class="..."> instead of <p>,
# so every innermost text container counts as a paragraph.
BLOCK_TAGS = {"p", "li", "h1", "h2", "h3", "h4", "h5", "h6", "figcaption", "dt", "dd", "blockquote", "caption",
              "div", "section", "article", "aside", "header", "footer"}
KEEP_ENGLISH_PARENTS = {"table", "pre", "code", "script", "style", "svg", "math"}

SAMPLING = {
    "temperature": 0.7,
    "top_p": 0.6,
    "top_k": 20,
    "repeat_penalty": 1.05,
    # Ollama reserves num_ctx for each parallel slot (OLLAMA_NUM_PARALLEL=6 in launch.sh), so keep it modest.
    # A block is at most ~2500 characters, so 4096 tokens covers the prompt plus the Burmese answer.
    "num_ctx": 4096,
    "num_predict": 3000,
}

_model_cache = {"name": None}
_model_lock = threading.Lock()


class OllamaNotReady(RuntimeError):
    pass


def is_hymt(model_name: str) -> bool:
    return "hy-mt" in (model_name or "").lower()


# ---------------------------------------------------------------- Ollama status

def _list_models() -> list:
    try:
        r = requests.get(f"{OLLAMA_URL}/api/tags", timeout=5)
        r.raise_for_status()
        return [m.get("name", "") for m in r.json().get("models", [])]
    except requests.exceptions.ConnectionError:
        raise OllamaNotReady(
            "Ollama is not running. Open the Ollama app (in Applications) and try again."
        )


def find_hymt_model() -> Optional[str]:
    names = _list_models()
    for want in ("hy-mt3", "hy-mt2", "hy-mt"):
        for n in names:
            if want in n.lower():
                return n
    return None


def status() -> dict:
    try:
        model = find_hymt_model()
    except OllamaNotReady as e:
        return {"ollama_running": False, "model": None, "message": str(e)}
    if model:
        return {"ollama_running": True, "model": model, "message": f"Ready: {model}"}
    return {
        "ollama_running": True,
        "model": None,
        "message": "Ollama is running, but Hy-MT3 is not downloaded yet (about 1.35 GB).",
    }


def resolve_model() -> str:
    with _model_lock:
        if _model_cache["name"]:
            return _model_cache["name"]
        model = find_hymt_model()
        if not model:
            raise OllamaNotReady(
                "Hy-MT3 is not downloaded yet. Click 'Download Hy-MT3' in the app first."
            )
        _model_cache["name"] = model
        return model


def pull_model(progress: Callable[[int, str], None]) -> str:
    """Download Hy-MT3 into Ollama, reporting percent progress."""
    _list_models()  # raises if Ollama is not running
    with requests.post(
        f"{OLLAMA_URL}/api/pull", json={"model": HYMT_PULL_NAME, "stream": True}, stream=True, timeout=None
    ) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            if not line:
                continue
            ev = json.loads(line)
            if ev.get("error"):
                raise RuntimeError(ev["error"])
            total, done = ev.get("total"), ev.get("completed")
            pct = int(done * 100 / total) if total and done else None
            progress(pct if pct is not None else -1, ev.get("status", ""))
    with _model_lock:
        _model_cache["name"] = None
    return resolve_model()


# ---------------------------------------------------------------- translation

def ollama_chat(prompt: str, system_prompt: str = "", model: Optional[str] = None) -> str:
    model = model or resolve_model()
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})
    last = None
    for _ in range(3):
        try:
            r = requests.post(
                f"{OLLAMA_URL}/api/chat",
                json={"model": model, "messages": messages, "stream": False, "options": SAMPLING, "keep_alive": "30m"},
                timeout=900,
            )
            if r.status_code == 404:
                with _model_lock:
                    _model_cache["name"] = None
                raise OllamaNotReady("Hy-MT3 model not found in Ollama. Click 'Download Hy-MT3' first.")
            r.raise_for_status()
            return r.json().get("message", {}).get("content", "")
        except requests.exceptions.ConnectionError:
            raise OllamaNotReady("Lost connection to Ollama. Make sure the Ollama app is open.")
        except requests.exceptions.Timeout as e:
            last = e
    raise last


def _build_prompt(text: str, target_language: str, bilingual_terms: bool, custom_notes: str) -> str:
    lang = LANG_NAMES.get(target_language, "Burmese")
    rules = []
    if lang == "Burmese":
        # Tested: with this line Hy-MT3 keeps one consistent register and translates more accurately.
        rules.append("Use formal written Burmese (literary style, sentences ending in သည်၊ ၏၊ ပါသည်), not spoken style (တယ်၊ ရဲ့).")
    rules += [
        "Keep every HTML tag (such as <b>, <i>, <sup>, <a ...>, <span ...>) exactly as it is and only translate the words between tags.",
        "Keep drug names, CD markers (CD34, CD45), gene symbols, fluorochromes, lab units and abbreviations in English.",
        "Keep citations such as [1, 2] or (Smith et al., 2023) unchanged.",
    ]
    if bilingual_terms:
        rules.append(f"For key medical terms, write the {lang} term followed by the original English term in parentheses.")
    if custom_notes.strip():
        rules.append(custom_notes.strip())
    return (
        f"Translate the following text into {lang}. "
        + " ".join(rules)
        + " Note that you only need to output the translated result without any additional explanation:\n\n"
        + text
    )


def _clean(out: str) -> str:
    out = out.strip()
    out = re.sub(r"```(?:html|xhtml|xml)?\s*", "", out).replace("```", "")
    out = re.sub(r"[一-鿿぀-ヿ]+", "", out)  # stray Chinese/Japanese
    return out.strip()


def _translatable_blocks(soup) -> list:
    blocks = []
    for tag in soup.find_all(BLOCK_TAGS):
        if any(p.name in KEEP_ENGLISH_PARENTS for p in tag.parents if isinstance(p, Tag)):
            continue
        if tag.find(BLOCK_TAGS):  # translate only the innermost blocks
            continue
        text = tag.get_text(" ", strip=True)
        if not re.search(r"[A-Za-z]{2,}", text):
            continue
        # Already Burmese (e.g. a half-translated book fed in again): leave it, even if it has English terms in brackets.
        if len(re.findall(r"[\u1000-\u109f]", text)) > len(re.findall(r"[A-Za-z]", text)):
            continue
        blocks.append(tag)
    return blocks


def _replace_contents(tag: Tag, new_html: str) -> None:
    frag = BeautifulSoup(new_html, "html.parser")
    if not frag.get_text(strip=True):
        return
    # If the model mangled the tags badly, fall back to plain text.
    if len(frag.find_all(True)) > 2 * len(tag.find_all(True)) + 2:
        frag = BeautifulSoup("", "html.parser")
        frag.append(NavigableString(BeautifulSoup(new_html, "html.parser").get_text()))
    tag.clear()
    for child in list(frag.contents):
        tag.append(child)


def translate_html_chunk(
    chunk_html: str,
    target_language: str = "my",
    bilingual_terms: bool = True,
    custom_notes: str = "",
    max_block_chars: int = 2500,
) -> str:
    soup = BeautifulSoup(chunk_html, "html.parser")
    model = resolve_model()
    for tag in _translatable_blocks(soup):
        inner = tag.decode_contents().strip()
        inner_parts = [inner]
        if len(inner) > max_block_chars:
            # Long paragraph: send groups of whole sentences (about 1500 characters each), not one sentence per request.
            inner_parts, cur = [], ""
            for sent in re.split(r"(?<=[.!?])\s+", inner):
                if cur and len(cur) + len(sent) > 1500:
                    inner_parts.append(cur)
                    cur = sent
                else:
                    cur = (cur + " " + sent).strip()
            if cur:
                inner_parts.append(cur)
        outs = []
        for part in inner_parts:
            if not part.strip():
                continue
            outs.append(_clean(ollama_chat(_build_prompt(part, target_language, bilingual_terms, custom_notes), model=model)))
        _replace_contents(tag, " ".join(o for o in outs if o))
    return str(soup)
