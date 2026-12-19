"""
Medical EPUB Translator — v3 translation engine.

The best of both earlier apps, plus new ideas:
  * paragraph-precise: every innermost text block (p, div, li, headings, captions …) is one unit,
    sent in small JSON batches, so a problem costs one paragraph, never a whole page   (from v2)
  * fast: batches from the whole book run in parallel, 6 at a time                     (from v1)
  * resumable: every finished paragraph is cached on disk; pause, quit, or crash and
    it carries on where it stopped (and identical paragraphs are only paid for once)    (v1, finer)
  * checked: each paragraph must keep its exact markup (tags + attributes); a damaged one
    is retried alone, then kept in English; numbers (doses, ranges) are cross-checked     (from v2)
  * book memory: before translating, the key terms of the book are translated once and
    then used identically in every chapter; your own glossary always wins                (new)
  * study edition: optional English + Myanmar EPUB, each paragraph followed by its
    translation, for teaching                                                            (new)
  * the reader's chapter list (TOC) is translated too, references/index stay English     (v1 + v2)
The original EPUB is never modified: the output is a copy with only text documents replaced.
"""

from __future__ import annotations

import hashlib
import html as htmllib
import json
import os
import re
import threading
import time
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from html.entities import name2codepoint
from posixpath import dirname, join as pjoin, normpath
from typing import Callable, Optional
from urllib.parse import unquote

from lxml import etree

from backend import hymt
from backend.epub_translator import _call_llm

XHTML = "http://www.w3.org/1999/xhtml"
EPUB_NS = "http://www.idpf.org/2007/ops"
DC_NS = "http://purl.org/dc/elements/1.1/"

LANGS = {
    "my": "Myanmar (Burmese)", "en": "English", "hi": "Hindi", "th": "Thai", "zh": "Chinese (Simplified)",
    "ja": "Japanese", "ko": "Korean", "vi": "Vietnamese", "fr": "French", "de": "German", "es": "Spanish",
}
BLOCKS = {"p", "li", "h1", "h2", "h3", "h4", "h5", "h6", "div", "dt", "dd", "blockquote", "figcaption",
          "caption", "section", "article", "aside", "header", "footer", "summary", "td", "th"}
KEEP = {"script", "style", "pre", "code", "svg", "math", "noscript", "template"}
REF_HEADING = re.compile(r"^\s*(references|bibliography|further\s+reading|suggested\s+reading|index|"
                         r"selected\s+references|literature\s+cited)\s*$", re.I)
NUM_RE = re.compile(r"(?<![A-Za-z0-9])\d+(?:[.,]\d+)*(?![A-Za-z0-9])")
MY_DIGITS = str.maketrans("\u1040\u1041\u1042\u1043\u1044\u1045\u1046\u1047\u1048\u1049", "0123456789")
STOP = set("""a an the and or of in on at to for with by from as is are was were be been being this that these
those it its into over under about after before between during within without than then there their they them
we you your our he she his her him which who whom whose what when where why how not no nor but if so such can
could may might must shall should will would do does did done have has had having more most less least many
much some any each other another all both either neither one two three first second also very same own only
just even still yet however therefore thus because while although though upon via per i me my mine us chapter
figure table page fig see shown show shows used use using may include including includes""".split())

BILINGUAL_CSS = (".mte-my{display:block;margin-top:.3em;color:#0c4a6e;font-style:normal;}"
                 "li .mte-my,td .mte-my,th .mte-my{margin-top:.15em;}"
                 "h1 .mte-my,h2 .mte-my,h3 .mte-my,h4 .mte-my{font-size:.85em;}")


@dataclass
class Settings:
    provider: str = "gemini"            # gemini | openai (any OpenAI-compatible, e.g. OpenRouter) | hymt
    model: str = "gemini-3.8-flash"
    api_key: str = ""
    base_url: str = ""
    target: str = "my"
    bilingual_terms: bool = True        # Burmese term (English term) for key medical terms
    formal: bool = True                 # formal written Burmese
    skip_references: bool = True
    translate_tables: bool = False
    study_edition: bool = False         # also write the English + Myanmar EPUB
    book_memory: bool = True            # term pass before translating
    glossary: str = ""                  # "term = translation" per line; always wins
    notes: str = ""                     # extra instructions
    workers: int = 6

    def signature(self) -> str:
        """What changes a translation (so the cache is only reused when it would come out the same)."""
        keep = {k: getattr(self, k) for k in ("provider", "model", "target", "bilingual_terms", "formal", "notes")}
        return hashlib.sha1(json.dumps(keep, sort_keys=True).encode()).hexdigest()[:12]


class Paused(Exception):
    pass


# ---------------------------------------------------------------- small helpers

def _local(el) -> str:
    return etree.QName(el).localname.lower() if isinstance(el.tag, str) else ""


def _text(el) -> str:
    return " ".join("".join(el.itertext()).split())


def _is_burmese(text: str) -> bool:
    return len(re.findall(r"[\u1000-\u109f]", text)) > len(re.findall(r"[A-Za-z]", text))


def _numbers(text: str) -> Counter:
    out = []
    for tok in NUM_RE.findall(text.translate(MY_DIGITS)):
        out.append(tok.replace(",", "") if re.fullmatch(r"\d{1,3}(,\d{3})+", tok) else tok)
    return Counter(out)


_ENTITY = re.compile(r"&([A-Za-z][A-Za-z0-9]*);")


def _fix_entities(s: str) -> str:
    def rep(m):
        name = m.group(1)
        if name in ("amp", "lt", "gt", "quot", "apos"):
            return m.group(0)
        cp = name2codepoint.get(name)
        return chr(cp) if cp else m.group(0)
    return _ENTITY.sub(rep, s)


_XMLNS = re.compile(r'\s+xmlns(:\w+)?="[^"]*"')


def inner_xml(el) -> str:
    """The element's content as an XHTML fragment, without repeated namespace declarations."""
    parts = [htmllib.escape(el.text, quote=False)] if el.text else []
    for child in el:
        parts.append(etree.tostring(child, encoding="unicode", with_tail=True))
    return _XMLNS.sub("", "".join(parts))


def _parse_fragment(fragment: str):
    wrapper = f'<root xmlns="{XHTML}" xmlns:epub="{EPUB_NS}">{_fix_entities(fragment.strip())}</root>'
    return etree.fromstring(wrapper.encode("utf-8"), etree.XMLParser(recover=False, resolve_entities=False))


def _skeleton(root) -> list:
    sig = []
    for el in root.iter():
        if el is root or not isinstance(el.tag, str):
            continue
        attrs = tuple(sorted((etree.QName(k).localname, v) for k, v in el.attrib.items()))
        sig.append((_local(el), attrs))
    return sig


def check_fragment(source: str, translated: str):
    """(ok, reason). The translation must parse and keep exactly the same tags and attributes."""
    try:
        t = _parse_fragment(translated)
    except etree.XMLSyntaxError:
        return False, "broken markup"
    s = _parse_fragment(source)
    if _skeleton(s) != _skeleton(t):
        return False, "markup changed"
    s_len, t_len = len(_text(s)), len(_text(t))
    if s_len > 120 and t_len < 0.35 * s_len:
        return False, "text cut short"
    if not t_len and s_len:
        return False, "empty"
    return True, ""


def set_inner(el, fragment: str) -> None:
    root = _parse_fragment(fragment)
    el.text = root.text
    for c in list(el):
        el.remove(c)
    for c in list(root):
        el.append(c)


def _xml_parser():
    return etree.XMLParser(recover=True, resolve_entities=False, huge_tree=True, remove_blank_text=False)


# ---------------------------------------------------------------- reading the book

@dataclass
class Unit:
    doc: str          # zip path of the document
    idx: int          # position among the document's units
    source: str       # XHTML fragment
    kind: str = "body"  # body | toc


@dataclass
class Book:
    path: str
    opf_path: str = ""
    title: str = ""
    docs: list = field(default_factory=list)          # spine order of XHTML documents
    nav_docs: set = field(default_factory=set)
    ncx_path: str = ""
    skipped_refs: list = field(default_factory=list)


def read_book(path: str) -> Book:
    book = Book(path=path)
    with zipfile.ZipFile(path) as z:
        names = set(z.namelist())
        cont = etree.fromstring(z.read("META-INF/container.xml"), _xml_parser())
        rf = [e.get("full-path") for e in cont.iter() if isinstance(e.tag, str) and _local(e) == "rootfile"]
        if not rf or rf[0] not in names:
            raise ValueError("This EPUB has no package file (OPF).")
        book.opf_path = rf[0]
        opf = etree.fromstring(z.read(book.opf_path), _xml_parser())
        base = dirname(book.opf_path)
        manifest, spine = {}, []
        for e in opf.iter():
            if not isinstance(e.tag, str):
                continue
            t = _local(e)
            if t == "item" and e.get("href") and e.get("id"):
                p = normpath(pjoin(base, unquote(e.get("href")))) if base else normpath(unquote(e.get("href")))
                manifest[e.get("id")] = (p, e.get("media-type", ""), e.get("properties", ""))
            elif t == "itemref":
                spine.append(e.get("idref"))
            elif t == "title" and not book.title:
                book.title = (e.text or "").strip()
        for i in spine:
            if i in manifest and manifest[i][0] in names and "html" in manifest[i][1]:
                if manifest[i][0] not in book.docs:
                    book.docs.append(manifest[i][0])
        for p, mt, props in manifest.values():
            if "nav" in props.split() and p in names:
                book.nav_docs.add(p)
                if p not in book.docs:
                    book.docs.append(p)
            if mt == "application/x-dtbncx+xml" and p in names:
                book.ncx_path = p
    return book


def _is_reference_doc(body) -> bool:
    for h in body.iter():
        if isinstance(h.tag, str) and _local(h) in ("h1", "h2", "h3"):
            return bool(REF_HEADING.match(_text(h)))
    items = [e for e in body.iter() if isinstance(e.tag, str) and _local(e) in ("p", "li", "div")
             and not any(isinstance(c.tag, str) and _local(c) in BLOCKS for c in e)][:20]
    if len(items) < 5:
        return False
    cites = sum(1 for e in items if re.search(r"\b(et al\.|doi:|pp\.|Vol\.|PMID)", _text(e))
                or re.match(r"^\s*\d+\.\s+[A-Z][a-z]+", _text(e)))
    return cites / len(items) >= 0.5


def collect_units(root, settings: Settings, is_nav: bool):
    """Innermost text blocks of the body, in document order (TOC links for the nav document)."""
    body = next((e for e in root.iter() if isinstance(e.tag, str) and _local(e) == "body"), None)
    if body is None:
        return [], False
    if is_nav:
        units = [a for a in body.iter() if isinstance(a.tag, str) and _local(a) == "a" and _text(a)
                 and re.search(r"[A-Za-z]{2,}", _text(a)) and not _is_burmese(_text(a))]
        return units, False
    if settings.skip_references and _is_reference_doc(body):
        return [], True
    keep = set(KEEP)
    blocks = set(BLOCKS)
    if not settings.translate_tables:
        keep.add("table")
        blocks -= {"td", "th"}
    units = []
    for el in body.iter():
        if not isinstance(el.tag, str) or _local(el) not in blocks:
            continue
        if any(isinstance(a.tag, str) and _local(a) in keep for a in el.iterancestors()):
            continue
        if any(isinstance(d.tag, str) and _local(d) in blocks and _text(d) for d in el.iterdescendants()):
            continue
        if any(isinstance(d.tag, str) and _local(d) in ("math", "svg") for d in el.iterdescendants()):
            continue                     # MathML/SVG inside a paragraph: leave it exactly as it is
        t = _text(el)
        if not re.search(r"[A-Za-z]{2,}", t) or _is_burmese(t):
            continue
        units.append(el)
    return units, False


# ---------------------------------------------------------------- book memory (consistent terms)

def parse_glossary(raw: str) -> dict:
    out = {}
    for line in (raw or "").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        m = re.split(r"\s*(?:=>|->|=|→|\t)\s*", line, maxsplit=1)
        if len(m) == 2 and m[0].strip() and m[1].strip():
            out[m[0].strip()] = m[1].strip()
    return out


def candidate_terms(texts: list, limit: int = 220) -> list:
    """Frequent multi-word and specialist terms (the vocabulary a book keeps repeating)."""
    counts = Counter()
    for t in texts:
        words = re.findall(r"[A-Za-z][A-Za-z\-']+", t)
        for n in (1, 2, 3):
            for i in range(len(words) - n + 1):
                gram = words[i:i + n]
                if gram[0].lower() in STOP or gram[-1].lower() in STOP:
                    continue
                if n == 1 and (len(gram[0]) < 6 or gram[0].lower() in STOP):
                    continue
                counts[" ".join(w.lower() if not w.isupper() else w for w in gram)] += 1
    scored = [(c * (1 + 0.8 * (len(k.split()) - 1)), k, c) for k, c in counts.items() if c >= 3]
    scored.sort(reverse=True)
    chosen = []
    for _, k, c in scored:
        # drop a shorter term when a longer one containing it is just as frequent
        if any(k in longer and counts[longer] >= 0.8 * c for longer in chosen):
            continue
        chosen.append(k)
        if len(chosen) >= limit:
            break
    return chosen


def build_book_memory(texts: list, settings: Settings, title: str) -> dict:
    if settings.provider == "hymt" or settings.target == "en":
        return {}
    cands = candidate_terms(texts)
    if not cands:
        return {}
    lang = LANGS.get(settings.target, settings.target)
    system = (f"You are the terminology editor for a translation of the book \"{title}\" into {lang}. "
              f"From the candidate list, choose up to 150 subject-specific terms whose translation must stay identical "
              f"throughout the book (medical, scientific, psychological or technical concepts, named conditions, tests, "
              f"cell types, drug classes). Skip everyday words. Give each the standard {lang} term used in professional "
              f"textbooks" + ("; where professionals normally keep the English (e.g. CD34, PCR, drug names), keep it in English" if settings.target == "my" else "")
              + ". Return only a JSON object mapping the English term to its translation.")
    raw = _call_llm(json.dumps({"candidates": cands}, ensure_ascii=False), system, settings.api_key, settings.model,
                    settings.provider, settings.base_url, json_mode=True)
    data = _parse_json(raw, want=dict)
    if not isinstance(data, dict):
        return {}
    return {str(k).strip(): str(v).strip() for k, v in data.items() if str(k).strip() and str(v).strip()}


# ---------------------------------------------------------------- the translator calls

def _parse_json(raw: str, want=list):
    raw = (raw or "").strip()
    raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.I)
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        o, c = ("[", "]") if want is list else ("{", "}")
        a, b = raw.find(o), raw.rfind(c)
        if a >= 0 and b > a:
            try:
                return json.loads(raw[a:b + 1])
            except json.JSONDecodeError:
                return None
    return None


def _system_prompt(settings: Settings, title: str) -> str:
    lang = LANGS.get(settings.target, settings.target)
    rules = [
        f"You are an expert translator of medical, scientific and academic books into {lang}, writing for "
        f"physicians, scientists and students.",
        "Translate faithfully and completely: never summarise, shorten, explain, add advice or omit anything. "
        "Preserve clinical meaning, negation, uncertainty, warnings, doses, units, ranges and every number.",
        "Each item is an XHTML fragment. Keep every tag and attribute exactly as given, in the same order; "
        "translate only the human-readable text between tags.",
        "Keep in English: drug names, gene and protein symbols (BCR::ABL1, FLT3), CD markers (CD34), "
        "fluorochromes, chemical formulas, lab units (mg/dL, ×10⁹/L), standard abbreviations (ECG, MRI, WHO), "
        "citations such as [12] or (Smith et al., 2020), and URLs.",
    ]
    if settings.target == "my" and settings.formal:
        rules.append("Write formal written Burmese (literary style ending in သည်၊ ၏၊ ပါသည်), never spoken "
                     "style (တယ်၊ ရဲ့), and keep the same register throughout.")
    if settings.bilingual_terms and settings.target != "en":
        rules.append(f"For key specialist terms, write the {lang} term followed by the English term in "
                     f"parentheses the first time it appears in an item.")
    if settings.notes.strip():
        rules.append("Additional instructions from the editor: " + settings.notes.strip())
    rules.append("Return exactly one JSON array of strings: the translations, in the same order and the same "
                 "number as the input items. No markdown fences, no commentary.")
    return f'Book: "{title}".\n' + "\n".join("- " + r for r in rules)


def _relevant_terms(memory: dict, texts: list, limit: int = 40) -> dict:
    blob = " ".join(texts).lower()
    hits = {k: v for k, v in memory.items() if k.lower() in blob}
    return dict(list(sorted(hits.items(), key=lambda kv: -len(kv[0])))[:limit])


def translate_batch(items: list, settings: Settings, title: str, context: str, memory: dict) -> list:
    """Translate fragments; returns a list of the same length (None where the provider gave nothing usable)."""
    if settings.provider == "hymt":
        out = []
        for frag in items:
            terms = _relevant_terms(memory, [frag], 12)
            notes = settings.notes
            if terms:
                notes = (notes + " " if notes else "") + "Use these translations: " + "; ".join(
                    f"{k} is translated as {v}" for k, v in terms.items()) + "."
            prompt = hymt._build_prompt(frag, settings.target, settings.bilingual_terms, notes)
            out.append(hymt._clean(hymt.ollama_chat(prompt)))
        return out
    payload = {"context": context, "items": items}
    terms = _relevant_terms(memory, items)
    if terms:
        payload["glossary (use exactly)"] = terms
    raw = _call_llm(json.dumps(payload, ensure_ascii=False), _system_prompt(settings, title), settings.api_key,
                    settings.model, settings.provider, settings.base_url, json_mode=True)
    data = _parse_json(raw)
    if isinstance(data, dict):
        data = data.get("translations") or data.get("items")
    if not isinstance(data, list) or len(data) != len(items):
        return [None] * len(items) if len(items) > 1 else [_parse_single(raw)]
    return [d if isinstance(d, str) else None for d in data]


def _parse_single(raw: str):
    d = _parse_json(raw)
    if isinstance(d, list) and len(d) == 1 and isinstance(d[0], str):
        return d[0]
    raw = (raw or "").strip()
    return raw if raw and not raw.startswith("[") else None


# ---------------------------------------------------------------- the whole book

class Cache:
    """Finished paragraphs, one JSON line each: resume after a pause or crash, pay once for repeats."""

    def __init__(self, path: str, signature: str):
        self.path, self.sig, self.lock = path, signature, threading.Lock()
        self.data = {}
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                for line in f:
                    try:
                        k, v = json.loads(line)
                        self.data[k] = v
                    except (ValueError, TypeError):
                        continue

    def key(self, fragment: str) -> str:
        return hashlib.sha1((self.sig + "\0" + fragment).encode("utf-8")).hexdigest()

    def get(self, fragment):
        return self.data.get(self.key(fragment))

    def put(self, fragment, translated):
        k = self.key(fragment)
        with self.lock:
            self.data[k] = translated
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps([k, translated], ensure_ascii=False) + "\n")


def _batches(units: list, max_items: int, max_chars: int):
    cur, size = [], 0
    for u in units:
        n = len(u.source)
        if cur and (len(cur) >= max_items or size + n > max_chars or cur[0].doc != u.doc):
            yield cur
            cur, size = [], 0
        cur.append(u)
        size += n
    if cur:
        yield cur


def estimate(path: str, settings: Settings) -> dict:
    book = read_book(path)
    words = paras = 0
    chapters = 0
    with zipfile.ZipFile(path) as z:
        for d in book.docs:
            root = etree.fromstring(z.read(d), _xml_parser())
            if root is None:
                continue
            units, _refs = collect_units(root, settings, d in book.nav_docs)
            if units:
                chapters += 1
            paras += len(units)
            words += sum(len(_text(u).split()) for u in units)
    return {"title": book.title, "chapters": chapters, "paragraphs": paras, "words": words}


def translate_book(path: str, out_path: str, settings: Settings, work_dir: str,
                   progress: Callable[[dict], None] = lambda s: None,
                   stop: Optional[threading.Event] = None) -> dict:
    """Translate the EPUB at `path` into `out_path` (and `out_path` with _study before .epub when asked)."""
    stop = stop or threading.Event()
    t0 = time.time()
    book = read_book(path)
    title = book.title or os.path.splitext(os.path.basename(path))[0]
    warnings: dict = {}
    wlock = threading.Lock()

    def warn(doc, msg):
        with wlock:
            warnings.setdefault(os.path.basename(doc), []).append(msg)

    # 1. read every document and collect its paragraphs
    trees, units_by_doc, all_units = {}, {}, []
    with zipfile.ZipFile(path) as z:
        for d in book.docs:
            try:
                root = etree.fromstring(z.read(d), _xml_parser())
            except (etree.XMLSyntaxError, KeyError, ValueError):
                root = None
            if root is None:
                warn(d, "Could not read this page; left unchanged.")
                continue
            els, refs = collect_units(root, settings, d in book.nav_docs)
            if refs:
                book.skipped_refs.append(d)
            trees[d] = root
            units_by_doc[d] = els
            for i, el in enumerate(els):
                all_units.append(Unit(d, i, inner_xml(el), "toc" if d in book.nav_docs else "body"))
        ncx = etree.fromstring(z.read(book.ncx_path), _xml_parser()) if book.ncx_path else None
    ncx_labels = []
    if ncx is not None:
        ncx_labels = [e for e in ncx.iter() if isinstance(e.tag, str) and _local(e) == "text"
                      and (e.text or "").strip() and re.search(r"[A-Za-z]{2,}", e.text or "")]
        for i, e in enumerate(ncx_labels):
            all_units.append(Unit(book.ncx_path, i, htmllib.escape(e.text.strip(), quote=False), "ncx"))
    total = len(all_units)
    if not total:
        raise ValueError("No English text to translate was found in this EPUB.")
    words_total = sum(len(re.sub(r"<[^>]+>", " ", u.source).split()) for u in all_units)

    os.makedirs(os.path.join(work_dir, "cache"), exist_ok=True)
    os.makedirs(os.path.join(work_dir, "memory"), exist_ok=True)
    stem = re.sub(r"[^\w.-]+", "_", os.path.splitext(os.path.basename(path))[0])[:80]
    cache = Cache(os.path.join(work_dir, "cache", f"{stem}.{settings.target}.jsonl"), settings.signature())

    # 2. book memory: the book's key terms, translated once
    mem_path = os.path.join(work_dir, "memory", f"{stem}.{settings.target}.json")
    memory = {}
    if os.path.exists(mem_path):
        try:
            memory = json.load(open(mem_path, encoding="utf-8"))
        except (OSError, ValueError):
            memory = {}
    if settings.book_memory and not memory:
        progress({"stage": "Learning the book's key terms…", "done": 0, "total": total})
        try:
            memory = build_book_memory([re.sub(r"<[^>]+>", " ", u.source) for u in all_units], settings, title)
            with open(mem_path, "w", encoding="utf-8") as f:
                json.dump(memory, f, ensure_ascii=False, indent=1)
        except Exception as e:  # the book still translates without it
            warn("book", f"Book memory skipped: {e}")
    memory.update(parse_glossary(settings.glossary))   # the user's own glossary always wins

    # 3. translate, in parallel batches, paragraph-checked
    results = {}
    todo = []
    for u in all_units:
        hit = cache.get(u.source)
        if hit is not None:
            results[(u.doc, u.kind, u.idx)] = hit
        else:
            todo.append(u)
    done = [total - len(todo)]
    lock = threading.Lock()
    heading_of = {}
    for d, els in units_by_doc.items():
        h = next((_text(e) for e in els if _local(e) in ("h1", "h2", "h3")), "")
        heading_of[d] = h

    def report(stage=None):
        el = time.time() - t0
        new_done = done[0] - (total - len(todo))
        rate = new_done / el if el > 0 and new_done else 0
        left = (total - done[0]) / rate if rate else None
        progress({"stage": stage or "Translating…", "done": done[0], "total": total,
                  "eta": int(left) if left else None})

    def run(batch):
        if stop.is_set():
            raise Paused()
        ctx = f"Chapter: {heading_of.get(batch[0].doc) or os.path.basename(batch[0].doc)}"
        if batch[0].kind != "body":
            ctx = "These are entries of the book's table of contents."
        sources = [u.source for u in batch]
        try:
            outs = translate_batch(sources, settings, title, ctx, memory)
        except Exception as e:
            if len(batch) == 1:
                raise
            warn(batch[0].doc, f"A batch failed ({str(e)[:80]}); retrying paragraph by paragraph.")
            outs = [None] * len(batch)
        for u, out in zip(batch, outs):
            ok, why = _judge(u.source, out)
            if not ok or why:                    # damaged, or a number went missing: one more try, alone
                try:
                    again = translate_batch([u.source], settings, title, ctx, memory)[0]
                    ok2, why2 = _judge(u.source, again)
                    if ok2 and (not why2 or not ok):
                        out, ok, why = again, ok2, why2
                except Exception as e:
                    if not ok:
                        why = str(e)[:80]
            if not ok:
                warn(u.doc, f"Paragraph {u.idx + 1} kept in English ({why}): “{_snippet(u.source)}”")
                out = u.source
            else:
                if why:
                    warn(u.doc, f"Paragraph {u.idx + 1}: {why} in “{_snippet(u.source)}”")
                cache.put(u.source, out)
            results[(u.doc, u.kind, u.idx)] = out
        with lock:
            done[0] += len(batch)
        report()

    small = settings.provider == "hymt"
    batches = list(_batches(todo, 1 if small else 8, 3500))
    report("Translating…")
    paused = False
    with ThreadPoolExecutor(max_workers=max(1, settings.workers)) as pool:
        futs = [pool.submit(run, b) for b in batches]
        for f in as_completed(futs):
            try:
                f.result()
            except Paused:
                paused = True
            except Exception as e:
                stop.set()
                for g in futs:
                    g.cancel()
                raise RuntimeError(f"Translation stopped: {e}") from e
    if paused or stop.is_set():
        raise Paused()

    # 4. write the Myanmar edition (and the study edition)
    progress({"stage": "Building the translated EPUB…", "done": total, "total": total})
    lang = settings.target
    outputs = {"translated": out_path}
    study_path = out_path[:-5] + "_study.epub" if settings.study_edition else None
    _write_edition(book, trees, units_by_doc, ncx_labels, results, out_path, lang, study=False, title=title)
    if study_path:
        with zipfile.ZipFile(path) as z:   # fresh copies of the documents for the bilingual edition
            trees2 = {d: etree.fromstring(z.read(d), _xml_parser()) for d in trees}
            ncx2 = etree.fromstring(z.read(book.ncx_path), _xml_parser()) if book.ncx_path else None
        units2 = {d: collect_units(trees2[d], settings, d in book.nav_docs)[0] for d in trees2}
        labels2 = [e for e in ncx2.iter() if isinstance(e.tag, str) and _local(e) == "text"
                   and (e.text or "").strip() and re.search(r"[A-Za-z]{2,}", e.text or "")] if ncx2 is not None else []
        _write_edition(book, trees2, units2, labels2, results, study_path, lang, study=True, title=title)
        outputs["study"] = study_path

    qa_path = out_path + ".qa.json"
    if book.skipped_refs:
        for d in book.skipped_refs:
            warnings.setdefault(os.path.basename(d), []).insert(0, "References/Index kept in English")
    with open(qa_path, "w", encoding="utf-8") as f:
        json.dump(warnings, f, ensure_ascii=False, indent=1)
    flagged = sum(1 for v in warnings.values() for m in v if "kept in English (" in m or "check number" in m)
    return {"outputs": outputs, "paragraphs": total, "words": words_total, "seconds": round(time.time() - t0, 1),
            "warnings": flagged, "terms": len(memory), "title": title}


def _judge(source: str, out):
    """(usable, note): usable=False means keep the English; a note on a usable one is a number to check."""
    if not out:
        return False, "no answer"
    ok, why = check_fragment(source, out)
    if not ok:
        return False, why
    miss = _numbers(re.sub(r"<[^>]+>", " ", source)) - _numbers(re.sub(r"<[^>]+>", " ", out))
    return True, ("check number(s) " + ", ".join(sorted(miss)[:6])) if miss else ""


def _snippet(fragment: str, n: int = 60) -> str:
    t = " ".join(re.sub(r"<[^>]+>", " ", fragment).split())
    return t[:n] + ("…" if len(t) > n else "")


def _strip_ids(fragment: str) -> str:
    return re.sub(r'\s(?:id|xml:id)="[^"]*"', "", fragment)


def _write_edition(book: Book, trees, units_by_doc, ncx_labels, results, out_path, lang, study, title):
    replaced = {}
    for d, root in trees.items():
        kind = "toc" if d in book.nav_docs else "body"
        for i, el in enumerate(units_by_doc.get(d, [])):
            tr = results.get((d, kind, i))
            src = inner_xml(el)
            if tr is None or tr == src:
                continue
            try:
                if study:
                    if kind == "toc":
                        set_inner(el, src + " · " + _strip_ids(tr))
                    else:
                        set_inner(el, src + f'<span class="mte-my" lang="{lang}">{_strip_ids(tr)}</span>')
                else:
                    set_inner(el, tr)
            except etree.XMLSyntaxError:
                continue
        html_el = root if _local(root) == "html" else None
        if html_el is not None and not study:
            html_el.set("lang", lang)
            html_el.set("{http://www.w3.org/XML/1998/namespace}lang", lang)
        if study:
            head = next((e for e in root.iter() if isinstance(e.tag, str) and _local(e) == "head"), None)
            if head is not None:
                st = etree.SubElement(head, f"{{{XHTML}}}style")
                st.set("type", "text/css")
                st.text = BILINGUAL_CSS
        replaced[d] = etree.tostring(root.getroottree(), encoding="utf-8", xml_declaration=True)

    with zipfile.ZipFile(book.path) as z:
        opf = etree.fromstring(z.read(book.opf_path), _xml_parser())
        suffix = " (English–မြန်မာ)" if study and lang == "my" else (" (မြန်မာ)" if lang == "my" else f" ({lang})")
        for e in opf.iter():
            if not isinstance(e.tag, str):
                continue
            t = _local(e)
            if t == "title" and e.text and suffix.strip() not in e.text:
                e.text = e.text.strip() + suffix
            elif t == "language":
                e.text = ("en" if study else lang)
            elif t == "identifier" and e.text:
                e.text = e.text.strip() + ("-study" if study else f"-{lang}")
        if study and lang:
            meta = next((e for e in opf.iter() if isinstance(e.tag, str) and _local(e) == "metadata"), None)
            if meta is not None:
                extra = etree.SubElement(meta, f"{{{DC_NS}}}language")
                extra.text = lang
        replaced[book.opf_path] = etree.tostring(opf.getroottree(), encoding="utf-8", xml_declaration=True)
        if book.ncx_path and ncx_labels:
            ncx = ncx_labels[0].getroottree().getroot()
            for i, e in enumerate(ncx_labels):
                tr = results.get((book.ncx_path, "ncx", i))
                if tr:
                    plain = htmllib.unescape(re.sub(r"<[^>]+>", "", tr)).strip()
                    e.text = (e.text.strip() + " · " + plain) if study else plain
            replaced[book.ncx_path] = etree.tostring(ncx.getroottree(), encoding="utf-8", xml_declaration=True)

        tmp = out_path + ".part"
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as out:
            out.writestr(zipfile.ZipInfo("mimetype"), b"application/epub+zip", compress_type=zipfile.ZIP_STORED)
            for info in z.infolist():
                if info.filename == "mimetype" or info.is_dir():
                    continue
                data = replaced.get(info.filename)
                out.writestr(info.filename, data if data is not None else z.read(info.filename),
                             compress_type=zipfile.ZIP_DEFLATED)
    with zipfile.ZipFile(tmp) as chk:
        bad = chk.testzip()
        if bad or chk.namelist()[0] != "mimetype":
            raise RuntimeError("The rebuilt EPUB failed its integrity check.")
    os.replace(tmp, out_path)
