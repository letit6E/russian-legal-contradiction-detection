"""
Чанкование кодексов по частям статей (ч.3.1 ст.18.8 — отдельный чанк).
Единая копия логики, используемая во всех ноутбуках и в пайплайне.
"""

from pathlib import Path
from docx import Document


def parse_docx(path):
    doc = Document(str(path))
    return [p.text.strip() for p in doc.paragraphs if p.text.strip()]


def is_article_header(text):
    t = text.strip().lower()
    return t.startswith("статья ") and any(c.isdigit() for c in t)


def is_chapter_header(text):
    t = text.strip().lower()
    if not any(t.startswith(p) for p in ("глава ", "раздел ", "часть ")):
        return False
    roman = {"i", "ii", "iii", "iv", "v", "vi", "vii", "viii", "ix", "x"}
    words = t.split()
    return any(c.isdigit() for c in t) or (len(words) >= 2 and words[1].rstrip(".") in roman)


def is_part_start(text):
    text = text.strip()
    if not text:
        return False, None
    first = text.split()[0]
    if not (first.endswith(".") or first.endswith(")")):
        return False, None
    num = first[:-1]
    if "." in num:
        parts = num.split(".")
        if len(parts) == 2 and all(p.isdigit() for p in parts):
            return True, first
    elif num.isdigit():
        return True, first
    return False, None


def extract_article_number(text):
    words = text.strip().split()
    if len(words) >= 2 and words[0].lower() == "статья":
        return f"Статья {words[1].rstrip('.')}"
    return text[:50]


def chunk_by_parts(doc_name, paragraphs):
    chunks, article, article_title, part, part_lines = [], None, None, None, []

    def flush():
        if article and part and part_lines:
            chunks.append({
                "doc_name": doc_name,
                "article": article,
                "part": part,
                "text": article_title + "\n" + "\n".join(part_lines),
            })

    for para in paragraphs:
        para = para.strip()
        if not para:
            continue
        if is_chapter_header(para):
            flush(); article = article_title = part = None; part_lines = []; continue
        if is_article_header(para):
            flush(); article = extract_article_number(para); article_title = para
            part = None; part_lines = []; continue
        if article:
            ok, num = is_part_start(para)
            if ok:
                flush(); part = num; part_lines = [para]
            else:
                part_lines.append(para)
    flush()
    return chunks


def load_all_chunks(codes_dir: Path):
    """Чанкует все .docx из папки кодексов. Возвращает список dict-чанков."""
    all_chunks = []
    for fpath in sorted(Path(codes_dir).glob("*.docx")):
        if fpath.name.startswith("~"):
            continue
        all_chunks.extend(chunk_by_parts(fpath.stem, parse_docx(fpath)))
    return all_chunks
