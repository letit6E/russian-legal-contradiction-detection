"""
Генерация таблицы промптов для DeepSeek.

Для каждого чанка (часть статьи кодекса) генерируем промпт,
который просит модель создать 2 фрагмента судебных постановлений:
  - entailment (соответствует норме)
  - contradiction (противоречит норме)

not_related пары формируются позже шаффлингом: entailment/contradiction
от одной статьи используется как negative для другой.

Результат: Excel-файл с колонкой `query` для корпоративной прокачки.
"""

import json
import pandas as pd
from pathlib import Path
from docx import Document


# ── Парсинг и чанкование (копия из ноутбука 03) ─────────────────────

def parse_docx(path):
    doc = Document(str(path))
    return [p.text.strip() for p in doc.paragraphs if p.text.strip()]


def is_article_header(text):
    t = text.strip().lower()
    return t.startswith("статья ") and any(c.isdigit() for c in t)


def is_chapter_header(text):
    t = text.strip().lower()
    prefixes = ("глава ", "раздел ", "часть ")
    if not any(t.startswith(p) for p in prefixes):
        return False
    has_arabic = any(c.isdigit() for c in t)
    roman = {"i", "ii", "iii", "iv", "v", "vi", "vii", "viii", "ix", "x"}
    words = t.split()
    has_roman = len(words) >= 2 and words[1].rstrip(".") in roman
    return has_arabic or has_roman


def is_part_start(text):
    text = text.strip()
    if not text:
        return False, None
    first_word = text.split()[0]
    if not (first_word.endswith(".") or first_word.endswith(")")):
        return False, None
    number_part = first_word[:-1]
    if "." in number_part:
        parts = number_part.split(".")
        if len(parts) == 2 and all(p.isdigit() for p in parts):
            return True, first_word
    elif number_part.isdigit():
        return True, first_word
    return False, None


def extract_article_number(text):
    words = text.strip().split()
    if len(words) >= 2 and words[0].lower() == "статья":
        return f"Статья {words[1].rstrip('.')}"
    return text[:50]


def chunk_by_parts(doc_name, paragraphs):
    chunks = []
    article = article_title = part = None
    part_lines = []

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
            flush()
            article = article_title = part = None
            part_lines = []
            continue
        if is_article_header(para):
            flush()
            article = extract_article_number(para)
            article_title = para
            part = None
            part_lines = []
            continue
        if article:
            ok, num = is_part_start(para)
            if ok:
                flush()
                part = num
                part_lines = [para]
            else:
                part_lines.append(para)
    flush()
    return chunks


# ── Генерация промптов ───────────────────────────────────────────────

PROMPT_TEMPLATE = """\
Ты — юрист-эксперт по российскому законодательству. Тебе дана норма из кодекса. Нужно сгенерировать фрагменты судебных постановлений.

Норма ({doc_name}, {article}, часть {part}):
\"\"\"{chunk_text}\"\"\"

Сгенерируй 2 фрагмента из судебного постановления (1–3 предложения каждый):

1) entailment — фрагмент, который СООТВЕТСТВУЕТ этой норме (суд применяет её правильно)
2) contradiction — фрагмент, который ПРОТИВОРЕЧИТ этой норме (суд применяет её неправильно: неверная квалификация, неправильная санкция, ошибка в ссылке, неверный срок/сумма и т.д.)

Примеры:

Норма: «Жалоба на постановление по делу об административном правонарушении может быть подана в течение десяти дней со дня вручения или получения копии постановления.»
entailment: «Постановление может быть обжаловано в Московский городской суд в течение десяти дней со дня вручения или получения копии постановления.»
contradiction: «Постановление может быть обжаловано в Московский городской суд в течение двадцати дней со дня вручения или получения копии постановления.»

Норма (КоАП, Статья 18.8, часть 3.1): «Нарушение иностранным гражданином режима пребывания в РФ, выразившееся в уклонении от выезда... влечёт наложение штрафа в размере от пяти тысяч до семи тысяч рублей с административным выдворением за пределы РФ.»
entailment: «Признать Зайцева Тимура Рустамовича виновным в совершении административного правонарушения, предусмотренного ч. 3.1 ст. 18.8 КоАП РФ, и назначить ему наказание в виде штрафа в размере пяти тысяч рублей с административным выдворением за пределы РФ.»
contradiction: «Признать Данияра Виктора Руфимовича виновным в совершении административного правонарушения, предусмотренного ч. 3.1 ст. 20.20 КоАП РФ, и назначить ему наказание в виде штрафа в размере десяти тысяч рублей с административным выдворением за пределы РФ.»

Требования:
- Фрагменты должны быть реалистичными, в стиле настоящих судебных постановлений
- Используй вымышленные ФИО и даты
- Каждый фрагмент — 1–3 предложения
- Противоречие должно быть тонким, но конкретным (неверная сумма, срок, номер статьи, квалификация и т.д.)

Ответ строго в JSON (без markdown):
{{"entailment": "...", "contradiction": "..."}}\
"""


def build_queries(chunks_df, max_chunks=500):
    """Формирует DataFrame с колонкой query для DeepSeek."""
    rows = []

    for _, row in chunks_df.iterrows():
        text = row["text"]
        if len(text) < 80:
            continue

        # Обрезаем слишком длинные чанки, чтобы не превышать лимит токенов
        if len(text) > 2000:
            text = text[:2000] + "..."

        prompt = PROMPT_TEMPLATE.format(
            doc_name=row["doc_name"],
            article=row["article"],
            part=row["part"],
            chunk_text=text,
        )

        rows.append({
            "query": prompt,
            "doc_name": row["doc_name"],
            "article": row["article"],
            "part": row["part"],
        })

        if len(rows) >= max_chunks:
            break

    return pd.DataFrame(rows)


# ── Main ─────────────────────────────────────────────────────────────

def main():
    root = Path(__file__).resolve().parent.parent
    docs_dir = root / "data" / "raw" / "Кодексы и инструкции"
    out_dir = root / "data"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Чанкование документов...")
    all_chunks = []
    for fpath in sorted(docs_dir.glob("*.docx")):
        if fpath.name.startswith("~"):
            continue
        paragraphs = parse_docx(fpath)
        all_chunks.extend(chunk_by_parts(fpath.stem, paragraphs))

    df_chunks = pd.DataFrame(all_chunks)
    df_chunks["text_length"] = df_chunks["text"].str.len()
    print(f"Всего чанков: {len(df_chunks)}")

    # Фильтруем слишком короткие чанки
    df_chunks = df_chunks[df_chunks["text_length"] >= 80].copy()
    print(f"После фильтрации (>=80 символов): {len(df_chunks)}")

    # Приоритизируем чанки из КоАП (основной кодекс в датасете)
    koap = df_chunks[df_chunks["doc_name"].str.contains("КоАП")].copy()
    other = df_chunks[~df_chunks["doc_name"].str.contains("КоАП")].copy()

    # КоАП — 60%, остальные — 40%
    n_koap = min(1800, len(koap))
    n_other = min(1200, len(other))
    koap_sample = koap.sample(n=n_koap, random_state=42)
    other_sample = other.sample(n=n_other, random_state=42)

    selected = pd.concat([koap_sample, other_sample]).reset_index(drop=True)
    print(f"Выбрано для генерации: {len(selected)} чанков")
    print(f"  КоАП: {len(koap_sample)}, остальные: {len(other_sample)}")
    print(f"  → ожидаемое кол-во пар: ~{len(selected) * 3}")

    queries_df = build_queries(selected, max_chunks=3000)

    # Сохраняем
    excel_path = out_dir / "deepseek_queries.xlsx"
    queries_df.to_excel(excel_path, index=False)
    print(f"\nСохранено: {excel_path}")
    print(f"Строк: {len(queries_df)}")

    # Также CSV на случай если нужен
    csv_path = out_dir / "deepseek_queries.csv"
    queries_df.to_csv(csv_path, index=False)
    print(f"Также: {csv_path}")

    # Покажем пример промпта
    print("\n" + "=" * 60)
    print("Пример промпта:")
    print("=" * 60)
    print(queries_df.iloc[0]["query"][:800])


if __name__ == "__main__":
    main()
