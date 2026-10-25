"""
Генерация DeepSeek-запросов для НЕПОКРЫТЫХ частей статей.

Проблема: ч.3.1, ч.5 ст.18.8 и другие части имеют 0 запросов в обучении,
потому что не попали в исходную выборку для DeepSeek.

Этот скрипт:
1. Находит все части с 0 запросов (или меньше MIN_COVERAGE)
2. Формирует промпты для каждой непокрытой части
3. Сохраняет в Excel для прогона через DeepSeek

Выход: data/deepseek_missing_parts_queries.xlsx
После прогона через DeepSeek → запусти build_training_triplets.py
  с входным файлом deepseek_missing_parts_answers.jsonl
"""

import json
import re
from collections import defaultdict
from pathlib import Path
from docx import Document
import pandas as pd


# ── Параметры ─────────────────────────────────────────────────────────

# Минимальное желаемое количество запросов на часть
MIN_COVERAGE = 2

# Приоритетные статьи (из тест-сета) — генерируем в первую очередь
PRIORITY_ARTICLES = {
    'Статья 18.8',
    'Статья 18.15',
    'Статья 20.20',
    'Статья 18.10',
    'Статья 20.21',
    'Статья 3.10',
}

# Промпт — тот же формат что в generate_deepseek_queries.py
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


# ── Парсинг ────────────────────────────────────────────────────────────

def parse_docx(path):
    doc = Document(str(path))
    return [p.text.strip() for p in doc.paragraphs if p.text.strip()]

def is_article_header(text):
    t = text.strip().lower()
    return t.startswith('статья ') and any(c.isdigit() for c in t)

def is_chapter_header(text):
    t = text.strip().lower()
    if not any(t.startswith(p) for p in ('глава ', 'раздел ', 'часть ')):
        return False
    roman = {'i','ii','iii','iv','v','vi','vii','viii','ix','x'}
    words = t.split()
    return any(c.isdigit() for c in t) or (len(words) >= 2 and words[1].rstrip('.') in roman)

def is_part_start(text):
    text = text.strip()
    if not text: return False, None
    first = text.split()[0]
    if not (first.endswith('.') or first.endswith(')')): return False, None
    num = first[:-1]
    if '.' in num:
        parts = num.split('.')
        if len(parts) == 2 and all(p.isdigit() for p in parts): return True, first
    elif num.isdigit(): return True, first
    return False, None

def extract_article_number(text):
    words = text.strip().split()
    if len(words) >= 2 and words[0].lower() == 'статья':
        return f'Статья {words[1].rstrip(".")}'
    return text[:50]

def chunk_by_parts(doc_name, paragraphs):
    chunks, article, article_title, part, part_lines = [], None, None, None, []
    def flush():
        if article and part and part_lines:
            chunks.append({'doc_name': doc_name, 'article': article, 'part': part,
                           'text': article_title + '\n' + '\n'.join(part_lines)})
    for para in paragraphs:
        para = para.strip()
        if not para: continue
        if is_chapter_header(para): flush(); article = article_title = part = None; part_lines = []; continue
        if is_article_header(para): flush(); article = extract_article_number(para); article_title = para; part = None; part_lines = []; continue
        if article:
            ok, num = is_part_start(para)
            if ok: flush(); part = num; part_lines = [para]
            else: part_lines.append(para)
    flush()
    return chunks


def normalize_part_key(part_raw):
    """Нормализует часть для сравнения с ключами из deepseek_answers."""
    s = str(part_raw).rstrip('.').rstrip(')')
    try:
        f = float(s)
        return str(int(f)) if f == int(f) else str(f)
    except ValueError:
        return s


def main():
    root = Path(__file__).resolve().parent.parent
    docs_dir = root / 'data' / 'raw' / 'Кодексы и инструкции'
    answers_path = root / 'data' / 'deepseek_answers.jsonl'
    out_path = root / 'data' / 'deepseek_missing_parts_queries.xlsx'

    # ── Чанкование ────────────────────────────────────────────────────
    print('Чанкование документов...')
    all_chunks = []
    for fpath in sorted(docs_dir.glob('*.docx')):
        if fpath.name.startswith('~'): continue
        all_chunks.extend(chunk_by_parts(fpath.stem, parse_docx(fpath)))

    # КоАП + ТК (основные целевые кодексы)
    koap_chunks = [c for c in all_chunks if 'КоАП' in c['doc_name'] or c['doc_name'] == 'ТК РФ']
    print(f'КоАП + ТК чанков: {len(koap_chunks)}')

    # ── Считаем текущее покрытие ──────────────────────────────────────
    coverage = defaultdict(int)

    if answers_path.exists():
        with open(answers_path) as f:
            for line in f:
                row = json.loads(line)
                # Нормализуем part для корректного сравнения
                part_norm = normalize_part_key(row.get('part', ''))
                key = f"{row.get('doc_name', '')}|{row.get('article', '')}|{part_norm}"
                coverage[key] += 1
        print(f'Загружено {sum(coverage.values())} записей из {answers_path.name}')
    else:
        print(f'ВНИМАНИЕ: {answers_path} не найден, считаем всё непокрытым')

    # ── Находим непокрытые части ──────────────────────────────────────
    uncovered = []
    for c in koap_chunks:
        part_norm = normalize_part_key(c['part'])
        key = f"{c['doc_name']}|{c['article']}|{part_norm}"
        current_coverage = coverage.get(key, 0)
        if current_coverage < MIN_COVERAGE:
            is_priority = c['article'] in PRIORITY_ARTICLES
            uncovered.append({
                'chunk': c,
                'coverage': current_coverage,
                'is_priority': is_priority,
            })

    print(f'\nНепокрытых частей (coverage < {MIN_COVERAGE}): {len(uncovered)}')
    print(f'  Из приоритетных статей: {sum(1 for u in uncovered if u["is_priority"])}')

    # Показываем статистику по приоритетным статьям
    print('\nСтатус приоритетных статей:')
    for art in sorted(PRIORITY_ARTICLES):
        art_chunks = [u for u in uncovered if u['chunk']['article'] == art]
        covered_parts = [c for c in koap_chunks if c['article'] == art and
                         coverage.get(f"{c['doc_name']}|{c['article']}|{normalize_part_key(c['part'])}", 0) >= MIN_COVERAGE]
        print(f'  {art}: {len(art_chunks)} непокрытых частей  ({len(covered_parts)} покрытых)')
        for u in art_chunks:
            print(f'    ч.{u["chunk"]["part"]}  coverage={u["coverage"]}')

    # ── Сортируем: приоритетные вперёд ───────────────────────────────
    uncovered.sort(key=lambda x: (not x['is_priority'], x['coverage']))

    # ── Формируем промпты ─────────────────────────────────────────────
    rows = []
    for u in uncovered:
        c = u['chunk']
        text = c['text']
        if len(text) < 80:
            continue
        if len(text) > 2000:
            text = text[:2000] + '...'

        prompt = PROMPT_TEMPLATE.format(
            doc_name=c['doc_name'],
            article=c['article'],
            part=c['part'],
            chunk_text=text,
        )
        rows.append({
            'query': prompt,
            'doc_name': c['doc_name'],
            'article': c['article'],
            'part': c['part'],
            'current_coverage': u['coverage'],
            'is_priority': u['is_priority'],
        })

    df = pd.DataFrame(rows)
    df.to_excel(out_path, index=False)
    print(f'\nСохранено: {out_path}')
    print(f'Всего промптов: {len(df)}')
    print(f'  Приоритетные: {df["is_priority"].sum()}')
    print(f'  Остальные:    {(~df["is_priority"]).sum()}')
    print()
    print('СЛЕДУЮЩИЙ ШАГ:')
    print('  1. Прогони deepseek_missing_parts_queries.xlsx через DeepSeek')
    print('  2. Сохрани ответы в data/deepseek_missing_parts_answers.jsonl')
    print('  3. Запусти: python scripts/build_training_triplets.py \\')
    print('       --input data/deepseek_missing_parts_answers.jsonl \\')
    print('       --output data/e5_missing_parts_triplets.jsonl')
    print('  4. Добавь в combined: cat data/e5_combined_all_triplets.jsonl \\')
    print('       data/e5_missing_parts_triplets.jsonl > data/e5_final_triplets.jsonl')


if __name__ == '__main__':
    main()
