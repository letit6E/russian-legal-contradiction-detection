"""
Intra-article hard negatives: разные части ОДНОЙ статьи как negative.

Проблема которую решаем:
  Модель находит ст.18.8 (мягкий матч), но возвращает ч.3.1 вместо ч.5,
  потому что все части одной статьи семантически похожи и в обучении
  никогда не противопоставлялись.

Решение:
  Берём существующие запросы из e5_triplets.jsonl.
  Для каждого запроса добавляем negative = текст другой части той же статьи.
  DeepSeek не нужен.

Выход: data/e5_intra_article_triplets.jsonl
"""

import json
import random
import re
from collections import defaultdict
from pathlib import Path
from docx import Document


# ── Чанкование ────────────────────────────────────────────────────────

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


def main():
    root = Path(__file__).resolve().parent.parent
    docs_dir  = root / 'data' / 'raw' / 'Кодексы и инструкции'
    triplets_path = root / 'data' / 'e5_triplets.jsonl'
    out_path  = root / 'data' / 'e5_intra_article_triplets.jsonl'

    # ── Строим chunk_lookup и intra-article индекс ────────────────────
    print('Чанкование документов...')
    all_chunks = []
    for fpath in sorted(docs_dir.glob('*.docx')):
        if fpath.name.startswith('~'): continue
        all_chunks.extend(chunk_by_parts(fpath.stem, parse_docx(fpath)))

    chunk_lookup = {
        f"{c['doc_name']}|{c['article']}|{c['part']}": c['text']
        for c in all_chunks
    }

    # article_key → список part_id (полных ключей)
    article_to_parts = defaultdict(list)
    for c in all_chunks:
        art_key = f"{c['doc_name']}|{c['article']}"
        part_id = f"{c['doc_name']}|{c['article']}|{c['part']}"
        article_to_parts[art_key].append(part_id)

    multi_part_articles = {k: v for k, v in article_to_parts.items() if len(v) > 1}
    print(f'Чанков: {len(all_chunks)}')
    print(f'Статей с >=2 частями: {len(multi_part_articles)}')

    # ── Загружаем существующие тройки ────────────────────────────────
    print(f'Загрузка {triplets_path}...')
    with open(triplets_path) as f:
        source_triplets = [json.loads(l) for l in f]
    print(f'Исходных троек: {len(source_triplets)}')

    # ── Строим intra-article тройки ──────────────────────────────────
    rng = random.Random(42)
    new_triplets = []
    skipped_no_siblings = 0
    skipped_no_text = 0

    # Контроль дублей: (query_hash, pos_id, neg_id)
    seen = set()

    for t in source_triplets:
        pos_id = t['positive_id']
        # Восстанавливаем article_key из positive_id
        parts_split = pos_id.rsplit('|', 1)
        if len(parts_split) != 2:
            continue
        art_key = parts_split[0]  # "doc|article"

        siblings = multi_part_articles.get(art_key, [])
        other_parts = [p for p in siblings if p != pos_id]

        if not other_parts:
            skipped_no_siblings += 1
            continue

        # Берём максимум MAX_NEG других частей, чтобы не создавать слишком много
        MAX_NEG = 3
        selected = rng.sample(other_parts, min(MAX_NEG, len(other_parts)))

        for neg_id in selected:
            neg_text = chunk_lookup.get(neg_id)
            if not neg_text:
                skipped_no_text += 1
                continue

            dedup_key = (t['query'][:50], pos_id, neg_id)
            if dedup_key in seen:
                continue
            seen.add(dedup_key)

            new_triplets.append({
                'query':       t['query'],
                'positive_id': pos_id,
                'negative':    neg_text,    # текст другой части той же статьи
                'negative_id': neg_id,
                'query_type':  t['query_type'],
                'neg_type':    'intra_article',
            })

    rng.shuffle(new_triplets)

    print(f'Новых intra-article троек: {len(new_triplets)}')
    print(f'  Пропущено (нет других частей): {skipped_no_siblings}')
    print(f'  Пропущено (текст не найден):   {skipped_no_text}')

    # ── Статистика ────────────────────────────────────────────────────
    koap_count = sum(1 for t in new_triplets if 'КоАП' in t['positive_id'])
    print(f'  Из них КоАП: {koap_count}')

    # Показываем примеры для ст.18.8
    print('\nПримеры для ст.18.8:')
    for t in new_triplets:
        if '18.8' in t['positive_id'] and 'КоАП' in t['positive_id']:
            print(f"  pos: {t['positive_id']}")
            print(f"  neg: {t['negative_id']}")
            print(f"  query: {t['query'][:80]}...")
            print()
            break

    # ── Сохраняем ─────────────────────────────────────────────────────
    with open(out_path, 'w') as f:
        for t in new_triplets:
            f.write(json.dumps(t, ensure_ascii=False) + '\n')
    print(f'Сохранено: {out_path}')

    # ── Объединяем с уже имеющимися hard negatives ────────────────────
    combined_path = root / 'data' / 'e5_combined_all_triplets.jsonl'
    sources = [
        root / 'data' / 'e5_triplets.jsonl',
        root / 'data' / 'e5_hard_neg_triplets.jsonl',
        out_path,
    ]
    total = 0
    with open(combined_path, 'w') as out_f:
        for src in sources:
            if not src.exists():
                print(f'Пропускаем (не найден): {src.name}')
                continue
            count = 0
            with open(src) as f:
                for line in f:
                    out_f.write(line)
                    count += 1
            total += count
            print(f'  {src.name}: {count} троек')

    print(f'\nИтого в e5_combined_all_triplets.jsonl: {total}')


if __name__ == '__main__':
    main()
