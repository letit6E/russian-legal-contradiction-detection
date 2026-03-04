"""
Сборка hard negative троек из ответов DeepSeek.

Вход:  data/deepseek_hard_neg_answers.jsonl
       data/raw/Кодексы и инструкции/*.docx  (для текстов чанков)

Выход: data/e5_hard_neg_triplets.jsonl — тройки в том же формате, что e5_triplets.jsonl

Формат тройки:
  {
    "query": <фрагмент постановления от DeepSeek>,
    "positive_id": "doc|article|part",   <- идентификатор для chunk_lookup
    "negative": <фрагмент постановления для другой статьи>,  <- hard negative!
    "negative_id": "doc|article|part",
    "query_type": "hard_neg"
  }

Объединение с основными тройками для обучения:
  cat data/e5_triplets.jsonl data/e5_hard_neg_triplets.jsonl > data/e5_combined_triplets.jsonl
"""

import re
import json
import random
from pathlib import Path
from docx import Document


# ── Парсинг ответов ──────────────────────────────────────────────────

def parse_answer(raw: str) -> dict:
    text = raw.strip()
    if text.startswith('```'):
        text = re.sub(r'^```(?:json)?\s*', '', text)
        text = re.sub(r'\s*```\s*$', '', text)
    return json.loads(text)


def load_answers(path: Path):
    parsed, errors = [], []
    with open(path) as f:
        for i, line in enumerate(f):
            row = json.loads(line)
            try:
                ans = parse_answer(row['answer'])
                if 'for_A' not in ans or 'for_B' not in ans:
                    errors.append((i, 'missing keys', list(ans.keys())))
                    continue
                parsed.append({
                    'doc_name_A': row['doc_name_A'], 'article_A': row['article_A'], 'part_A': str(row['part_A']),
                    'doc_name_B': row['doc_name_B'], 'article_B': row['article_B'], 'part_B': str(row['part_B']),
                    'for_A': ans['for_A'].strip(),
                    'for_B': ans['for_B'].strip(),
                })
            except Exception as e:
                errors.append((i, str(e), row.get('answer', '')[:100]))
    return parsed, errors


# ── Построение троек ─────────────────────────────────────────────────

def normalize_part(s: str) -> str:
    """'3.0' → '3.'  |  '1.' → '1.'  |  '2)' → '2)'"""
    s = s.strip()
    if s.endswith('.0') and s[:-2].isdigit():
        return s[:-1]
    return s


def build_triplets(parsed: list[dict], seed: int = 42) -> list[dict]:
    """
    Из каждой пары (A, B) создаём 2 тройки:
      (for_A, chunk_A, for_B)  — запрос про A, hard negative: текст про B
      (for_B, chunk_B, for_A)  — запрос про B, hard negative: текст про A
    """
    rng = random.Random(seed)
    triplets = []

    for row in parsed:
        part_a = normalize_part(row['part_A'])
        part_b = normalize_part(row['part_B'])

        pos_id_a = f"{row['doc_name_A']}|{row['article_A']}|{part_a}"
        pos_id_b = f"{row['doc_name_B']}|{row['article_B']}|{part_b}"

        # Запрос про A, hard negative = текст про B
        triplets.append({
            'query': row['for_A'],
            'positive_id': pos_id_a,
            'negative': row['for_B'],
            'negative_id': pos_id_b,
            'query_type': 'hard_neg',
        })

        # Запрос про B, hard negative = текст про A
        triplets.append({
            'query': row['for_B'],
            'positive_id': pos_id_b,
            'negative': row['for_A'],
            'negative_id': pos_id_a,
            'query_type': 'hard_neg',
        })

    rng.shuffle(triplets)
    return triplets


def main():
    root = Path(__file__).resolve().parent.parent
    answers_path = root / 'data' / 'deepseek_hard_neg_answers.jsonl'
    out_path = root / 'data' / 'e5_hard_neg_triplets.jsonl'
    combined_path = root / 'data' / 'e5_combined_triplets.jsonl'

    if not answers_path.exists():
        print(f'Файл не найден: {answers_path}')
        print('Сначала прогони deepseek_hard_neg_queries.xlsx через DeepSeek,')
        print('и сохрани ответы в data/deepseek_hard_neg_answers.jsonl')
        return

    print(f'Загрузка ответов из {answers_path}')
    parsed, errors = load_answers(answers_path)
    print(f'Успешно: {len(parsed)}, ошибок: {len(errors)}')
    if errors:
        for idx, err, detail in errors[:5]:
            print(f'  Строка {idx}: {err} — {detail}')

    print('\nФормирование hard negative троек...')
    triplets = build_triplets(parsed)
    print(f'Троек: {len(triplets)}')

    # Сохраняем hard neg тройки
    with open(out_path, 'w') as f:
        for t in triplets:
            f.write(json.dumps(t, ensure_ascii=False) + '\n')
    print(f'Hard neg тройки: {out_path}')

    # Объединяем с основными тройками
    orig_path = root / 'data' / 'e5_triplets.jsonl'
    if orig_path.exists():
        with open(combined_path, 'w') as out:
            for path in [orig_path, out_path]:
                with open(path) as inp:
                    for line in inp:
                        out.write(line)
        orig_count = sum(1 for _ in open(orig_path))
        print(f'\nОбъединённый датасет: {combined_path}')
        print(f'  Оригинальных троек: {orig_count}')
        print(f'  Hard negative троек: {len(triplets)}')
        print(f'  Итого: {orig_count + len(triplets)}')
        print('\nДля обучения в notebook 04/05 передавай e5_combined_triplets.jsonl вместо e5_triplets.jsonl')
    else:
        print(f'\nФайл {orig_path} не найден, объединение пропущено.')
        print(f'Используй {out_path} напрямую для обучения.')

    # Статистика
    koap_pairs = sum(1 for t in triplets
                     if 'КоАП' in t['positive_id'] and 'КоАП' in t['negative_id'])
    print(f'\nСтатистика:')
    print(f'  КоАП-КоАП пары:   {koap_pairs} троек')
    print(f'  Смешанные пары:   {len(triplets) - koap_pairs} троек')

    # Примеры
    print('\n' + '='*60)
    print('Примеры hard negative троек:')
    print('='*60)
    for t in triplets[:2]:
        print(f'\n  positive: {t["positive_id"]}')
        print(f'  negative: {t["negative_id"]}')
        print(f'  query:    {t["query"][:150]}...')
        print(f'  neg text: {t["negative"][:150]}...')


if __name__ == '__main__':
    main()
