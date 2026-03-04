"""
Генерация промптов для hard negative mining через DeepSeek.

Идея: находим пары статей, которые семантически похожи (TF-IDF),
и просим DeepSeek сгенерировать фрагменты постановлений, которые
различают эти статьи. Это даёт hard negatives для дообучения.

Выход: data/deepseek_hard_neg_queries.xlsx
Формат ответа DeepSeek: {"for_A": "...", "for_B": "..."}
"""

import re
import json
import random
import numpy as np
import pandas as pd
from pathlib import Path
from docx import Document
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from tqdm import tqdm


# ── Парсинг и чанкование (идентично notebook 05) ─────────────────────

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
        if is_chapter_header(para):
            flush(); article = article_title = part = None; part_lines = []; continue
        if is_article_header(para):
            flush(); article = extract_article_number(para); article_title = para
            part = None; part_lines = []; continue
        if article:
            ok, num = is_part_start(para)
            if ok: flush(); part = num; part_lines = [para]
            else: part_lines.append(para)
    flush()
    return chunks


# ── Промпт ──────────────────────────────────────────────────────────

PROMPT_TEMPLATE = """\
Ты — юрист-эксперт по российскому законодательству.
Даны ДВЕ нормы, которые часто путают при рассмотрении административных дел:

НОРМА А ({doc_name_A}, {article_A}, часть {part_A}):
\"\"\"{text_A}\"\"\"

НОРМА Б ({doc_name_B}, {article_B}, часть {part_B}):
\"\"\"{text_B}\"\"\"

Задача: сгенерировать 2 фрагмента судебных постановлений (1–3 предложения каждый):

1) for_A — фрагмент, в котором суд ПРАВИЛЬНО применяет НОРМУ А:
   — называет правильный состав правонарушения из нормы А
   — указывает санкцию из нормы А
   — упоминает {article_A}

2) for_B — фрагмент, в котором суд ПРАВИЛЬНО применяет НОРМУ Б:
   — называет правильный состав правонарушения из нормы Б
   — указывает санкцию из нормы Б
   — упоминает {article_B}

Требования:
— Оба фрагмента семантически похожи (одна правовая сфера, схожий стиль)
— Разница — в конкретной норме, составе и санкции
— Фрагменты реалистичны, в стиле настоящих судебных постановлений
— Вымышленные ФИО и даты

Ответ строго в JSON (без markdown):
{{"for_A": "...", "for_B": "..."}}\
"""


# ── Поиск confusable пар через TF-IDF ───────────────────────────────

def find_confusable_pairs(chunks_df, top_k_per_chunk=3, sim_min=0.20, sim_max=0.80,
                          max_pairs=1000, seed=42):
    """
    Для каждого чанка находит top_k наиболее похожих чанков из ДРУГИХ статей.
    Возвращает список уникальных пар (i, j) с similarity в [sim_min, sim_max].
    """
    texts = chunks_df['text'].tolist()
    article_ids = (chunks_df['doc_name'] + '|' + chunks_df['article']).tolist()

    print(f'TF-IDF векторизация {len(texts)} чанков...')
    vectorizer = TfidfVectorizer(
        analyzer='word',
        token_pattern=r'[а-яёА-ЯЁa-zA-Z]{3,}',
        max_features=30000,
        sublinear_tf=True,
    )
    tfidf_matrix = vectorizer.fit_transform(texts)
    print(f'Матрица: {tfidf_matrix.shape}')

    pairs = set()
    batch_size = 200

    for start in tqdm(range(0, len(texts), batch_size), desc='Поиск пар'):
        end = min(start + batch_size, len(texts))
        batch = tfidf_matrix[start:end]
        sims = cosine_similarity(batch, tfidf_matrix).astype(np.float32)

        for local_i in range(end - start):
            global_i = start + local_i
            row = sims[local_i]

            # Фильтр: другая статья, similarity в нужном диапазоне
            for j in np.argsort(row)[::-1][1:top_k_per_chunk * 5]:
                if j == global_i: continue
                if article_ids[j] == article_ids[global_i]: continue
                sim = float(row[j])
                if sim_min <= sim <= sim_max:
                    key = (min(global_i, j), max(global_i, j))
                    pairs.add(key)
                    if len([p for p in pairs if min(p) == global_i]) >= top_k_per_chunk:
                        break

    pairs = list(pairs)
    rng = random.Random(seed)
    rng.shuffle(pairs)
    return pairs[:max_pairs]


def build_queries(chunks_df, pairs, max_text_len=1500):
    rows = []
    for i, j in pairs:
        row_a = chunks_df.iloc[i]
        row_b = chunks_df.iloc[j]

        text_a = row_a['text'][:max_text_len]
        text_b = row_b['text'][:max_text_len]

        if len(text_a) < 80 or len(text_b) < 80:
            continue

        prompt = PROMPT_TEMPLATE.format(
            doc_name_A=row_a['doc_name'], article_A=row_a['article'], part_A=row_a['part'],
            text_A=text_a,
            doc_name_B=row_b['doc_name'], article_B=row_b['article'], part_B=row_b['part'],
            text_B=text_b,
        )

        rows.append({
            'query': prompt,
            'doc_name_A': row_a['doc_name'], 'article_A': row_a['article'], 'part_A': row_a['part'],
            'doc_name_B': row_b['doc_name'], 'article_B': row_b['article'], 'part_B': row_b['part'],
        })
    return pd.DataFrame(rows)


def main():
    root = Path(__file__).resolve().parent.parent
    docs_dir = root / 'data' / 'raw' / 'Кодексы и инструкции'
    out_path = root / 'data' / 'deepseek_hard_neg_queries.xlsx'

    print('Чанкование документов...')
    all_chunks = []
    for fpath in sorted(docs_dir.glob('*.docx')):
        if fpath.name.startswith('~'): continue
        all_chunks.extend(chunk_by_parts(fpath.stem, parse_docx(fpath)))

    df = pd.DataFrame(all_chunks)
    df = df[df['text'].str.len() >= 80].reset_index(drop=True)
    print(f'Чанков после фильтрации: {len(df)}')

    # Приоритет КоАП (основной кодекс)
    koap = df[df['doc_name'].str.contains('КоАП')].copy()
    other = df[~df['doc_name'].str.contains('КоАП')].copy()
    print(f'КоАП: {len(koap)}, остальные: {len(other)}')

    # Ищем confusable пары внутри КоАП — самые важные hard negatives
    print('\n--- Пары внутри КоАП ---')
    koap_reset = koap.reset_index(drop=True)
    koap_pairs = find_confusable_pairs(
        koap_reset, top_k_per_chunk=3, sim_min=0.20, sim_max=0.75, max_pairs=1200
    )
    print(f'Пар внутри КоАП: {len(koap_pairs)}')

    # Дополнительно: пары между КоАП и другими кодексами
    print('\n--- Пары КоАП × другие кодексы ---')
    mixed = pd.concat([koap_reset, other.reset_index(drop=True)], ignore_index=True)
    mixed_pairs_raw = find_confusable_pairs(
        mixed, top_k_per_chunk=2, sim_min=0.15, sim_max=0.70, max_pairs=500
    )
    # Оставляем только пары, где хотя бы один чанк из КоАП
    koap_idx_set = set(range(len(koap_reset)))
    mixed_pairs = [(i, j) for i, j in mixed_pairs_raw
                   if (i in koap_idx_set) != (j in koap_idx_set)]
    print(f'Пар КоАП × другие: {len(mixed_pairs)}')

    # Собираем запросы
    print('\nФормирование промптов...')
    df_koap_queries = build_queries(koap_reset, koap_pairs)
    df_mixed_queries = build_queries(mixed, mixed_pairs)

    all_queries = pd.concat([df_koap_queries, df_mixed_queries], ignore_index=True)
    all_queries = all_queries.drop_duplicates(subset=['doc_name_A', 'article_A', 'part_A',
                                                       'doc_name_B', 'article_B', 'part_B'])

    all_queries.to_excel(out_path, index=False)
    print(f'\nСохранено: {out_path}')
    print(f'Всего промптов: {len(all_queries)}')
    print(f'  КоАП-КоАП:   {len(df_koap_queries)}')
    print(f'  КоАП-другие: {len(df_mixed_queries)}')

    # Пример
    print('\n' + '='*60)
    print('Пример промпта:')
    print('='*60)
    print(all_queries.iloc[0]['query'][:800])

    # Инструкция
    print('\n' + '='*60)
    print('СЛЕДУЮЩИЙ ШАГ:')
    print('Прогони deepseek_hard_neg_queries.xlsx через DeepSeek.')
    print('Сохрани ответы в data/deepseek_hard_neg_answers.jsonl')
    print('Формат каждой строки:')
    print('  {"doc_name_A": ..., "article_A": ..., "part_A": ...,')
    print('   "doc_name_B": ..., "article_B": ..., "part_B": ...,')
    print('   "answer": "{\\"for_A\\": \\"...\\", \\"for_B\\": \\"...\\"}"}')
    print('Затем запусти: python scripts/build_hard_negative_triplets.py')


if __name__ == '__main__':
    main()
