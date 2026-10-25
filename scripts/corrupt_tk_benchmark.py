"""
Добавляет порчу (corruption) для ТК-постановлений в benchmark.jsonl.

Все 50 ТК-записей сейчас is_correct=True, т.к. оригинальный corrupt() не нашёл
паттерн ст.X ч.Y в текстах ТК (DeepSeek генерирует "статьи 278 части 1",
"частью 11 статьи 349.1" и т.п.).

Стратегия: swap_article — заменяем номер статьи в postanovil другой статьёй
того же кодекса. Номер статьи гарантированно присутствует в тексте (проверено).
PATCH_FRACTION = 0.4 → ~20 из 50 записей получат ошибку.
"""

import json, re, random, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))
from retrieval.chunking import load_all_chunks

ROOT = Path(__file__).parent.parent
BENCH = ROOT / 'data' / 'benchmark' / 'benchmark.jsonl'
PATCH_FRACTION = 0.4
SEED = 42

# ── Загрузка ТК-составов из корпуса ──────────────────────────────────
chunks = load_all_chunks(ROOT / 'data' / 'raw' / 'Кодексы и инструкции')
tk_offense = []
for c in chunks:
    if 'ТК РФ' not in c['doc_name']:
        continue
    m = re.search(r'(\d+(?:\.\d+)*)', c['article'])
    if not m:
        continue
    art_num = m.group(1).rstrip('.')
    low = c['text'].lower()
    if (any(w in low for w in ['расторжени', 'прекращени', 'не допускается',
                                'запрещается', 'обязан', 'несёт ответственность',
                                'вправе расторгнуть', 'увольнение'])
            and len(c['text']) > 120):
        tk_offense.append({
            'article': art_num,
            'part': c['part'].rstrip('.').rstrip(')'),
            'text': c['text'],
        })

print(f'ТК статей-составов: {len(tk_offense)}')

# ── Чтение бенчмарка ─────────────────────────────────────────────────
recs = [json.loads(l) for l in open(BENCH)]
tk_idx = [i for i, r in enumerate(recs) if r['code'] == 'ТК' and r['is_correct']]
print(f'ТК корректных записей: {len(tk_idx)}')

rng = random.Random(SEED)
to_corrupt = rng.sample(tk_idx, k=int(len(tk_idx) * PATCH_FRACTION))
print(f'Будет портить: {len(to_corrupt)} записей')

corrupted = 0
skipped = 0

for idx in to_corrupt:
    r = recs[idx]
    gold_art = str(r['gold_article'])
    gold_part = str(r['gold_part'])

    # Выбираем другую ТК статью
    candidates = [a for a in tk_offense if a['article'] != gold_art]
    if not candidates:
        skipped += 1
        continue
    new = rng.choice(candidates)

    # Заменяем номер статьи в postanovil
    # Ищем число, окружённое нецифровыми символами (word boundary для Unicode)
    pattern = r'(?<!\d)' + re.escape(gold_art) + r'(?!\d)'
    new_post, n = re.subn(pattern, new['article'], r['postanovil'])

    if n == 0:
        # Фолбэк: простая замена строки
        new_post = r['postanovil'].replace(gold_art, new['article'], 1)

    recs[idx].update({
        'postanovil':    new_post,
        'is_correct':    False,
        'cited_article': new['article'],
        'cited_part':    new['part'],
        'corruption_type': 'swap_article',
    })
    corrupted += 1
    print(f"  [{r['id']}] ст.{gold_art}→ст.{new['article']}  n_replaced={n}")

print(f'\nПортно: {corrupted}, пропущено: {skipped}')

# ── Сохранение ───────────────────────────────────────────────────────
with open(BENCH, 'w', encoding='utf-8') as f:
    for r in recs:
        f.write(json.dumps(r, ensure_ascii=False) + '\n')
print(f'Сохранено: {BENCH}')

# ── Статистика по кодексам ───────────────────────────────────────────
from collections import Counter
codes = Counter(r['code'] for r in recs)
errors = Counter(r['code'] for r in recs if not r['is_correct'])
print('\nИтог:')
for code, n in sorted(codes.items()):
    print(f'  {code}: всего={n} ошибок={errors.get(code,0)}')

# ── Пересохраняем xlsx ───────────────────────────────────────────────
try:
    import pandas as pd
    rows = []
    for r in recs:
        for bt, frag in (('ustanovil', r['ustanovil']), ('postanovil', r['postanovil'])):
            rows.append({'file': r['id'], 'code': r['code'], 'doc_name': r['doc_name'],
                         'block_type': bt, 'fragment': frag, 'fragment_length': len(frag),
                         'main_article': r['gold_article'], 'main_part': r['gold_part'],
                         'is_correct_doc': r['is_correct'],
                         'cited_article': r['cited_article'], 'cited_part': r['cited_part'],
                         'corruption_type': r['corruption_type']})
    pd.DataFrame(rows).to_excel(ROOT / 'data' / 'benchmark' / 'benchmark.xlsx', index=False)
    print('benchmark.xlsx обновлён')
except Exception as e:
    print(f'xlsx: {e}')
