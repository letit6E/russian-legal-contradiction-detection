"""
Формирование тестового датасета из реальных постановлений.

Для каждого постановления:
  1. Выделяем смысловые разделы (УСТАНОВИЛ / ПОСТАНОВИЛ)
  2. Извлекаем ссылки на статьи КоАП
  3. Формируем пары (фрагмент, статья_кодекса)

Выход: data/test_dataset.xlsx
"""

import re
import pandas as pd
from pathlib import Path
from docx import Document


def parse_docx(path):
    doc = Document(str(path))
    return [p.text.strip() for p in doc.paragraphs if p.text.strip()]


def parse_main_article_from_filename(stem):
    """
    Извлекает основную статью дела из имени файла.
    Поддерживает:
      - "ч. 3.1 ст. 18.8"
      - "ст 20.20" (без части)
    """
    part_article = re.search(r'ч\.?\s*(\d+(?:\.\d+)*)\s*ст\.?\s*(\d+(?:\.\d+)*)', stem, re.IGNORECASE)
    if part_article:
        part = part_article.group(1).rstrip('.')
        article = part_article.group(2).rstrip('.')
        return article, part

    article_only = re.search(r'ст\.?\s*(\d+(?:\.\d+)*)', stem, re.IGNORECASE)
    if article_only:
        return article_only.group(1).rstrip('.'), None

    return None, None


def extract_article_refs(text):
    """
    Извлекает ссылки на статьи из текста постановления.
    Возвращает список dict: {article, part, raw_ref}
    """
    refs = []
    used_spans = []

    # Сначала ищем полные ссылки: "ч. 3.1 ст. 18.8"
    for m in re.finditer(r'ч\.?\s*(\d+[\d.]*)\s*ст\.?\s*(\d+[\d.]*)', text):
        part = m.group(1).rstrip('.')
        article = m.group(2).rstrip('.')
        refs.append({'article': article, 'part': part, 'raw_ref': m.group(0)})
        used_spans.append((m.start(), m.end()))

    # Потом ищем "ст. 29.9" без части, пропуская те, что уже внутри "ч.X ст.Y"
    for m in re.finditer(r'ст\.?\s*(\d+[\d.]*)', text):
        if any(s <= m.start() < e for s, e in used_spans):
            continue
        article = m.group(1).rstrip('.')
        refs.append({'article': article, 'part': None, 'raw_ref': m.group(0)})

    return refs


BOILERPLATE_MARKERS = [
    'постановление', 'по делу об административном правонарушении',
    'реквизиты для оплаты', 'судья', 'постановление может быть обжаловано',
    '...паспортные данные',
]


def is_boilerplate(text):
    """Фильтрует шаблонные параграфы без содержательной информации."""
    t = text.strip()
    t_low = t.lower()
    if len(t) < 80:
        return True
    for marker in BOILERPLATE_MARKERS:
        if t_low.startswith(marker):
            return True
    return False


def _normalize_heading(text):
    return re.sub(r'[\s:]', '', text).lower()


def split_into_sections(paragraphs):
    """
    Разделяет постановление на основные смысловые секции.
    Возвращает список dict: {block_type, text}.
    """
    sections = {'header': [], 'ustanovil': [], 'postanovil': []}
    current = 'header'
    for para in paragraphs:
        stripped = para.strip()
        if not stripped:
            continue
        head = _normalize_heading(stripped)
        if head.startswith('установил'):
            current = 'ustanovil'
            continue
        if head.startswith('постановил'):
            current = 'postanovil'
            continue
        sections[current].append(stripped)

    blocks = []
    if sections['ustanovil']:
        blocks.append({'block_type': 'ustanovil', 'text': '\n'.join(sections['ustanovil'])})
    if sections['postanovil']:
        blocks.append({'block_type': 'postanovil', 'text': '\n'.join(sections['postanovil'])})

    # Фолбэк: если заголовки не найдены, возвращаем единый блок без шапки
    if not blocks and sections['header']:
        blocks.append({'block_type': 'fallback', 'text': '\n'.join(sections['header'])})

    return blocks


def build_test_dataset(rulings_dir: Path):
    """Строит тестовый датасет из постановлений."""
    rows = []

    for category in ['Правильный номер статьи', 'Неправильный номер статьи']:
        cat_dir = rulings_dir / category
        if not cat_dir.exists():
            continue

        is_correct = category == 'Правильный номер статьи'

        for fpath in sorted(cat_dir.glob('*.docx')):
            if fpath.name.startswith('~'):
                continue

            try:
                paragraphs = parse_docx(fpath)
            except Exception as e:
                print(f'  SKIP (не удалось прочитать): {fpath.name} — {e}')
                continue

            blocks = split_into_sections(paragraphs)
            main_article, main_part = parse_main_article_from_filename(fpath.stem)

            for i, block in enumerate(blocks):
                text = block['text']
                if is_boilerplate(text):
                    continue
                if len(text) < 150:
                    continue

                refs = extract_article_refs(text)
                if not refs:
                    continue

                for ref in refs:
                    rows.append({
                        'file': fpath.name,
                        'category': category,
                        'block_idx': i,
                        'block_type': block['block_type'],
                        'fragment': text,
                        'fragment_length': len(text),
                        'ref_article': ref['article'],
                        'ref_part': ref['part'],
                        'ref_raw': ref['raw_ref'],
                        'main_article': main_article,
                        'main_part': main_part,
                        'is_correct_doc': is_correct,
                    })

    return pd.DataFrame(rows)


def main():
    root = Path(__file__).resolve().parent.parent
    rulings_dir = root / 'data' / 'raw' / 'Примеры постановлений'
    out_dir = root / 'data'

    print('Формирование тестового датасета...')
    df = build_test_dataset(rulings_dir)

    print(f'Всего пар: {len(df)}')
    print(f'Уникальных фрагментов: {df["fragment"].nunique()}')
    print(f'Уникальных статей: {df["ref_article"].nunique()}')
    print(f'\nПо категориям:')
    print(df['category'].value_counts())
    print(f'\nТоп-10 статей:')
    print(df['ref_article'].value_counts().head(10))

    # Сохраняем
    excel_path = out_dir / 'test_dataset.xlsx'
    with pd.ExcelWriter(excel_path, engine='openpyxl') as writer:
        df.to_excel(writer, sheet_name='Все пары', index=False)

        # Отдельно правильные и неправильные
        correct = df[df['is_correct_doc']]
        incorrect = df[~df['is_correct_doc']]
        if len(correct) > 0:
            correct.to_excel(writer, sheet_name='Правильные', index=False)
        if len(incorrect) > 0:
            incorrect.to_excel(writer, sheet_name='Неправильные', index=False)

    print(f'\nСохранено: {excel_path}')

    # Примеры
    print('\n' + '=' * 60)
    print('Примеры пар:')
    for _, row in df.head(5).iterrows():
        print(f'\n  Файл: {row["file"]}')
        print(f'  Фрагмент: {row["fragment"][:150]}...')
        print(f'  Ссылка: ст. {row["ref_article"]} ч. {row["ref_part"]}')
        print(f'  Правильный документ: {row["is_correct_doc"]}')


if __name__ == '__main__':
    main()
