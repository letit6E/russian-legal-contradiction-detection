"""
Парсинг ответов DeepSeek и формирование троек для дообучения e5.

Вход:  data/deepseek_answers.jsonl
Выход: data/e5_triplets.jsonl  — тройки (query, positive, negative)
       data/e5_triplets_stats.txt — статистика

Стратегия формирования negative (not_related):
  Шаффлинг — entailment/contradiction от одной статьи используется
  как negative для другой. Это даёт реалистичные hard negatives.
"""

import json
import random
import re
from pathlib import Path


def parse_answer(raw: str) -> dict:
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```\s*$", "", text)
    return json.loads(text)


def normalize_part(raw_part) -> str:
    """Нормализует формат part: '3.0' → '3.', '1.1.' → '1.1.', '2)' → '2)'"""
    s = str(raw_part)
    # pandas float: '3.0' → '3.'
    if s.endswith(".0") and s[:-2].isdigit():
        return s[:-1]  # '3.0' → '3.'
    return s


def load_answers(path: Path) -> list[dict]:
    parsed = []
    errors = []

    with open(path) as f:
        for i, line in enumerate(f):
            row = json.loads(line)
            try:
                ans = parse_answer(row["answer"])
                if "entailment" not in ans or "contradiction" not in ans:
                    errors.append((i, "missing keys", list(ans.keys())))
                    continue
                parsed.append({
                    "doc_name": row["doc_name"],
                    "article": row["article"],
                    "part": normalize_part(row["part"]),
                    "entailment": ans["entailment"],
                    "contradiction": ans["contradiction"],
                })
            except Exception as e:
                errors.append((i, str(e), row.get("answer", "")[:100]))

    return parsed, errors


def build_triplets(parsed: list[dict], seed: int = 42) -> list[dict]:
    """
    Формирует тройки (query, positive, negative) для contrastive learning.

    Для каждого ответа создаём 4 тройки:
      1. (entailment,  chunk_text, random_other_entailment)
      2. (entailment,  chunk_text, random_other_contradiction)
      3. (contradiction, chunk_text, random_other_entailment)
      4. (contradiction, chunk_text, random_other_contradiction)

    positive = сгенерированный текст (query при поиске) ↔ чанк нормы (positive doc)
    Но для e5 fine-tune нам нужно: query=текст постановления, positive=правильный чанк.
    negative = текст постановления от ДРУГОЙ статьи (hard negative через шаффлинг).
    """
    rng = random.Random(seed)

    all_entailments = [p["entailment"] for p in parsed]
    all_contradictions = [p["contradiction"] for p in parsed]
    all_texts = all_entailments + all_contradictions

    triplets = []

    for i, row in enumerate(parsed):
        # Собираем negative-кандидатов: тексты от ДРУГИХ статей
        candidates = []
        for j, other in enumerate(parsed):
            if j == i:
                continue
            # Исключаем ту же статью того же кодекса
            if other["doc_name"] == row["doc_name"] and other["article"] == row["article"]:
                continue
            candidates.append(j)

        if not candidates:
            continue

        # Для каждого типа query создаём тройку
        for query_type in ("entailment", "contradiction"):
            query_text = row[query_type]

            # Positive = текст нормы (doc_name + article + part как идентификатор)
            positive_id = f"{row['doc_name']}|{row['article']}|{row['part']}"

            # Выбираем 2 разных negative
            neg_indices = rng.sample(candidates, min(2, len(candidates)))

            for neg_idx in neg_indices:
                neg_row = parsed[neg_idx]
                neg_type = rng.choice(["entailment", "contradiction"])
                negative_text = neg_row[neg_type]

                triplets.append({
                    "query": query_text,
                    "positive_id": positive_id,
                    "negative": negative_text,
                    "negative_id": f"{neg_row['doc_name']}|{neg_row['article']}|{neg_row['part']}",
                    "query_type": query_type,
                })

    rng.shuffle(triplets)
    return triplets


def main():
    root = Path(__file__).resolve().parent.parent
    answers_path = root / "data" / "deepseek_answers.jsonl"
    out_path = root / "data" / "e5_triplets.jsonl"
    stats_path = root / "data" / "e5_triplets_stats.txt"

    print(f"Загрузка ответов из {answers_path}")
    parsed, errors = load_answers(answers_path)

    print(f"Успешно распарсено: {len(parsed)}")
    if errors:
        print(f"Ошибки: {len(errors)}")
        for idx, err, detail in errors[:5]:
            print(f"  Строка {idx}: {err} — {detail}")

    print("\nФормирование троек...")
    triplets = build_triplets(parsed)
    print(f"Всего троек: {len(triplets)}")

    # Статистика
    entailment_queries = sum(1 for t in triplets if t["query_type"] == "entailment")
    contradiction_queries = sum(1 for t in triplets if t["query_type"] == "contradiction")

    unique_positives = len(set(t["positive_id"] for t in triplets))
    unique_negatives = len(set(t["negative_id"] for t in triplets))

    avg_query_len = sum(len(t["query"]) for t in triplets) / len(triplets) if triplets else 0
    avg_neg_len = sum(len(t["negative"]) for t in triplets) / len(triplets) if triplets else 0

    stats = f"""Статистика троек для дообучения e5
{'='*50}
Всего троек:           {len(triplets)}
  entailment queries:  {entailment_queries}
  contradiction queries: {contradiction_queries}

Уникальных positive:   {unique_positives}
Уникальных negative:   {unique_negatives}

Средняя длина query:   {avg_query_len:.0f} символов
Средняя длина negative: {avg_neg_len:.0f} символов

Ошибки парсинга:       {len(errors)}
"""

    print(stats)

    # Сохраняем
    with open(out_path, "w") as f:
        for t in triplets:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")
    print(f"Тройки сохранены: {out_path}")

    with open(stats_path, "w") as f:
        f.write(stats)
    print(f"Статистика: {stats_path}")

    # Примеры
    print("\n" + "=" * 60)
    print("Примеры троек:")
    print("=" * 60)
    for t in triplets[:3]:
        print(f"\n[{t['query_type']}] positive: {t['positive_id']}")
        print(f"  query:    {t['query'][:150]}...")
        print(f"  negative: {t['negative'][:150]}...")
        print(f"  neg_id:   {t['negative_id']}")


if __name__ == "__main__":
    main()
