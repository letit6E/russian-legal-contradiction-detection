"""
Бенчмарк для поиска юридических противоречий — на основе РЕАЛЬНЫХ постановлений.

Идея: реальные судебные акты (наскрапленные с sudact) дают подлинный стиль,
структуру и обезличивание. DeepSeek АДАПТИРУЕТ каждый «скелет» под целевую
статью-состав КоАП/УК → получаются неотличимо реалистичные постановления,
грунтованные на реальных нормах, с известным правильным ответом (gold).
Часть постановлений «портится» (подмена части/статьи) → противоречия.

Две задачи бенчмарка:
  - retrieval: фрагмент → правильная статья (gold);
  - contradiction detection: процитированная статья совпадает с содержанием?

Запуск (нужен LLM_API_KEY):
    python scripts/build_synthetic_benchmark.py --n 200

Выход:
    data/benchmark/benchmark.jsonl   — полный датасет (по строке на постановление)
    data/benchmark/benchmark.xlsx    — формат для наших eval-скриптов
    data/benchmark/README.md         — датащит
Резюмируемо: повторный запуск дополняет до --n (уже готовые не перегенерит).
"""

import os
import re
import sys
import json
import time
import random
import argparse
from pathlib import Path

import requests
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from llm_judge import _post_chat, _get_token, _resolve_verify, DEFAULT_MODEL
from scrape_sudact import fetch_doc, split_blocks
from retrieval.chunking import load_all_chunks

SKELETON_IDS = ROOT / "data" / "real_skeletons_ids.txt"
OUT_DIR = ROOT / "data" / "benchmark"
PATCH_FRACTION = 0.4   # доля постановлений с внесённым противоречием


# ── Отбор статей-составов (с санкцией) ───────────────────────────────

def get_offense_articles():
    """Статьи-составы КоАП (с 'влечет'), УК (с 'наказывается') и ТК (трудовые нормы)."""
    chunks = load_all_chunks(ROOT / "data" / "raw" / "Кодексы и инструкции")
    from collections import defaultdict
    arts, parts_by_art = [], defaultdict(set)
    for c in chunks:
        low = c["text"].lower()
        m = re.search(r"(\d+(?:\.\d+)*)", c["article"])
        if not m:
            continue
        art_num = m.group(1).rstrip(".")
        if "КоАП" in c["doc_name"]:
            code, is_offense = "КоАП", "влечет" in low or "влечёт" in low
        elif c["doc_name"] == "УК РФ":
            code, is_offense = "УК", ("наказывается" in low or "наказываются" in low)
        elif c["doc_name"] == "ТК РФ":
            code = "ТК"
            # Трудовые нормы: расторжение договора, запреты, обязанности работодателя
            is_offense = (
                "расторжени" in low or "прекращени" in low or
                "не допускается" in low or "запрещается" in low or
                "обязан" in low or "несёт ответственность" in low or
                "вправе расторгнуть" in low or "увольнение" in low
            )
        else:
            continue
        parts_by_art[(code, art_num)].add(c["part"].rstrip(".").rstrip(")"))
        if is_offense and len(c["text"]) > 120:
            arts.append({"code": code, "doc_name": c["doc_name"], "article": art_num,
                         "part": c["part"].rstrip(".").rstrip(")"), "text": c["text"]})
    return arts, parts_by_art


# ── Адаптация реального скелета под статью ───────────────────────────

ADAPT_PROMPT = """\
Вот фрагмент реального судебного акта — образец ПОДЛИННОГО канцелярского стиля, \
структуры и обезличивания:
\"\"\"{skeleton}\"\"\"

Используя ТОЛЬКО его стиль и манеру изложения, напиши НОВОЕ постановление по делу \
об административном правонарушении / приговор по уголовному делу по норме:
{code} {article} ч.{part}:
\"\"\"{norm}\"\"\"

Требования:
- официальный стиль, обезличивание (ФИО вымышленные, адрес — «адрес», даты конкретные);
- содержание (деяние, обстоятельства, квалификация, санкция) — СТРОГО по указанной норме;
- НЕ копируй содержание скелета — только перенимай стиль.

Верни только JSON:
{{"ustanovil": "<описание деяния и обстоятельств, 4-8 предложений>", \
"postanovil": "Признать <ФИО> виновным в совершении ..., предусмотренного {cite} {code} РФ, \
и назначить ..."}}\
"""

ADAPT_PROMPT_TK = """\
Вот фрагмент реального судебного акта — образец ПОДЛИННОГО канцелярского стиля:
\"\"\"{skeleton}\"\"\"

Используя его стиль, напиши НОВОЕ решение суда по трудовому спору на основе нормы:
ТК РФ {article} ч.{part}:
\"\"\"{norm}\"\"\"

Сценарий: работодатель нарушил указанную норму ТК РФ (неверная квалификация увольнения, \
нарушение процедуры, неправомерные действия). Суд рассматривает иск работника.

Требования:
- официальный стиль, обезличивание (ФИО вымышленные, организация — «организация»/ООО «Наименование»);
- блок «установил»: факты трудового спора, описание нарушения нормы СТРОГО по тексту статьи;
- блок «постановил»: решение суда со ссылкой на {cite} ТК РФ (восстановление/взыскание/отказ).

Верни только JSON:
{{"ustanovil": "<описание обстоятельств трудового спора, 4-8 предложений>", \
"postanovil": "Установить нарушение работодателем {cite} ТК РФ. <решение суда по существу спора.>"}}\
"""


def _parse_json(txt):
    t = txt.strip()
    t = re.sub(r"^```(?:json)?\s*", "", t)
    t = re.sub(r"\s*```$", "", t)
    m = re.search(r"\{.*\}", t, re.DOTALL)
    return json.loads(m.group(0))


def adapt(skeleton, art, token, verify, model="deepseek/deepseek-v3.1-terminus"):
    cite = f"ст. {art['article']} ч.{art['part']}"
    if art["code"] == "ТК":
        prompt = ADAPT_PROMPT_TK.format(
            skeleton=skeleton[:1500], article=art["article"],
            part=art["part"], norm=art["text"][:800], cite=cite,
        )
    else:
        prompt = ADAPT_PROMPT.format(
            skeleton=skeleton[:1500], code=art["code"], article=art["article"],
            part=art["part"], norm=art["text"][:800], cite=cite,
        )
    out = _post_chat(prompt, token, model, 120, verify)
    d = _parse_json(out)
    if "ustanovil" not in d or "postanovil" not in d:
        raise ValueError("нет ключей в ответе LLM")
    return d["ustanovil"].strip(), d["postanovil"].strip()


# ── Внесение противоречия ────────────────────────────────────────────

def corrupt(postanovil, code, art, part, parts_by_art, offense_arts, rng):
    """Подменяет цитату в резолютивной части. Возвращает
    (новый_текст, cited_article, cited_part, тип)."""
    existing_parts = sorted(parts_by_art.get((code, art), set()))
    options = []
    # 1) другая существующая часть той же статьи
    other_parts = [p for p in existing_parts if p != part]
    if other_parts:
        options.append(("swap_part", art, rng.choice(other_parts)))
    # 2) несуществующая часть
    nums = [int(p) for p in existing_parts if p.isdigit()]
    if nums:
        options.append(("nonexistent_part", art, str(max(nums) + rng.randint(1, 3))))
    # 3) другая статья того же кодекса (похожая глава)
    same_code = [a for a in offense_arts if a["code"] == code and a["article"] != art]
    if same_code:
        sib = rng.choice(same_code)
        options.append(("swap_article", sib["article"], sib["part"]))
    if not options:
        return None
    ctype, new_art, new_part = rng.choice(options)

    # цитата может быть сокращённой ('ст. 21.5 ч.3') или словами
    # ('статьёй 21.5 частью 3'); оба порядка
    a, p = re.escape(art), re.escape(part)
    art_t = r"(?:ст\.?|стать[яеёийю]+)\s*" + a
    part_t = r"(?:ч\.?|част[ьюяией]+)\s*" + p
    repl = f"ст. {new_art} ч.{new_part}"
    for pat in (art_t + r"\s*" + part_t, part_t + r"\s*" + art_t):
        new_txt, n = re.subn(pat, repl, postanovil)
        if n:
            return new_txt, new_art, new_part, ctype
    return None  # цитата не найдена — порча пропущена


# ── Основной цикл ─────────────────────────────────────────────────────

def load_done(jsonl_path):
    if not jsonl_path.exists():
        return []
    return [json.loads(l) for l in open(jsonl_path)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200, help="сколько постановлений в бенчмарке")
    ap.add_argument("--delay", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    jsonl_path = OUT_DIR / "benchmark.jsonl"
    token, verify = _get_token(), _resolve_verify()
    rng = random.Random(args.seed)

    offense_arts, parts_by_art = get_offense_articles()
    print(f"Статей-составов: {len(offense_arts)} (КоАП+УК)")

    skel_ids = [l.strip() for l in open(SKELETON_IDS) if l.strip()]
    rng.shuffle(skel_ids); rng.shuffle(offense_arts)
    print(f"Скелетов (реальных постановлений): {len(skel_ids)}")

    done = load_done(jsonl_path)
    print(f"Уже готово: {len(done)}")
    session = requests.Session()
    skel_cache = {}
    out_f = open(jsonl_path, "a", encoding="utf-8")

    i = len(done)
    ai = 0
    while i < args.n and ai < len(offense_arts) * 3:
        art = offense_arts[ai % len(offense_arts)]
        sid = skel_ids[ai % len(skel_ids)]
        ai += 1
        # скелет
        if sid not in skel_cache:
            txt = fetch_doc(sid, args.delay, session)
            b = split_blocks(txt) if txt else {}
            skel_cache[sid] = (b.get("ustanovil") or (txt or ""))[:1500]
        skeleton = skel_cache[sid]
        if len(skeleton) < 200:
            continue
        # адаптация
        try:
            ust, post = adapt(skeleton, art, token, verify, args.model)
        except Exception as e:
            print(f"  [skip] {art['code']} {art['article']}: {e}")
            continue
        if len(ust) < 100 or "виновн" not in post.lower():
            continue

        rec = {"id": f"bench_{i:04d}", "code": art["code"], "doc_name": art["doc_name"],
               "gold_article": art["article"], "gold_part": art["part"],
               "ustanovil": ust, "postanovil": post,
               "is_correct": True, "cited_article": art["article"],
               "cited_part": art["part"], "corruption_type": None,
               "skeleton_id": sid}

        # порча части постановлений
        if rng.random() < PATCH_FRACTION:
            res = corrupt(post, art["code"], art["article"], art["part"],
                          parts_by_art, offense_arts, rng)
            if res:
                new_post, ca, cp, ctype = res
                rec.update({"postanovil": new_post, "is_correct": False,
                            "cited_article": ca, "cited_part": cp, "corruption_type": ctype})

        out_f.write(json.dumps(rec, ensure_ascii=False) + "\n"); out_f.flush()
        i += 1
        tag = "OK " if rec["is_correct"] else f"ERR({rec['corruption_type']})"
        print(f"  [{i}/{args.n}] {tag} {art['code']} ст.{art['article']} ч.{art['part']}")

    out_f.close()
    export_xlsx(jsonl_path)


def export_xlsx(jsonl_path):
    """Из jsonl собирает xlsx в формате наших eval-скриптов + датащит."""
    recs = [json.loads(l) for l in open(jsonl_path)]
    rows = []
    for r in recs:
        for bt, frag in (("ustanovil", r["ustanovil"]), ("postanovil", r["postanovil"])):
            rows.append({
                "file": r["id"], "code": r["code"], "doc_name": r["doc_name"],
                "block_type": bt, "fragment": frag, "fragment_length": len(frag),
                "main_article": r["gold_article"], "main_part": r["gold_part"],
                "is_correct_doc": r["is_correct"],
                "cited_article": r["cited_article"], "cited_part": r["cited_part"],
                "corruption_type": r["corruption_type"],
            })
    df = pd.DataFrame(rows)
    df.to_excel(OUT_DIR / "benchmark.xlsx", index=False)

    n = len(recs); n_err = sum(1 for r in recs if not r["is_correct"])
    codes = pd.Series([r["code"] for r in recs]).value_counts().to_dict()
    readme = f"""# Бенчмарк поиска юридических противоречий (RU legal)

Синтетический бенчмарк на основе **реальных** судебных постановлений: реальные
акты (sudact.ru) использованы как образцы подлинного стиля и структуры, DeepSeek
адаптировал их под статьи-составы КоАП/УК РФ. Тексты — синтетические (новые),
грунтованы на реальных нормах действующих кодексов.

## Состав
- Постановлений: **{n}** (корректных: {n - n_err}, с противоречием: {n_err})
- Кодексы: {codes}
- Каждое постановление: установочная (деяние) + резолютивная (квалификация) части.

## Задачи
1. **Retrieval**: по фрагменту найти применённую статью (gold_article/gold_part).
2. **Contradiction detection**: совпадает ли процитированная в резолютивной части
   статья с содержанием деяния (is_correct). Противоречия внесены подменой
   части/статьи (corruption_type: swap_part / nonexistent_part / swap_article).

## Поля (benchmark.jsonl)
id, code, doc_name, gold_article, gold_part, ustanovil, postanovil,
is_correct, cited_article, cited_part, corruption_type, skeleton_id

## Лицензия и происхождение
Нормы — официальные тексты кодексов РФ (公). Скелеты — публичные судебные акты
(не охраняются авт. правом как офиц. документы). Итоговые тексты синтетические.
Данные DMS НЕ использованы.
"""
    (OUT_DIR / "README.md").write_text(readme, encoding="utf-8")
    print(f"\nЭкспорт: {OUT_DIR}/benchmark.xlsx ({len(df)} строк), README.md")
    print(f"Постановлений: {n}, с противоречием: {n_err}, кодексы: {codes}")


if __name__ == "__main__":
    main()
