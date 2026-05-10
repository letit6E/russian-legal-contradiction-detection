"""
Скрапер реальных судебных постановлений с sudact.ru для большого тест-сета.

Собирает постановления по разнообразным статьям КоАП (в пределах нашего
документория), извлекает текст (УСТАНОВИЛ/ПОСТАНОВИЛ) и процитированную статью
(ground truth), сохраняет в формате data/test_dataset.xlsx.

Запуск (из корня проекта):
    python scripts/scrape_sudact.py --per-article 8 --out data/test_real.xlsx

Если sudact начнёт блокировать (429/403) — увеличь --delay или гоняй меньшими
порциями. Все постановления реальные → is_correct_doc=True (негативы для детекции;
для retrieval-теста — ground truth = процитированная статья).
"""

import re
import sys
import time
import argparse
from pathlib import Path

import requests
from bs4 import BeautifulSoup
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from retrieval.chunking import load_all_chunks

BASE = "https://sudact.ru"
SEARCH = BASE + "/regular/"
HEADERS = {
    "User-Agent": ("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                   "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"),
    "Accept-Language": "ru,en;q=0.9",
}

# Разнообразные статьи КоАП с обширной практикой (по разным главам)
TARGET_ARTICLES = [
    "12.8", "12.26", "12.15", "12.27",   # ПДД
    "20.1", "20.21", "20.25",            # порядок
    "6.9", "6.1.1",                      # здоровье/побои
    "5.61",                              # оскорбление
    "7.27",                              # мелкое хищение
    "19.3", "19.15.1",                   # порядок управления
    "13.15",                             # информация
    "14.1",                              # предпринимательство
    "18.8", "18.10", "20.20",            # миграция (для сопоставимости со старым тестом)
    "8.2",                               # экология
]


# Токен кодекса в тексте → имя(имена) документа в документории
CODE_TOKENS = {
    "КоАП": ["КоАП РФ"],
    "УК":   ["УК РФ"],
    "УПК":  ["УПК РФ"],
    "КАС":  ["КАС РФ"],
    "УИК":  ["УИК РФ"],
    "ГПК":  ["ГПК РФ"],
    "ГК":   ["ГК РФ ч.1", "ГК РФ ч.2", "ГК РФ ч.3", "ГК РФ ч.4"],
}
# Карательные кодексы — где есть явная квалификация «признан виновным по ст. X»
PENAL_CODES = {"КоАП", "УК"}


def get_doc_articles():
    """Множество номеров статей по каждому имени документа документория."""
    from collections import defaultdict
    chunks = load_all_chunks(ROOT / "data" / "raw" / "Кодексы и инструкции")
    by_doc = defaultdict(set)
    for c in chunks:
        m = re.search(r"(\d+[\d.]*)", c["article"])
        if m:
            by_doc[c["doc_name"]].add(m.group(1).rstrip("."))
    return by_doc


def article_in_doc(code_token, article, by_doc):
    """Есть ли статья этого кодекса в документории."""
    for doc_name in CODE_TOKENS.get(code_token, []):
        if article in by_doc.get(doc_name, ()):
            return doc_name
    return None


def harvest_doc_ids(query, max_docs, delay, session, max_pages=25):
    """Собирает id документов из результатов поиска по текстовому запросу."""
    ids, page = [], 1
    while len(ids) < max_docs and page <= max_pages:
        params = {"regular-txt": query, "regular-doc_type": "1013", "page": page}
        try:
            r = session.get(SEARCH, params=params, headers=HEADERS, timeout=30)
            r.raise_for_status()
        except requests.RequestException as e:
            print(f"    [warn] поиск стр.{page} ст.{article}: {e}")
            break
        found = re.findall(r"/regular/doc/([A-Za-z0-9]+)/", r.text)
        new = [d for d in dict.fromkeys(found) if d not in ids]
        if not new:
            break
        ids.extend(new)
        page += 1
        time.sleep(delay)
    return ids[:max_docs]


def parse_main_charge(text):
    """Достаёт квалификацию (код, статья, часть) из карательной формулировки:
    'признан виновным ... предусмотренного ч.X ст.Y КоАП/УК РФ'.
    Возвращает (code_token, article, part) или (None, None, None)."""
    t = re.sub(r"\s+", " ", text)  # схлопываем переносы

    part_re = r"(?:ч\.?|част\w+)\s*(\d+[\d.]*)"
    art_re = r"(?:ст\.?|стать\w+)\s*(\d+[\d.]*)"
    code_re = r"(КоАП|УК|УПК|КАС|УИК|ГПК|ГК)"

    contexts = [
        r"предусмотренн\w*[^.]{0,90}?" + part_re + r"\s*" + art_re + r"\s*" + code_re,
        r"виновн\w*[^.]{0,90}?" + part_re + r"\s*" + art_re + r"\s*" + code_re,
        r"предусмотренн\w*[^.]{0,70}?" + art_re + r"\s*" + code_re,
        r"виновн\w*[^.]{0,70}?" + art_re + r"\s*" + code_re,
    ]
    for pat in contexts:
        m = re.search(pat, t)
        if m:
            g = m.groups()
            if len(g) == 3:   # part, art, code
                return g[2], g[1].rstrip("."), g[0].rstrip(".")
            return g[1], g[0].rstrip("."), None  # art, code
    return None, None, None


def _marker_re(word):
    # Заголовок = маркер в НАЧАЛЕ СТРОКИ + двоеточие (отличает «УСТАНОВИЛ:» /
    # «установил:» от «не установил, что...» в середине предложения).
    # Регистронезависимо + допускаем пробелы между буквами ("У С Т А Н О В И Л").
    spaced = r"\s*".join(list(word))
    return re.compile(r"(?:^|\n)\s*" + spaced + r"\s*:", re.IGNORECASE)


def split_blocks(text):
    """Делит текст постановления на установочную/резолютивную части.
    Возвращает {} если нет чёткой структуры (отсекаем апелляции/нарративы)."""
    mu = _marker_re("УСТАНОВИЛ").search(text)
    mp = None
    for mk in ("ПОСТАНОВИЛ", "ПРИГОВОРИЛ", "РЕШИЛ"):
        m = _marker_re(mk).search(text)
        if m and (mu is None or m.start() > mu.start()):
            mp = m; break
    if mu is None or mp is None:
        return {}
    # установочная часть не должна быть гигантской (признак мусора/апелляции)
    if mp.start() - mu.end() > 20000:
        return {}
    blocks = {"ustanovil": text[mu.end():mp.start()].strip()}
    tail = text[mp.end():]
    cut = re.search(r"(Суд апелляционной|Копия верна|Версия для печати|©|Контакты|Скачать)", tail)
    blocks["postanovil"] = (tail[:cut.start()] if cut else tail[:2500]).strip()
    return blocks


def fetch_doc(doc_id, delay, session):
    url = f"{BASE}/regular/doc/{doc_id}/"
    try:
        r = session.get(url, headers=HEADERS, timeout=30)
        r.raise_for_status()
    except requests.RequestException as e:
        print(f"    [warn] doc {doc_id}: {e}")
        return None
    time.sleep(delay)
    soup = BeautifulSoup(r.text, "html.parser")
    # удаляем скрипты/стили; берём текст основного блока
    for tag in soup(["script", "style", "nav", "header", "footer"]):
        tag.decompose()
    text = soup.get_text("\n")
    text = re.sub(r"\n{2,}", "\n", text)
    return text


# Широкие запросы — дают разнообразные постановления первой инстанции по КоАП
SEARCH_QUERIES = [
    "постановление по делу об административном правонарушении признать виновным КоАП",
    "признать виновным в совершении административного правонарушения предусмотренного",
    "назначить административное наказание в виде административного штрафа",
    "признать виновным административный арест",
    "признать виновным обязательные работы КоАП",
]


def _read_ids_file(path):
    """Читает doc id или полные URL (по одному в строке)."""
    ids = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        m = re.search(r"/regular/doc/([A-Za-z0-9]+)", line)
        ids.append(m.group(1) if m else line)
    return list(dict.fromkeys(ids))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=int, default=120, help="сколько документов собрать")
    ap.add_argument("--delay", type=float, default=1.5, help="пауза между запросами, сек")
    ap.add_argument("--ids-file", default=None,
                    help="файл со списком doc id или URL (по строке) — надёжный путь, "
                         "если авто-поиск заблокирован ботозащитой")
    ap.add_argument("--out", default=str(ROOT / "data" / "test_real.xlsx"))
    args = ap.parse_args()

    by_doc = get_doc_articles()
    session = requests.Session()
    rows = []
    seen_docs = set()
    n_docs = 0
    # счётчики для честной статистики отсева
    stat = {"всего": 0, "нет_структуры": 0, "нет_квалификации": 0,
            "не_карательный": 0, "не_в_документории": 0, "взято": 0}

    if args.ids_file:
        id_batches = [_read_ids_file(args.ids_file)]
        print(f"Загружено id из файла: {len(id_batches[0])}")
    else:
        id_batches = [harvest_doc_ids(SEARCH_QUERIES[0], args.target * 4, args.delay, session)]

    for doc_ids in id_batches:
        for did in doc_ids:
            if n_docs >= args.target:
                break
            if did in seen_docs:
                continue
            seen_docs.add(did)
            text = fetch_doc(did, args.delay, session)
            if not text:
                continue
            stat["всего"] += 1
            blocks = split_blocks(text)
            if not blocks.get("ustanovil") or len(blocks["ustanovil"]) < 200:
                stat["нет_структуры"] += 1
                continue
            code, main_art, main_part = parse_main_charge(text)
            if main_art is None:
                stat["нет_квалификации"] += 1
                continue
            if code not in PENAL_CODES:            # только КоАП/УК — где есть состав
                stat["не_карательный"] += 1
                continue
            doc_name = article_in_doc(code, main_art, by_doc)
            if doc_name is None:
                stat["не_в_документории"] += 1
                continue
            for bt, frag in blocks.items():
                if len(frag) < 150:
                    continue
                rows.append({
                    "file": f"sudact_{did}",
                    "category": f"{code} ст.{main_art}",
                    "code": code, "doc_name": doc_name,
                    "block_type": bt,
                    "fragment": frag[:6000],
                    "fragment_length": len(frag),
                    "main_article": main_art,   # строка, напр. "12.21.1" (float ломается на 2 точках)
                    "main_part": main_part,     # строка или None
                    "is_correct_doc": True,
                    "doc_url": f"{BASE}/regular/doc/{did}/",
                })
            stat["взято"] += 1
            n_docs += 1
            print(f"    + {did}  {code} ст.{main_art} ч.{main_part}  ({n_docs}/{args.target})")

    df = pd.DataFrame(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_excel(args.out, index=False)
    n_kept = df["file"].nunique() if len(df) else 0
    print(f"\nСохранено: {args.out}")
    print(f"Документов взято: {n_kept}, строк (блоков): {len(df)}")
    print(f"Статистика отсева (честный сэмпл): {stat}")
    if len(df):
        print("\nПо кодексам:")
        print(df.drop_duplicates("file")["code"].value_counts().to_string())
        print("\nТоп статей:")
        print(df.drop_duplicates("file")["category"].value_counts().head(15).to_string())


if __name__ == "__main__":
    main()
