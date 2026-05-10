"""
Selenium-харвестер ссылок на судебные постановления с sudact.ru.

Зачем: обычный requests-поиск sudact отдаёт боту общую выдачу (фильтр не
работает). Реальный браузер обходит это. Скрипт делает поисковые запросы,
листает страницы и собирает ссылки /regular/doc/... в файл.

Установка:
    pip install selenium          # Selenium 4.6+ сам подтянет chromedriver

Запуск:
    python scripts/harvest_sudact_selenium.py --pages 12 --out data/sudact_ids.txt
    # откроется окно Chrome; если выскочит капча — реши её руками, скрипт продолжит

Дальше:
    python scripts/scrape_sudact.py --ids-file data/sudact_ids.txt --target 120

Опции:
    --headless     без окна браузера (не рекомендуется — не решить капчу)
    --manual       ручной режим: сам ищешь в открытом браузере, Enter в консоли —
                   скрипт собирает ссылки с текущей выдачи и листает дальше
"""

import re
import sys
import time
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SEARCH = "https://sudact.ru/regular/"

# sudact фильтрует ТОЛЬКО в реальном браузере (через requests параметры игнорируются).
# Фильтр по статье = regular-lawchunkinfo. Стратифицированный сбор по широкому
# списку карательных статей (КоАП + УК) разных глав — не подбор ради цифр,
# скрапер всё равно сверяет реальный состав из текста.
LAW_ARTICLES = [
    # КоАП — разные главы
    "12.8 КоАП", "12.26 КоАП", "12.15 КоАП", "12.27 КоАП", "12.24 КоАП",
    "20.1 КоАП", "20.25 КоАП", "6.9 КоАП", "19.3 КоАП", "5.61 КоАП",
    "7.27 КоАП", "14.1 КоАП", "18.8 КоАП", "8.2 КоАП", "19.15.1 КоАП",
    # УК — разные главы
    "158 УК", "159 УК", "161 УК", "228 УК", "264 УК",
    "111 УК", "119 УК", "166 УК", "222 УК", "327 УК",
]
STAGE_PERVAYA = "10"  # regular-workflow_stage = первая инстанция


def make_driver(headless):
    from selenium import webdriver
    from selenium.webdriver.chrome.options import Options
    opts = Options()
    if headless:
        opts.add_argument("--headless=new")
    opts.add_argument("--window-size=1280,1000")
    opts.add_argument("--disable-blink-features=AutomationControlled")
    opts.add_experimental_option("excludeSwitches", ["enable-automation"])
    return webdriver.Chrome(options=opts)


def harvest_links(driver):
    """Собирает все /regular/doc/ ссылки с текущей страницы."""
    from selenium.webdriver.common.by import By
    out = set()
    for a in driver.find_elements(By.CSS_SELECTOR, "a[href*='/regular/doc/']"):
        href = a.get_attribute("href") or ""
        m = re.search(r"/regular/doc/([A-Za-z0-9]+)", href)
        if m:
            out.add(m.group(1))
    return out


def _page_links(driver):
    """Ссылки пагинации с текущей (отфильтрованной) выдачи — несут фильтр."""
    from selenium.webdriver.common.by import By
    hrefs = []
    for a in driver.find_elements(By.CSS_SELECTOR, "a[href*='page=']"):
        h = a.get_attribute("href") or ""
        if "/regular" in h and h not in hrefs:
            hrefs.append(h)
    return hrefs


def run_auto(driver, pages, delay):
    """Стратифицированный сбор: для каждой статьи программно сабмитим форму
    (реальный сабмит в браузере фильтрует, в отличие от URL-параметров),
    собираем ссылки и листаем выдачу по её же пагинационным ссылкам."""
    from selenium.webdriver.common.by import By
    from selenium.webdriver.common.keys import Keys

    ids = set()
    for law in LAW_ARTICLES:
        before_law = len(ids)
        try:
            driver.get(SEARCH)
            time.sleep(delay)
            fld = driver.find_element(By.NAME, "regular-lawchunkinfo")
            fld.clear()
            fld.send_keys(law)
            # сабмит: пробуем кнопку поиска, иначе Enter
            submitted = False
            for sel in ("button[type=submit]", "input[type=submit]",
                        "button.btn-search", "#regular-search button"):
                btns = driver.find_elements(By.CSS_SELECTOR, sel)
                if btns:
                    btns[0].click(); submitted = True; break
            if not submitted:
                fld.send_keys(Keys.RETURN)
            time.sleep(delay)
        except Exception as e:
            print(f"  [{law}] не удалось сабмитить форму: {e}")
            continue

        ids |= harvest_links(driver)
        # пагинация по ссылкам отфильтрованной выдачи
        seen_pages = set()
        for href in _page_links(driver)[: pages - 1]:
            if href in seen_pages:
                continue
            seen_pages.add(href)
            driver.get(href)
            time.sleep(delay)
            ids |= harvest_links(driver)
        print(f"  [{law}] +{len(ids)-before_law} (всего {len(ids)})")
    return ids


def run_manual(driver, delay):
    """Ручной режим: ты сам ищешь и листаешь в браузере, скрипт собирает ссылки.

    Инструкция:
      1. В открывшемся окне sudact задай фильтр «Статья закона» (напр. '18.8 КоАП'),
         «Инстанция» = Первая инстанция, нажми «Найти».
      2. Вернись в консоль, нажми Enter — соберутся ссылки с текущей страницы.
      3. Пролистни на следующую страницу В БРАУЗЕРЕ, снова Enter. И так далее.
      4. Смени статью в браузере → собирай дальше. 'q' — закончить.
    """
    driver.get(SEARCH)
    print("\n" + "=" * 64)
    print("Открыт sudact. Настрой поиск (Статья закона + Первая инстанция).")
    print("Enter — собрать ссылки с ТЕКУЩЕЙ страницы | q — закончить")
    print("=" * 64)
    ids = set()
    while True:
        cmd = input(f"[собрано {len(ids)}] Enter/q: ").strip().lower()
        if cmd == "q":
            break
        before = len(ids)
        ids |= harvest_links(driver)
        print(f"  +{len(ids)-before}  (всего {len(ids)})")
    return ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pages", type=int, default=12, help="страниц на запрос (авто-режим)")
    ap.add_argument("--delay", type=float, default=2.0)
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--manual", action="store_true")
    ap.add_argument("--out", default=str(ROOT / "data" / "sudact_ids.txt"))
    args = ap.parse_args()

    driver = make_driver(args.headless)
    try:
        ids = run_manual(driver, args.delay) if args.manual else run_auto(driver, args.pages, args.delay)
    finally:
        driver.quit()

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text("\n".join(sorted(ids)), encoding="utf-8")
    print(f"\nСохранено id: {len(ids)} → {args.out}")
    print(f"Дальше: python scripts/scrape_sudact.py --ids-file {args.out} --target 120")


if __name__ == "__main__":
    main()
