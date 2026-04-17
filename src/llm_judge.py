"""
LLM-стадия: судья противоречий + генерация объяснения.

Использует корпоративный OpenAI-совместимый прокси (Eliza/OpenRouter).
Токен берётся из переменной окружения SOY_TOKEN:

    export SOY_TOKEN=...        # рабочий OAuth-токен
    python src/pipeline.py --llm

Эндпоинт и формат заголовка повторяют рабочий curl:
    POST https://api.eliza.yandex.net/openrouter/v1/chat/completions
    authorization: OAuth <token>
"""

import os
import re
import json

import requests

ELIZA_URL     = "https://api.eliza.yandex.net/openrouter/v1/chat/completions"
DEFAULT_MODEL = "deepseek/deepseek-v3.1-terminus"


def _post_chat(prompt, token, model, timeout, verify, retries=2):
    """POST с повтором при таймауте/сетевой ошибке. Возвращает content."""
    last_err = None
    for attempt in range(retries + 1):
        try:
            resp = requests.post(
                ELIZA_URL,
                headers={"authorization": f"OAuth {token}", "content-type": "application/json"},
                json={"model": model, "messages": [{"role": "user", "content": prompt}],
                      "temperature": 0.0},
                timeout=timeout, verify=verify,
            )
            resp.raise_for_status()
            body = resp.json()
            payload = body.get("response", body)  # Eliza оборачивает в {"response": ...}
            return payload["choices"][0]["message"]["content"]
        except (requests.exceptions.RequestException, KeyError) as e:
            last_err = e
    raise last_err


PROMPT_TEMPLATE = """\
Ты — юрист-эксперт по российскому законодательству. Тебе дан фрагмент судебного \
постановления и несколько норм кодекса, найденных поисковой системой как наиболее \
релевантные. Нужно проверить правильность правовой квалификации.

ФРАГМЕНТ ПОСТАНОВЛЕНИЯ:
\"\"\"{fragment}\"\"\"

{cited_block}
{cited_article_block}
НОРМЫ-КАНДИДАТЫ (найдены поиском по содержанию, отсортированы по релевантности):
{norms_block}

Задача:
1. Определи, какая из норм-кандидатов РЕАЛЬНО соответствует описанному в фрагменте деянию \
(укажи её индекс [N]; если ни одна не подходит — -1).
2. Сравни норму, которую постановление применяет/цитирует, с той, что следует из содержания.
3. Сделай вывод о наличии противоречия:
   - "противоречие" — постановление применяет/цитирует норму, не соответствующую деянию \
(неверная квалификация, неверная статья/часть, неверная санкция);
   - "следствие" — норма применена правильно, содержание соответствует;
   - "не связано" — фрагмент не содержит правовой квалификации (процедурный/технический текст).

Ответ строго в JSON, без markdown:
{{"relevant_norm_index": <int>, "verdict": "противоречие"|"следствие"|"не связано", \
"is_contradiction": <true|false>, "explanation": "<1-3 предложения по-русски>"}}\
"""


DEED_PROMPT = """\
Ты — юрист-эксперт по КоАП РФ. Нужно проверить, правильную ли часть статьи применил суд.

ОПИСАНИЕ ДЕЯНИЯ (из установочной части постановления):
\"\"\"{deed}\"\"\"

СУД ПРИМЕНИЛ: ст. {article} ч. {part} КоАП РФ.

{cited_part_block}

Вопрос: соответствует ли описанное деяние ИМЕННО части {part} статьи {article}?

ВАЖНО про данные: текст обезличен — адреса, города и регионы заменены на слово «адрес». \
Поэтому НЕ делай вывод о несоответствии из-за отсутствия информации о месте или регионе. \
Если часть содержит территориальный признак (Москва, СПб, область) — считай его выполненным, \
раз место скрыто; это НЕ повод для is_contradiction.

Правила (будь КОНСЕРВАТИВЕН, по умолчанию "соответствует"):
- is_contradiction=true ТОЛЬКО если: (а) описанное деяние относится к явно ИНОМУ типу \
нарушения, чем применённая часть (другой состав), ИЛИ (б) указанной части не существует.
- Если применённая часть формально соответствует деянию — это is_contradiction=false, \
ДАЖЕ если теоретически могла бы подойти и другая часть, или есть процедурные нюансы.
- НЕ придирайся к отсутствию места, даты, точных формулировок — это следствие обезличивания.
- Если суд применил специальную/квалифицированную часть (с территориальным или иным \
отягчающим признаком), а деяние соответствует её базовому составу — это НЕ ошибка, ЕСЛИ \
квалифицирующий признак СКРЫТ обезличиванием (напр. место заменено на «адрес»). Суд вправе \
применить специальную часть.
- НО НАОБОРОТ: если в описании деяния ЯВНО присутствует квалифицирующий факт (например, \
повторность — «ранее привлекался», «повторно в течение года»; наличие отягчающих \
обстоятельств), который образует более специальную часть, а суд применил БАЗОВУЮ часть, \
игнорирующую этот факт, — это ОШИБКА (is_contradiction=true). Явно указанный и \
проигнорированный признак — ошибка; скрытый или отсутствующий — не ошибка.
- Флаг только при ГРУБОМ несоответствии: деяние про совершенно другой состав (напр., \
деяние про алкоголь, а часть про режим пребывания), либо части не существует.
- Если сомневаешься — отвечай is_contradiction=false.

Ответ строго в JSON, без markdown:
{{"is_contradiction": <true|false>, "correct_part": "<номер части или null>", \
"explanation": "<1-2 предложения по-русски>"}}\
"""


def judge_deed_vs_cited(deed, article, part, cited_part_text=None, part_exists=True,
                        code="КоАП", model=DEFAULT_MODEL, token=None, timeout=120,
                        max_norm_chars=4000, verify=None):
    """Консервативный судья: соответствует ли деяние применённой судом части статьи.
    cited_part_text — ПОЛНЫЙ текст статьи (все части), чтобы разворачивались
    перекрёстные ссылки между частями. code — кодекс (КоАП/УК/...)."""
    token = _get_token(token)
    if verify is None:
        verify = _resolve_verify()

    if not part_exists or not cited_part_text:
        cited_part_block = (f"ВАЖНО: части {part} у статьи {article} {code} РФ НЕ СУЩЕСТВУЕТ — "
                            f"это ошибка в номере части.")
    else:
        cited_part_block = (
            f"ТЕКСТ СТАТЬИ {article} {code} РФ ПОЛНОСТЬЮ (все части; суд применил ч. {part}). "
            f"ВАЖНО: части часто ссылаются друг на друга («действия, указанные в части N», "
            f"«то же деяние») — обязательно разворачивай такие ссылки, читая текст нужной части:\n"
            f"{cited_part_text[:max_norm_chars]}")

    prompt = DEED_PROMPT.format(deed=deed[:3000], article=article, part=part,
                                cited_part_block=cited_part_block)
    content = _post_chat(prompt, token, model, timeout, verify)
    try:
        parsed = _parse_json(content)
    except (json.JSONDecodeError, ValueError):
        parsed = {"is_contradiction": None, "correct_part": None, "explanation": content[:300]}
    parsed["raw"] = content
    return parsed


def _get_token(token=None):
    token = token or os.environ.get("SOY_TOKEN")
    if not token:
        raise RuntimeError(
            "Не найден токен. Установи переменную окружения SOY_TOKEN "
            "или передай token=... в judge_contradiction()."
        )
    return token


def _parse_json(content):
    text = content.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```\s*$", "", text)
    # вырезаем первый JSON-объект, если LLM добавила лишний текст
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if m:
        text = m.group(0)
    return json.loads(text)


def _resolve_verify():
    """SSL-проверка для корпоративного эндпоинта.
    SOY_CA_BUNDLE=/path/to/ca.pem  → использовать этот CA (правильный способ)
    SOY_SKIP_SSL_VERIFY=1          → отключить проверку (для внутреннего прокси)
    иначе                          → стандартная проверка (certifi)
    """
    ca = os.environ.get("SOY_CA_BUNDLE")
    if ca:
        return ca
    if os.environ.get("SOY_SKIP_SSL_VERIFY") == "1":
        import urllib3
        urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
        return False
    return True


def _build_cited_article_block(cited, cited_chunks, cited_part_exists, max_norm_chars):
    """Блок с реальным текстом процитированной статьи — чтобы LLM могла
    проверить, существует ли указанная часть, а не домысливать."""
    if not cited:
        return ""
    art = cited["article"]
    if not cited_chunks:
        return (f"ПРОВЕРКА ССЫЛКИ: статьи {art} НЕТ в кодексе КоАП РФ "
                f"(либо номер указан неверно).\n\n")
    parts_present = sorted({c["part"].rstrip('.').rstrip(')') for c in cited_chunks})
    head = f"ТЕКСТ ПРОЦИТИРОВАННОЙ СТАТЬИ (ст. {art} КоАП РФ, для проверки):\n"
    if cited.get("part") and cited_part_exists is False:
        head += (f"ВНИМАНИЕ: у ст. {art} НЕТ части {cited['part']}. "
                 f"Имеющиеся части: {', '.join(parts_present)}.\n")
    body = "\n".join(f"  ч.{c['part']} {c['text'][:max_norm_chars]}" for c in cited_chunks[:8])
    return head + body + "\n\n"


def judge_contradiction(fragment, norms, cited=None, cited_chunks=None,
                        cited_part_exists=None, model=DEFAULT_MODEL,
                        token=None, timeout=90, max_norm_chars=800, verify=None):
    """
    fragment : текст фрагмента постановления
    norms    : список dict {doc, article, part, text, score} (из pipeline.retrieve)
    cited    : dict {article, part} — процитированная в постановлении статья (опц.)
    Возвращает dict: {relevant_norm_index, verdict, is_contradiction, explanation, raw}
    """
    token = _get_token(token)
    if verify is None:
        verify = _resolve_verify()

    norms_block = "\n\n".join(
        f"[{i}] {n['doc']} {n['article']} ч.{n['part']}:\n{n['text'][:max_norm_chars]}"
        for i, n in enumerate(norms)
    )
    if cited:
        part = f" ч.{cited['part']}" if cited.get("part") else ""
        cited_block = f"ПОСТАНОВЛЕНИЕ ССЫЛАЕТСЯ НА: ст. {cited['article']}{part}\n"
    else:
        cited_block = "ПОСТАНОВЛЕНИЕ НЕ СОДЕРЖИТ ЯВНОЙ ССЫЛКИ НА СТАТЬЮ.\n"

    cited_article_block = _build_cited_article_block(
        cited, cited_chunks or [], cited_part_exists, max_norm_chars
    )

    prompt = PROMPT_TEMPLATE.format(
        fragment=fragment[:3000], cited_block=cited_block,
        cited_article_block=cited_article_block, norms_block=norms_block
    )

    content = _post_chat(prompt, token, model, timeout, verify)

    try:
        parsed = _parse_json(content)
    except (json.JSONDecodeError, ValueError):
        parsed = {"relevant_norm_index": None, "verdict": None,
                  "is_contradiction": None, "explanation": content[:500]}
    parsed["raw"] = content
    return parsed
