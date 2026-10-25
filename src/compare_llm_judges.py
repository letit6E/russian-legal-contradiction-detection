"""
Сравнение LLM-судей на e2e_retrieval_results_tk.jsonl.

Запуск:
    python src/compare_llm_judges.py \\
        --input  data/benchmark/e2e_retrieval_results_tk.jsonl \\
        --output data/benchmark/llm_comparison.json \\
        --n 100          # сколько постановлений на модель (None = все 296)

Нужен SOY_TOKEN в окружении.
"""

import os, json, time, argparse, requests
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

BASE = "https://api.eliza.yandex.net"

# Прямой lookup корпуса (все части всех статей) — не зависит от retrieval
import sys as _sys
_sys.path.insert(0, str(ROOT / "src"))
try:
    from retrieval.chunking import load_all_chunks as _load_chunks
    _corpus_chunks = _load_chunks(ROOT / "data" / "raw" / "Кодексы и инструкции")
    # (doc_name, article_num, part_num) -> text
    CORPUS_LOOKUP: dict = {}
    for _c in _corpus_chunks:
        import re as _re
        _m = _re.search(r'(\d+(?:\.\d+)*)', _c['article'])
        if _m:
            CORPUS_LOOKUP[(_c['doc_name'], _m.group(1).rstrip('.'), _c['part'].rstrip('.').rstrip(')'))] = _c['text']
    print(f"Корпус загружен: {len(CORPUS_LOOKUP)} чанков")
except Exception as _e:
    CORPUS_LOOKUP = {}
    print(f"Корпус не загружен (локально): {_e}")

MODELS = [
    # (label, model_id, endpoint_path)        — порядок: дешёвые сначала
    ("GPT-4o-mini",       "gpt-4o-mini",                                "/openai/v1/chat/completions"),
    ("DeepSeek-V3.1",     "deepseek/deepseek-v3.1-terminus",            "/openrouter/v1/chat/completions"),
    ("Gemini-2.5-Flash",  "google/gemini-2.5-flash",                    "/openrouter/v1/chat/completions"),
    ("GPT-4.1",           "gpt-4.1",                                    "/openai/v1/chat/completions"),
    ("GigaChat-Pro",      "GigaChat-Pro",                               "/gigachat/api/v1/chat/completions"),
    ("Claude-Sonnet-4-6", "claude-sonnet-4-6",                          "/anthropic/v1/messages"),
]


# ── Промпт (из llm_judge.py) ──────────────────────────────────────────

DEED_PROMPT = """\
Ты — юрист-эксперт по российскому законодательству. Нужно проверить, правильную ли норму применил суд.

ОПИСАНИЕ ДЕЯНИЯ / ОБСТОЯТЕЛЬСТВ (установочная часть):
\"\"\"{deed}\"\"\"

СУД ПРИМЕНИЛ: {cite} {code} РФ.

{cited_text_block}

Вопрос: соответствует ли описанное деяние ИМЕННО {cite} {code} РФ?

Правила (будь КОНСЕРВАТИВЕН, по умолчанию "соответствует"):
- is_contradiction=true ТОЛЬКО если деяние явно относится к ДРУГОМУ составу, либо указанной части не существует.
- Обезличивание (адрес→«адрес», ФИО→вымышленные) НЕ является основанием для флага.
- Если сомневаешься — отвечай is_contradiction=false.

Ответ строго в JSON, без markdown:
{{"is_contradiction": <true|false>, "explanation": "<1-2 предложения по-русски>"}}\
"""


CODE_DOC = {'КоАП': 'КоАП', 'УК': 'УК РФ', 'ТК': 'ТК РФ', 'УПК': 'УПК',
            'ГК': 'ГК РФ', 'КАС': 'КАС'}

def build_prompt(rec: dict) -> str:
    code   = rec["code"]
    c_art  = rec["cited_article"]
    c_part = rec["cited_part"] or ""
    cite   = f"ст. {c_art} ч.{c_part}" if c_part else f"ст. {c_art}"
    deed   = rec["ustanovil"][:2500]
    csub   = CODE_DOC.get(code, code)

    # Берём текст нормы напрямую из корпуса, не из retrieval
    # Сначала пытаемся найти конкретную часть, затем всю статью
    cited_texts = []
    if CORPUS_LOOKUP:
        # Ищем все части этой статьи в корпусе (по doc_name с csub)
        for (doc, art, part), text in CORPUS_LOOKUP.items():
            if csub in doc and art == c_art:
                cited_texts.append((part, text))
        cited_texts.sort(key=lambda x: x[0])  # по номеру части
    else:
        # Fallback: из retrieval (если корпус не загружен — сервер)
        same = [n for n in rec.get("retrieved", [])
                if n.get("article", "").strip().split()[-1].rstrip(".") == c_art]
        cited_texts = [(n["part"], n["text"]) for n in same[:6]]

    if cited_texts:
        body = "\n".join(f"ч.{p}: {t[:500]}" for p, t in cited_texts[:6])
        cited_block = f"ТЕКСТ СТАТЬИ {c_art} {code} РФ (все части):\n{body}\n"
    else:
        cited_block = (f"ВНИМАНИЕ: статья {c_art} {code} РФ не найдена в корпусе — "
                       f"вероятно, такой статьи или части не существует.\n")

    return DEED_PROMPT.format(deed=deed, cite=cite, code=code, cited_text_block=cited_block)


# ── HTTP-вызов ────────────────────────────────────────────────────────

def call_llm(prompt: str, model_id: str, endpoint: str, token: str,
             timeout: int = 90) -> tuple[str, dict]:
    """Возвращает (content, usage_dict). Поддерживает OpenAI и Anthropic форматы."""
    url = BASE + endpoint
    is_anthropic = "/anthropic/" in endpoint

    if is_anthropic:
        headers = {"Authorization": f"Bearer {token}",
                   "Content-Type": "application/json",
                   "anthropic-version": "2023-06-01"}
        payload = {"model": model_id, "max_tokens": 512,
                   "messages": [{"role": "user", "content": prompt}]}
    else:
        headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
        payload = {"model": model_id, "temperature": 0.0,
                   "messages": [{"role": "user", "content": prompt}]}

    resp = requests.post(url, headers=headers, json=payload, timeout=timeout, verify=False)
    resp.raise_for_status()
    body = resp.json()

    # Eliza оборачивает ответ: {"key":..., "response": <тело>}
    inner = body.get("response", body)

    if is_anthropic:
        content = inner["content"][0]["text"]
        usage   = {"prompt_tokens":     inner.get("usage", {}).get("input_tokens", 0),
                   "completion_tokens": inner.get("usage", {}).get("output_tokens", 0)}
    else:
        content = inner["choices"][0]["message"]["content"]
        usage   = inner.get("usage", {})

    return content, usage


def parse_verdict(content: str) -> bool | None:
    import re
    t = content.strip()
    t = re.sub(r"^```(?:json)?\s*", "", t); t = re.sub(r"\s*```\s*$", "", t)
    m = re.search(r"\{.*\}", t, re.DOTALL)
    if not m: return None
    try:
        d = json.loads(m.group(0))
        v = d.get("is_contradiction")
        if isinstance(v, bool): return v
        if isinstance(v, str):  return v.lower() == "true"
    except Exception:
        pass
    return None


# ── Метрики ───────────────────────────────────────────────────────────

def metrics(rows: list[dict], key: str = "llm_pred") -> dict:
    tp = fp = tn = fn = skip = 0
    for r in rows:
        t    = r["true_err"]
        pred = r.get(key)
        if pred is None: skip += 1; continue
        if t and pred:      tp += 1
        elif t and not pred: fn += 1
        elif not t and pred: fp += 1
        else:                tn += 1
    n = tp + fp + tn + fn
    pr = tp/(tp+fp) if tp+fp else 0
    rc = tp/(tp+fn) if tp+fn else 0
    f1 = 2*pr*rc/(pr+rc) if pr+rc else 0
    return {"n": n, "skip": skip,
            "accuracy":  round((tp+tn)/n, 3) if n else 0,
            "precision": round(pr, 3), "recall": round(rc, 3), "f1": round(f1, 3),
            "tp": tp, "fp": fp, "tn": tn, "fn": fn}


# ── Основной цикл ─────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input",  default="data/benchmark/e2e_retrieval_results_tk.jsonl")
    ap.add_argument("--output", default="data/benchmark/llm_comparison.json")
    ap.add_argument("--n",      type=int, default=None, help="кол-во примеров на модель")
    ap.add_argument("--delay",  type=float, default=0.5)
    ap.add_argument("--models", nargs="*", help="метки моделей для запуска (по умолчанию — все)")
    ap.add_argument("--hybrid", action="store_true",
                    help="Гибридный режим: LLM только на retrieval-флагах (pred_err=True)")
    args = ap.parse_args()

    token = os.environ.get("SOY_TOKEN") or os.environ.get("LLM_API_KEY")
    if not token:
        raise RuntimeError("Задай SOY_TOKEN или LLM_API_KEY")

    in_path  = ROOT / args.input
    out_path = ROOT / args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)

    recs = [json.loads(l) for l in open(in_path)]
    if args.n:
        # берём сбалансированную выборку
        correct = [r for r in recs if not r["true_err"]][:args.n//2]
        errors  = [r for r in recs if r["true_err"]][:args.n//2]
        recs = correct + errors
        import random; random.seed(42); random.shuffle(recs)

    print(f"Постановлений: {len(recs)}  (true_err: {sum(r['true_err'] for r in recs)})")

    # загружаем уже посчитанные результаты
    results = {}
    if out_path.exists():
        with open(out_path) as f:
            results = json.load(f)

    run_models = [m for m in MODELS if (args.models is None or m[0] in args.models)]

    for label, model_id, endpoint in run_models:
        print(f"\n{'='*60}")
        print(f"Модель: {label}  ({model_id})")
        print(f"{'='*60}")

        mode_suffix = "_hybrid" if args.hybrid else ""
        cache_key = f"preds_{label}{mode_suffix}"
        done_ids  = set(results.get(cache_key, {}).keys())

        preds: dict = dict(results.get(cache_key, {}))
        errors_count = 0
        total_in_tok  = results.get(f"tokens_{label}{mode_suffix}", {}).get("input", 0)
        total_out_tok = results.get(f"tokens_{label}{mode_suffix}", {}).get("output", 0)
        total_time_s  = results.get(f"tokens_{label}{mode_suffix}", {}).get("time_s", 0.0)
        t_start = time.time()

        for i, rec in enumerate(recs):
            rid = rec["id"]
            if rid in done_ids:
                continue

            # детерминированное правило: несуществующая часть
            if rec.get("det_src") == "rule(no_part)":
                preds[rid] = True
                continue

            # гибридный режим: LLM только на случаях, помеченных retrieval
            if args.hybrid and not rec.get("pred_err"):
                preds[rid] = False
                continue

            prompt = build_prompt(rec)
            try:
                content, usage = call_llm(prompt, model_id, endpoint, token)
                verdict = parse_verdict(content)
                total_in_tok  += usage.get("prompt_tokens", 0)
                total_out_tok += usage.get("completion_tokens", 0)
            except Exception as e:
                print(f"  [{i+1}] {rid} ERROR: {e}")
                errors_count += 1
                verdict = None
                if errors_count >= 5:
                    print("  Слишком много ошибок — пропускаем модель")
                    break

            preds[rid] = verdict
            total_time_s = time.time() - t_start
            tag  = ("ERR" if verdict else "OK ") if verdict is not None else "???"
            true = "err" if rec["true_err"] else "ok "
            print(f"  [{i+1}/{len(recs)}] {rid} [{rec['code']}] true={true} pred={tag}"
                  f"  tok_in={total_in_tok} tok_out={total_out_tok} t={total_time_s:.0f}s")
            time.sleep(args.delay)

        results[f"tokens_{label}{mode_suffix}"] = {
            "input": total_in_tok, "output": total_out_tok,
            "time_s": round(time.time() - t_start, 1),
        }

        # считаем метрики
        rows_with_pred = [
            {**r, "llm_pred": preds.get(r["id"])} for r in recs
        ]
        m = metrics(rows_with_pred)
        # по кодексам
        per_code = {}
        for code in ["КоАП", "УК", "ТК"]:
            sub = [x for x in rows_with_pred if x["code"] == code]
            per_code[code] = metrics(sub)

        results[cache_key] = preds
        results[f"metrics_{label}{mode_suffix}"] = {"all": m, "per_code": per_code}

        # сохраняем после каждой модели
        with open(out_path, "w") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)

        print(f"\n  [{label}] all: acc={m['accuracy']} pre={m['precision']} rec={m['recall']} F1={m['f1']}")
        for code, cm in per_code.items():
            print(f"    [{code}] acc={cm['accuracy']} pre={cm['precision']} rec={cm['recall']} F1={cm['f1']}")

    # ── Итоговая сводка ───────────────────────────────────────────────
    print(f"\n{'='*80}")
    print("ИТОГО")
    print(f"{'='*80}")
    print(f"{'Модель':<22} {'Acc':>6} {'Pre':>6} {'Rec':>6} {'F1':>6}  "
          f"{'TP':>4} {'FP':>4} {'FN':>4}  {'Tok_in':>8} {'Time_s':>7}")
    print("-" * 80)
    for label, _, _ in run_models:
        m = results.get(f"metrics_{label}{mode_suffix}", {}).get("all", {})
        t = results.get(f"tokens_{label}{mode_suffix}", {})
        if not m: continue
        print(f"{label:<22} {m['accuracy']:>6.3f} {m['precision']:>6.3f} "
              f"{m['recall']:>6.3f} {m['f1']:>6.3f}  "
              f"{m['tp']:>4} {m['fp']:>4} {m['fn']:>4}  "
              f"{t.get('input',0):>8} {t.get('time_s',0):>6.0f}s")

    print(f"\nСохранено: {out_path}")


if __name__ == "__main__":
    import urllib3; urllib3.disable_warnings()
    main()
