"""
Сквозная оценка пайплайна на тестовых постановлениях (кросс-блочная детекция).

Постановка задачи (по структуре тестовых данных):
  Ошибка = в резолютивной части подменён номер ЧАСТИ статьи, при этом описание
  деяния (установочная часть) корректное. Детекция:
     deed (ustanovil) → RAG находит истинную норму
     verdict (postanovil) → применённая судом часть
     противоречие, если применённая часть не существует или не соответствует деянию.

Метки: data/test_dataset.xlsx, is_correct_doc (True = верно, False = подменён номер).

Запуск:
    python src/evaluate_e2e.py            # эвристика (article-level), без LLM
    SOY_SKIP_SSL_VERIFY=1 \\
      python src/evaluate_e2e.py --llm    # + LLM (детерминированная проверка + семантика)

Результат → data/e2e_eval.json
"""

import json
import argparse
from pathlib import Path

import pandas as pd

from pipeline import LegalContradictionPipeline, ROOT

TEST_XLSX = ROOT / "data" / "test_dataset.xlsx"
OUT_PATH  = ROOT / "data" / "e2e_eval.json"


def _metrics(rows):
    tp = fp = tn = fn = 0
    for r in rows:
        true_err, pred = r["is_error_true"], r["pred_error"]
        if pred is None:
            continue
        if true_err and pred: tp += 1
        elif true_err and not pred: fn += 1
        elif not true_err and pred: fp += 1
        else: tn += 1
    n = tp + fp + tn + fn
    prec = tp / (tp + fp) if (tp + fp) else 0
    rec = tp / (tp + fn) if (tp + fn) else 0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0
    return {"accuracy": round((tp + tn) / n, 3) if n else 0,
            "precision": round(prec, 3), "recall": round(rec, 3), "f1": round(f1, 3),
            "tp": tp, "fp": fp, "tn": tn, "fn": fn, "n": n}


def main(use_llm=False, top_k=5):
    df = pd.read_excel(TEST_XLSX).drop_duplicates(subset=["file", "fragment"])
    df = df[df["main_article"].notna()]

    # собираем по файлу: deed (ustanovil) + verdict (postanovil)
    files = {}
    for _, r in df.iterrows():
        f = files.setdefault(r["file"], {"file": r["file"],
                                         "is_correct_doc": bool(r["is_correct_doc"]),
                                         "deed": None, "verdict": None})
        if r["block_type"] == "ustanovil" and (f["deed"] is None or len(r["fragment"]) > len(f["deed"])):
            f["deed"] = r["fragment"]
        if r["block_type"] == "postanovil":
            f["verdict"] = r["fragment"]

    pipe = LegalContradictionPipeline(use_reranker=True, use_nli=False, use_llm=use_llm)

    rows = []
    for f in files.values():
        deed = f["deed"] or f["verdict"]
        verdict = f["verdict"] or f["deed"]
        res = pipe.detect_ruling(deed, verdict, top_k=top_k)
        pred_error = (res["flag"] == "contradiction") if res["flag"] != "no_citation" else None
        rec = {
            "file": f["file"],
            "is_error_true": not f["is_correct_doc"],
            "pred_error": pred_error,
            "flag": res["flag"],
            "cited": res.get("cited"),
            "reason": res.get("reason"),
            "source": res.get("source"),
        }
        rows.append(rec)
        tag = "ERR" if rec["is_error_true"] else "OK "
        mark = "✓" if (rec["pred_error"] == rec["is_error_true"]) else "✗"
        cite = rec["cited"]
        cite_s = f"ч.{cite['part']} ст.{cite['article']}" if cite else "—"
        print(f"  [{tag}] {mark} pred_err={str(pred_error):5s} [{cite_s:16s}] "
              f"{f['file'][:42]}\n        → {rec['reason']}")

    m = _metrics(rows)
    print("\n" + "=" * 70)
    print(f"{'LLM' if use_llm else 'ЭВРИСТИКА (article-level)'}: {m}")

    result = {"mode": "llm" if use_llm else "heuristic", "metrics": m, "files": rows}
    with open(OUT_PATH, "w") as fh:
        json.dump(result, fh, ensure_ascii=False, indent=2)
    print(f"Сохранено: {OUT_PATH}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", action="store_true")
    ap.add_argument("--top_k", type=int, default=5)
    args = ap.parse_args()
    main(use_llm=args.llm, top_k=args.top_k)
