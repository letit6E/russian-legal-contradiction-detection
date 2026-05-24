"""
Гибридная детекция: ретривер (кэш) + LLM-подтверждение. Локально, без GPU.

Логика:
  - часть не существует → противоречие (детерминированно);
  - ретривер НАШЁЛ цитату в норме деяния → consistent (доверяем, не зовём LLM);
  - ретривер ЗАФЛАГАЛ (цитаты нет в top-k) → LLM-судья подтверждает/снимает флаг.
LLM работает только на зафлаганных делах → убирает ложные срабатывания ретривера,
сохраняя его recall. Переиспользует data/benchmark/e2e_retrieval_results.json (GPU-кэш).

Запуск:
    SOY_SKIP_SSL_VERIFY=1 python src/evaluate_hybrid.py
"""

import json
import argparse
from pathlib import Path

import pandas as pd

from pipeline import ROOT
from evaluate_benchmark_e2e import (build_article_index, full_article_text,
                                    _norm_art, _norm_part, metrics)
from llm_judge import judge_deed_vs_cited

CODE_DOC = {"КоАП": "КоАП", "УК": "УК РФ", "УПК": "УПК", "КАС": "КАС",
            "УИК": "УИК", "ГПК": "ГПК", "ГК": "ГК РФ"}


def main(results_path, bench_path):
    art_idx = build_article_index()
    res = json.load(open(results_path))
    # deed-тексты из бенчмарка
    df = pd.read_excel(bench_path)
    deed = {r["file"]: r["fragment"] for _, r in df.iterrows() if r["block_type"] == "ustanovil"}

    out = []
    n_llm = 0
    for r in res["rows"]:
        code, art, part = r["code"], r["cited_article"], r["cited_part"]
        true_err = r["true_err"]
        src_retr = r["src"]
        parts = art_idx.get((code, art), {})

        if src_retr == "rule(no_part)":
            pred, src = True, "rule(no_part)"
        elif r["pred_err"] is False:
            pred, src = False, "retrieval(consistent)"   # ретривер нашёл цитату → доверяем
        else:
            # ретривер зафлагал → подтверждаем LLM
            d = deed.get(r["file"], "")
            if not d:
                pred, src = r["pred_err"], "retrieval(no_deed)"
            else:
                try:
                    j = judge_deed_vs_cited(d, art, part or "1",
                                            cited_part_text=full_article_text(parts),
                                            part_exists=True, code=code)
                    ic = j.get("is_contradiction")
                    pred = bool(ic) if ic is not None else r["pred_err"]
                    src = "hybrid(llm)"; n_llm += 1
                except Exception as e:
                    pred, src = r["pred_err"], f"llm_err"
        out.append({**r, "pred_err": pred, "src": src})

    print(f"LLM-вызовов (только на зафлаганных): {n_llm}")
    m = metrics([{"true_err": r["true_err"], "pred_err": r["pred_err"]} for r in out])
    print(f"\nГИБРИД (retrieval + LLM-подтверждение): {m}")
    for code in sorted(set(r["code"] for r in out)):
        mc = metrics([{"true_err": r["true_err"], "pred_err": r["pred_err"]}
                      for r in out if r["code"] == code])
        print(f"  [{code}] {mc}")

    json.dump({"metrics": m, "rows": out},
              open(Path(results_path).with_name("e2e_hybrid_results.json"), "w"),
              ensure_ascii=False, indent=2)
    print(f"\nСохранено: {Path(results_path).with_name('e2e_hybrid_results.json')}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(ROOT / "data" / "benchmark" / "e2e_retrieval_results.json"))
    ap.add_argument("--data", default=str(ROOT / "data" / "benchmark" / "benchmark.xlsx"))
    args = ap.parse_args()
    main(args.results, args.data)
