"""
Быстрая сквозная детекция противоречий на бенчмарке (КоАП + УК).

Архитектура детекции (retrieval НЕ нужен — цитата извлекается из резолютивной
части тривиально, а LLM-судья сравнивает деяние с ПОЛНЫМ текстом цитируемой статьи):
  1. cited (code, article, part) — что суд применил (из benchmark);
  2. если такой части нет в кодексе → противоречие (детерминированно);
  3. иначе LLM-судья: соответствует ли деяние (ustanovil) цитируемой статье;
  4. сравниваем с меткой is_correct_doc.

Запуск:
    SOY_SKIP_SSL_VERIFY=1 python src/evaluate_benchmark_e2e.py --data data/benchmark/benchmark.xlsx

Метрики: accuracy / precision / recall / F1 (positive = противоречие).
"""

import re
import json
import argparse
from collections import defaultdict
from pathlib import Path

import pandas as pd

from pipeline import ROOT
from retrieval.chunking import load_all_chunks
from llm_judge import judge_deed_vs_cited

# код в данных → имя(имена) документа документория
CODE_DOCS = {"КоАП": ["КоАП РФ"], "УК": ["УК РФ"], "УПК": ["УПК РФ"],
             "КАС": ["КАС РФ"], "УИК": ["УИК РФ"], "ГПК": ["ГПК РФ"],
             "ГК": ["ГК РФ ч.1", "ГК РФ ч.2", "ГК РФ ч.3", "ГК РФ ч.4"]}


def _norm_part(x):
    s = str(x).rstrip(".").rstrip(")")
    try:
        f = float(s); return str(int(f)) if f == int(f) else str(f)
    except ValueError:
        return s


def _norm_art(x):
    m = re.search(r"(\d+(?:\.\d+)*)", str(x))
    return m.group(1).rstrip(".") if m else None


def build_article_index():
    """(code, article) -> {part_norm: text}, + полный текст статьи."""
    chunks = load_all_chunks(ROOT / "data" / "raw" / "Кодексы и инструкции")
    doc_to_code = {}
    for code, docs in CODE_DOCS.items():
        for d in docs:
            doc_to_code[d] = code
    idx = defaultdict(dict)       # (code, art) -> {part: text}
    for c in chunks:
        code = doc_to_code.get(c["doc_name"])
        if not code:
            continue
        art = _norm_art(c["article"])
        if art:
            idx[(code, art)][_norm_part(c["part"])] = c["text"]
    return idx


def full_article_text(parts_dict):
    """Склеивает все части статьи в один текст (заголовок один раз)."""
    items = list(parts_dict.values())
    if not items:
        return ""
    title = items[0].split("\n", 1)[0]
    bodies = [t.split("\n", 1)[1] if "\n" in t else t for t in items]
    return title + "\n" + "\n".join(bodies)


def metrics(rows):
    tp = fp = tn = fn = 0
    for r in rows:
        t, p = r["true_err"], r["pred_err"]
        if p is None:
            continue
        if t and p: tp += 1
        elif t and not p: fn += 1
        elif not t and p: fp += 1
        else: tn += 1
    n = tp + fp + tn + fn
    prec = tp / (tp + fp) if (tp + fp) else 0
    rec = tp / (tp + fn) if (tp + fn) else 0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0
    return {"accuracy": round((tp + tn) / n, 3) if n else 0,
            "precision": round(prec, 3), "recall": round(rec, 3), "f1": round(f1, 3),
            "tp": tp, "fp": fp, "tn": tn, "fn": fn, "n": n}


CODE_TOKEN_DOC = {"КоАП": "КоАП", "УК": "УК РФ", "УПК": "УПК", "КАС": "КАС",
                  "УИК": "УИК", "ГПК": "ГПК", "ГК": "ГК РФ"}


def main(data, mode="retrieval", use_reranker=True, top_k=10):
    art_idx = build_article_index()
    df = pd.read_excel(data)
    files = {}
    for _, r in df.iterrows():
        f = files.setdefault(r["file"], {})
        if r["block_type"] == "ustanovil":
            f["deed"] = r["fragment"]
        f["code"] = r["code"]
        f["cited_article"] = _norm_art(r["cited_article"])
        f["cited_part"] = _norm_part(r["cited_part"]) if pd.notna(r["cited_part"]) else None
        f["is_correct"] = bool(r["is_correct_doc"])

    pipe = None
    if mode in ("retrieval", "hybrid"):
        from pipeline import LegalContradictionPipeline
        pipe = LegalContradictionPipeline(use_reranker=use_reranker, use_nli=False, use_llm=False)

    def retr_articles(deed):
        """retrieve(деяние) → множество (article, part) и (article) из top-k."""
        norms = pipe.retrieve(deed, top_k=top_k)
        arts, artparts = set(), set()
        for nrm in norms:
            a = _norm_art(nrm["article"])
            arts.add((nrm["doc"], a))
            artparts.add((nrm["doc"], a, _norm_part(nrm["part"])))
        return arts, artparts

    rows = []
    for fid, f in files.items():
        deed = f.get("deed", "")
        code, art, part = f["code"], f["cited_article"], f["cited_part"]
        parts = art_idx.get((code, art), {})
        part_exists = part is None or part in parts
        csub = CODE_TOKEN_DOC.get(code, code)

        pred_err, src, reason = None, "skip", ""
        if not part_exists:
            pred_err, src, reason = True, "rule(no_part)", f"части {part} нет у ст.{art} {code}"
        elif mode == "llm" and deed:
            try:
                j = judge_deed_vs_cited(deed, art, part or "1",
                                        cited_part_text=full_article_text(parts),
                                        part_exists=True, code=code)
                ic = j.get("is_contradiction")
                pred_err = bool(ic) if ic is not None else None
                src, reason = "llm", j.get("explanation", "")[:140]
            except Exception as e:
                src, reason = "llm_err", str(e)[:80]
        elif mode in ("retrieval", "hybrid") and deed:
            # ретривер ищет норму ПО ДЕЯНИЮ; противоречие = цитата не совпала с найденным
            arts, artparts = retr_articles(deed)
            cited_art_in = any(csub in d and a == art for (d, a) in arts)
            cited_full_in = any(csub in d and a == art and p == part for (d, a, p) in artparts)
            if mode == "retrieval":
                pred_err = not cited_full_in
                src = "retrieval"
                reason = ("цитата совпала с нормой деяния" if cited_full_in
                          else ("статья деяния иная" if not cited_art_in else "часть деяния иная"))
            else:  # hybrid: ретривер дал кандидата, LLM подтверждает (если статья совпала)
                if not cited_art_in:
                    pred_err, src, reason = True, "hybrid(retr)", "деяние соответствует другой статье"
                else:
                    try:
                        j = judge_deed_vs_cited(deed, art, part or "1",
                                                cited_part_text=full_article_text(parts),
                                                part_exists=True, code=code)
                        ic = j.get("is_contradiction")
                        pred_err = bool(ic) if ic is not None else None
                        src, reason = "hybrid(llm)", j.get("explanation", "")[:120]
                    except Exception as e:
                        src, reason = "hybrid_err", str(e)[:80]

        true_err = not f["is_correct"]
        rows.append({"file": fid, "code": code, "true_err": true_err, "pred_err": pred_err,
                     "src": src, "cited": f"ст.{art} ч.{part}", "reason": reason})
        mark = "✓" if pred_err == true_err else ("✗" if pred_err is not None else "?")
        tag = "ERR" if true_err else "OK "
        print(f"  [{tag}] {mark} pred={str(pred_err):5s} [{src:13s}] {code} ст.{art} ч.{part}")

    m = metrics(rows)
    print("\n" + "=" * 64)
    print(f"СКВОЗНАЯ ДЕТЕКЦИЯ (бенчмарк, positive=противоречие): {m}")
    # по кодексам
    for code in sorted(set(r["code"] for r in rows)):
        mc = metrics([r for r in rows if r["code"] == code])
        print(f"  [{code}] {mc}")

    out = {"metrics": m, "rows": rows}
    Path(data).with_name("e2e_results.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nСохранено: {Path(data).with_name('e2e_results.json')}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "benchmark" / "benchmark.xlsx"))
    ap.add_argument("--mode", choices=["retrieval", "llm", "hybrid"], default="retrieval",
                    help="retrieval=ретривер по деянию vs цитата; llm=верификация цитаты; hybrid=оба")
    ap.add_argument("--no-reranker", action="store_true")
    ap.add_argument("--top_k", type=int, default=10)
    args = ap.parse_args()
    main(args.data, mode=args.mode, use_reranker=not args.no_reranker, top_k=args.top_k)
