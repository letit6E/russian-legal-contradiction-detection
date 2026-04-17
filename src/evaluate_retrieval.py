"""
Retrieval-оценка на произвольном наборе постановлений (напр. собранном с sudact).

Для каждого фрагмента проверяет, находит ли пайплайн (e5 + reranker) статью,
которую процитировал суд (ground truth = main_article/main_part).

Запуск:
    python src/evaluate_retrieval.py --data data/test_real.xlsx
    python src/evaluate_retrieval.py --data data/test_real.xlsx --block ustanovil
    python src/evaluate_retrieval.py --data data/test_real.xlsx --no-reranker

Метрики: soft (статья) и strict (статья+часть), recall@1/3/5/10 + MRR.
"""

import re
import argparse
from pathlib import Path

import pandas as pd

from pipeline import LegalContradictionPipeline, ROOT, _chunk_article_num, _norm_part


def _norm_art(x):
    """Нормализует номер статьи к строке: '12.21.1', '18.8', '20.20'.
    Строковое сравнение корректно и для многоточечных статей, и для 20.20."""
    m = re.search(r"(\d+(?:\.\d+)*)", str(x))
    return m.group(1).rstrip(".") if m else None


def main(data, block=None, use_reranker=True, top_k=10):
    df = pd.read_excel(data).drop_duplicates(subset=["file", "fragment"])
    df = df[df["main_article"].notna()].reset_index(drop=True)
    if block:
        df = df[df["block_type"] == block].reset_index(drop=True)
    print(f"Фрагментов для оценки: {len(df)} (из {df['file'].nunique()} документов)"
          + (f", блок={block}" if block else ""))

    pipe = LegalContradictionPipeline(use_reranker=use_reranker, use_nli=False, use_llm=False)

    soft = {f"r@{k}": 0 for k in (1, 3, 5, 10)}
    strict = {f"r@{k}": 0 for k in (1, 3, 5, 10)}
    soft_mrr = strict_mrr = 0.0
    n = len(df)

    # код кодекса (КоАП/УК) — для проверки, что нашли норму правильного кодекса
    has_code = "code" in df.columns
    CODE_DOC = {"КоАП": "КоАП", "УК": "УК РФ", "УПК": "УПК", "КАС": "КАС",
                "УИК": "УИК", "ГПК": "ГПК", "ГК": "ГК РФ"}

    for _, row in df.iterrows():
        main_art = _norm_art(row["main_article"])
        has_part = pd.notna(row["main_part"])
        main_prt = _norm_part(row["main_part"]) if has_part else None
        code_sub = CODE_DOC.get(row["code"], "КоАП") if has_code else "КоАП"
        norms = pipe.retrieve(row["fragment"], top_k=top_k)

        s_rank = st_rank = None
        for rank, nrm in enumerate(norms):
            art_ok = (_norm_art(nrm["article"]) == main_art) and (code_sub in nrm["doc"])
            if art_ok and s_rank is None:
                s_rank = rank; soft_mrr += 1.0 / (rank + 1)
            if art_ok and has_part and _norm_part(nrm["part"]) == main_prt and st_rank is None:
                st_rank = rank; strict_mrr += 1.0 / (rank + 1)
        for k in (1, 3, 5, 10):
            if s_rank is not None and s_rank < k: soft[f"r@{k}"] += 1
            if st_rank is not None and st_rank < k: strict[f"r@{k}"] += 1

    def fmt(d, mrr):
        return (f"r@1={d['r@1']/n:.3f}  r@3={d['r@3']/n:.3f}  "
                f"r@5={d['r@5']/n:.3f}  r@10={d['r@10']/n:.3f}  mrr={mrr/n:.3f}")

    print(f"\n{'='*60}")
    print(f"RETRIEVAL ({'e5+reranker' if use_reranker else 'e5 only'}), n={n}")
    print(f"{'='*60}")
    print(f"  soft (статья):        {fmt(soft, soft_mrr)}")
    print(f"  strict (статья+часть):{fmt(strict, strict_mrr)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "test_real.xlsx"))
    ap.add_argument("--block", default=None, help="ustanovil | postanovil (по умолчанию все)")
    ap.add_argument("--no-reranker", action="store_true")
    ap.add_argument("--top_k", type=int, default=10)
    args = ap.parse_args()
    main(args.data, block=args.block, use_reranker=not args.no_reranker, top_k=args.top_k)
