"""
End-to-end пайплайн поиска юридических противоречий в судебных постановлениях.

Архитектура (RAG + детекция противоречия):
    фрагмент постановления
      │
      ├─ Стадия 1 (retrieval):  e5_final_best → top-50 норм кодекса (FAISS, cosine)
      ├─ Стадия 2 (reranking):  bge_reranker_finetuned → top-k норм
      └─ Стадия 3 (детекция):   сравнение процитированной в постановлении статьи
                                с тем, что реально находит RAG
                                + (опц.) NLI mDeBERTa-xnli на семантическое противоречие

Локальный запуск (CPU ок для нескольких фрагментов):
    python src/pipeline.py                 # демо на тестовом постановлении
    python src/pipeline.py --nli           # + NLI-стадия
    python src/pipeline.py --file path.docx

Эмбеддинги чанков кэшируются в data/cache/ — первый прогон на CPU долгий
(~15-25 мин на 19k чанков), последующие мгновенные.
"""

import re
import json
import argparse
from pathlib import Path

import numpy as np

from retrieval.chunking import load_all_chunks, parse_docx

# ── Пути ──────────────────────────────────────────────────────────────
ROOT          = Path(__file__).resolve().parent.parent
MODELS_DIR    = ROOT / "models"


def _first_existing(*candidates):
    """Возвращает первый существующий путь из кандидатов (модели могут лежать
    и в models/, и в корне проекта — поддерживаем оба варианта)."""
    for c in candidates:
        if Path(c).exists():
            return Path(c)
    return Path(candidates[0])


E5_PATH       = _first_existing(MODELS_DIR / "e5_final_best", ROOT / "e5_final_best")
RERANKER_PATH = _first_existing(MODELS_DIR / "bge_reranker_finetuned",
                                MODELS_DIR / "bge_ranker",
                                ROOT / "bge_reranker_finetuned",
                                ROOT / "bge_ranker")
CODES_DIR     = ROOT / "data" / "raw" / "Кодексы и инструкции"
RULINGS_DIR   = ROOT / "data" / "raw" / "Примеры постановлений"
CACHE_DIR     = ROOT / "data" / "cache"
NLI_MODEL_ID  = "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7"


# ── Утилиты разбора ссылок на статьи ─────────────────────────────────

def extract_cited_articles(text):
    """Достаёт все ссылки 'ч.X ст.Y' / 'ст.Y' из текста фрагмента."""
    refs, used = [], []
    for m in re.finditer(r"ч\.?\s*(\d+[\d.]*)\s*ст\.?\s*(\d+[\d.]*)", text):
        refs.append({"article": m.group(2).rstrip("."), "part": m.group(1).rstrip("."),
                     "raw": m.group(0)})
        used.append((m.start(), m.end()))
    for m in re.finditer(r"ст\.?\s*(\d+[\d.]*)", text):
        if any(s <= m.start() < e for s, e in used):
            continue
        refs.append({"article": m.group(1).rstrip("."), "part": None, "raw": m.group(0)})
    return refs


def _chunk_article_num(chunk):
    m = re.search(r"(\d+[\d.]*)", chunk["article"])
    return m.group(1).rstrip(".") if m else None


def _norm_part(raw):
    s = str(raw).rstrip(".").rstrip(")")
    try:
        f = float(s)
        return str(int(f)) if f == int(f) else str(f)
    except ValueError:
        return s


# ── Пайплайн ──────────────────────────────────────────────────────────

class LegalContradictionPipeline:
    def __init__(self, use_reranker=True, use_nli=False, use_llm=False,
                 device=None, max_seq_length=256, llm_model=None):
        # Тяжёлые импорты внутри — чтобы модуль импортировался быстро
        import torch  # noqa
        import faiss
        from sentence_transformers import SentenceTransformer

        # авто-выбор: GPU на сервере, CPU локально (реранкер на CPU ~12с/пример,
        # на GPU ~0.2с — для retrieval-инференса нужен GPU)
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        print(f"[pipeline] device={device}")
        self.use_reranker = use_reranker
        self.use_nli = use_nli
        self.use_llm = use_llm
        self.llm_model = llm_model
        self._faiss = faiss

        print(f"[pipeline] Загрузка ретривера: {E5_PATH}")
        assert E5_PATH.exists(), f"Нет модели ретривера: {E5_PATH}"
        self.e5 = SentenceTransformer(str(E5_PATH), device=device)
        self.e5.max_seq_length = max_seq_length

        print("[pipeline] Чанкование кодексов...")
        self.chunks = load_all_chunks(CODES_DIR)
        self.chunk_texts = [c["text"] for c in self.chunks]
        print(f"[pipeline] Чанков: {len(self.chunks)}")

        # Индекс статей КоАП по номеру (для прямой подачи цитируемой статьи в LLM)
        from collections import defaultdict
        self._koap_articles = defaultdict(list)
        for c in self.chunks:
            if "КоАП" in c["doc_name"]:
                num = _chunk_article_num(c)
                if num:
                    self._koap_articles[num].append(c)

        self._build_or_load_index()

        self.reranker = None
        if use_reranker:
            from sentence_transformers import CrossEncoder
            assert RERANKER_PATH.exists(), f"Нет реранкера: {RERANKER_PATH}"
            print(f"[pipeline] Загрузка реранкера: {RERANKER_PATH}")
            self.reranker = CrossEncoder(str(RERANKER_PATH), max_length=512, device=device)

        self.nli = None
        if use_nli:
            from transformers import AutoTokenizer, AutoModelForSequenceClassification
            print(f"[pipeline] Загрузка NLI: {NLI_MODEL_ID}")
            self.nli_tok = AutoTokenizer.from_pretrained(NLI_MODEL_ID)
            self.nli = AutoModelForSequenceClassification.from_pretrained(NLI_MODEL_ID).to(device).eval()

        if use_llm:
            import os
            assert os.environ.get("SOY_TOKEN"), "Установи SOY_TOKEN для LLM-стадии"
            print("[pipeline] LLM-стадия включена (DeepSeek через Eliza)")

    def _build_or_load_index(self):
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        cache_emb = CACHE_DIR / f"chunk_emb_{len(self.chunks)}.npy"

        if cache_emb.exists():
            print(f"[pipeline] Загрузка кэша эмбеддингов: {cache_emb.name}")
            emb = np.load(cache_emb)
        else:
            print("[pipeline] Кодирование чанков (долго на CPU, кэшируется)...")
            emb = self.e5.encode(
                ["passage: " + t for t in self.chunk_texts],
                batch_size=16, normalize_embeddings=True, show_progress_bar=True,
            ).astype(np.float32)
            np.save(cache_emb, emb)
            print(f"[pipeline] Кэш сохранён: {cache_emb}")

        self.index = self._faiss.IndexFlatIP(emb.shape[1])
        self.index.add(emb)

    # ── Стадии ────────────────────────────────────────────────────────

    def retrieve(self, fragment, top_k=5, rerank_pool=50):
        """Возвращает top_k норм: [{doc, article, part, text, score}]."""
        q = self.e5.encode(["query: " + fragment], normalize_embeddings=True).astype(np.float32)
        pool = rerank_pool if self.reranker else top_k
        scores, idx = self.index.search(q, pool)
        cand = [int(i) for i in idx[0]]

        if self.reranker:
            pairs = [(fragment, self.chunk_texts[ci]) for ci in cand]
            rr = self.reranker.predict(pairs, batch_size=32, show_progress_bar=False)
            order = np.argsort(rr)[::-1][:top_k]
            ranked = [(cand[i], float(rr[i])) for i in order]
        else:
            ranked = [(cand[i], float(scores[0][i])) for i in range(top_k)]

        out = []
        for ci, sc in ranked:
            c = self.chunks[ci]
            out.append({"doc": c["doc_name"], "article": c["article"],
                        "part": c["part"], "text": c["text"], "score": sc})
        return out

    def _nli_contradiction(self, premise, hypothesis):
        """premise=норма кодекса, hypothesis=фрагмент постановления.
        Возвращает {entailment, neutral, contradiction} вероятности."""
        import torch
        enc = self.nli_tok(premise, hypothesis, truncation=True, max_length=512,
                           return_tensors="pt").to(self.device)
        with torch.no_grad():
            logits = self.nli(**enc).logits[0]
        probs = torch.softmax(logits, -1).cpu().numpy()
        # порядок меток у этой модели: 0=entailment, 1=neutral, 2=contradiction
        labels = ["entailment", "neutral", "contradiction"]
        return {labels[i]: float(probs[i]) for i in range(3)}

    def detect(self, fragment, top_k=5, use_llm=None):
        """
        Полный проход по фрагменту.
        Возвращает:
          - retrieved: top_k норм
          - cited: процитированная в фрагменте статья (если есть)
          - citation_match: совпадает ли процитированная статья с top-1 RAG
          - flag: 'mismatch' | 'consistent' | 'no_citation'
          - nli: (опц.) вероятности противоречия фрагмента top-1 норме
        """
        retrieved = self.retrieve(fragment, top_k=top_k)
        cited = extract_cited_articles(fragment)
        # основная ссылка — первая 'ч.X ст.Y' (с частью), иначе первая 'ст.Y'
        main_cite = next((r for r in cited if r["part"]), cited[0] if cited else None)

        result = {"retrieved": retrieved, "cited": main_cite}

        if main_cite is None:
            result["flag"] = "no_citation"
            result["citation_match"] = None
        else:
            top = retrieved[0]
            art_match = _chunk_article_num(top) == main_cite["article"]
            part_match = (main_cite["part"] is None or
                          _norm_part(top["part"]) == _norm_part(main_cite["part"]))
            result["citation_match"] = bool(art_match and part_match)
            result["flag"] = "consistent" if (art_match and part_match) else "mismatch"

        if self.nli and retrieved:
            result["nli"] = self._nli_contradiction(retrieved[0]["text"], fragment)

        if use_llm is None:
            use_llm = self.use_llm
        if use_llm and retrieved:
            from llm_judge import judge_contradiction
            kwargs = {"model": self.llm_model} if self.llm_model else {}
            cited_chunks, cited_part_exists = [], None
            if main_cite:
                cited_chunks = self._koap_articles.get(main_cite["article"], [])
                if main_cite["part"] and cited_chunks:
                    present = {_norm_part(c["part"]) for c in cited_chunks}
                    cited_part_exists = _norm_part(main_cite["part"]) in present
            result["llm"] = judge_contradiction(
                fragment, retrieved, cited=main_cite,
                cited_chunks=cited_chunks, cited_part_exists=cited_part_exists, **kwargs)

        return result

    def detect_ruling(self, deed_text, verdict_text, top_k=5, use_llm=None):
        """
        Кросс-блочная детекция (правильная постановка):
          deed_text    — установочная часть (описание деяния)
          verdict_text — резолютивная часть (что применил суд)

        Логика:
          1. RAG по деянию → истинная норма (top-k)
          2. Из резолютивной части берём применённую (article, part)
          3. Флаг = (часть не существует) ИЛИ (LLM: деяние не соответствует этой части)
             ИЛИ (статья применённой нормы вообще не встречается в top-k по деянию)
        """
        if use_llm is None:
            use_llm = self.use_llm
        retrieved = self.retrieve(deed_text, top_k=top_k)
        cited = next((r for r in extract_cited_articles(verdict_text) if r["part"]), None)
        out = {"retrieved": retrieved, "cited": cited, "deed_top1": retrieved[0] if retrieved else None}

        if cited is None:
            out["flag"] = "no_citation"; out["reason"] = "в резолютивной части нет ссылки"
            return out

        cited_chunks = self._koap_articles.get(cited["article"], [])
        present_parts = {_norm_part(c["part"]): c for c in cited_chunks}
        part_exists = _norm_part(cited["part"]) in present_parts
        out["part_exists"] = part_exists

        # 1) детерминированный сигнал: применённой части не существует
        if not part_exists:
            out["flag"] = "contradiction"
            out["reason"] = f"части {cited['part']} у ст.{cited['article']} не существует"
            out["source"] = "rule"
        else:
            # 2) семантическая проверка деяния против ПОЛНОГО текста статьи (все части),
            #    чтобы LLM могла развернуть перекрёстные ссылки («действия, указанные в части N»)
            title = cited_chunks[0]["text"].split("\n", 1)[0]
            bodies = [c["text"].split("\n", 1)[1] if "\n" in c["text"] else c["text"]
                      for c in cited_chunks]
            full_article_text = title + "\n" + "\n".join(bodies)
            llm_ok = False
            if use_llm:
                from llm_judge import judge_deed_vs_cited
                kwargs = {"model": self.llm_model} if self.llm_model else {}
                try:
                    j = judge_deed_vs_cited(deed_text, cited["article"], cited["part"],
                                            cited_part_text=full_article_text, part_exists=True, **kwargs)
                    if j.get("is_contradiction") is not None:
                        out["llm"] = j
                        out["flag"] = "contradiction" if j["is_contradiction"] else "consistent"
                        out["reason"] = j.get("explanation")
                        out["source"] = "llm"
                        llm_ok = True
                except Exception as e:
                    out["llm_error"] = str(e)[:200]
            if not llm_ok:
                # фолбэк: эвристика по статье (article-level присутствие в top-k по деянию)
                deed_arts = {_chunk_article_num({"article": r["article"]}) for r in retrieved}
                same_article = cited["article"] in deed_arts
                out["flag"] = "consistent" if same_article else "contradiction"
                out["reason"] = ("статья деяния совпадает с применённой" if same_article
                                 else "деяние соответствует другой статье")
                out["source"] = "llm_fallback_heuristic" if use_llm else "heuristic"
        return out


# ── Демо ──────────────────────────────────────────────────────────────

def _split_blocks(paragraphs):
    """Грубое разбиение постановления на установочную/резолютивную часть."""
    sections = {"ustanovil": [], "postanovil": [], "header": []}
    cur = "header"
    for p in paragraphs:
        head = re.sub(r"[\s:]", "", p).lower()
        if head.startswith("установил"):
            cur = "ustanovil"; continue
        if head.startswith("постановил"):
            cur = "postanovil"; continue
        sections[cur].append(p)
    blocks = []
    for key in ("ustanovil", "postanovil"):
        if sections[key]:
            blocks.append((key, "\n".join(sections[key])))
    return blocks


def demo(file=None, use_nli=False, use_llm=False, top_k=5):
    pipe = LegalContradictionPipeline(use_reranker=True, use_nli=use_nli, use_llm=use_llm)

    if file:
        target = Path(file)
    else:
        # первый docx из тестовых постановлений
        cands = sorted(RULINGS_DIR.rglob("*.docx"))
        cands = [c for c in cands if not c.name.startswith("~")]
        assert cands, f"Не найдено постановлений в {RULINGS_DIR}"
        target = cands[0]

    print(f"\n{'='*70}\nПОСТАНОВЛЕНИЕ: {target.name}\n{'='*70}")
    blocks = _split_blocks(parse_docx(target))

    for block_type, text in blocks:
        if len(text) < 150:
            continue
        res = pipe.detect(text, top_k=top_k)
        print(f"\n── Блок: {block_type} ───────────────────────────────")
        print(f"Фрагмент: {text[:160].strip()}...")
        cite = res["cited"]
        print(f"Процитировано в постановлении: "
              f"{'ч.'+cite['part']+' ст.'+cite['article'] if cite and cite['part'] else (('ст.'+cite['article']) if cite else '—')}")
        print(f"RAG нашёл (top-{top_k}):")
        for i, n in enumerate(res["retrieved"]):
            print(f"   {i}. [{n['score']:7.3f}] {n['doc']} / {n['article']} / ч.{n['part']}")
        print(f"Вердикт: {res['flag']}  (citation_match={res['citation_match']})")
        if "nli" in res:
            nli = res["nli"]
            print(f"NLI top-1 норме: contradiction={nli['contradiction']:.2f} "
                  f"entailment={nli['entailment']:.2f} neutral={nli['neutral']:.2f}")
        if "llm" in res:
            llm = res["llm"]
            ridx = llm.get("relevant_norm_index")
            print(f"LLM: вердикт={llm.get('verdict')}  противоречие={llm.get('is_contradiction')}  "
                  f"релевантная норма=[{ridx}]")
            print(f"     {llm.get('explanation')}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", default=None, help="путь к .docx постановлению")
    ap.add_argument("--nli", action="store_true", help="включить NLI-стадию")
    ap.add_argument("--llm", action="store_true", help="включить LLM-стадию (нужен SOY_TOKEN)")
    ap.add_argument("--top_k", type=int, default=5)
    args = ap.parse_args()
    demo(file=args.file, use_nli=args.nli, use_llm=args.llm, top_k=args.top_k)
