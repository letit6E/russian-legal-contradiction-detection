# Legal Contradiction Detection in Russian Court Rulings

A RAG pipeline that automatically detects legal qualification errors in Russian judicial decisions — cases where the cited statute does not match the described offence.

## Overview

Russian court rulings follow a fixed structure:
- **ustanovil** — statement of facts describing the offence
- **postanovil** — operative part citing the specific article and part of the code

A contradiction arises when the cited article/part does not correspond to the described facts. This system detects such mismatches using a three-stage pipeline: dense retrieval → cross-encoder reranking → LLM verification.

## Pipeline

```
Court ruling text
       │
       ▼
┌─────────────────────────────┐
│  1. Bi-encoder retrieval    │  fine-tuned multilingual-e5-large + FAISS
│     deed text → top-k norms │  18,960 chunks from 7 Russian legal codes
└────────────┬────────────────┘
             │ top-k candidates
             ▼
┌─────────────────────────────┐
│  2. Cross-encoder reranker  │  fine-tuned bge-reranker-v2-m3
│     re-scores candidates    │
└────────────┬────────────────┘
             │ ranked norms
             ▼
┌─────────────────────────────┐
│  3. LLM judge               │  any OpenAI-compatible API
│     deed vs cited article   │  full article text injected to resolve
│     → is_contradiction      │  cross-part references
└─────────────────────────────┘
```

**Legal corpus:** КоАП РФ · УК РФ · УПК РФ · ГК РФ · ГПК РФ · КАС РФ · УИК РФ — chunked at article-part level (~19k chunks).

## Results

### End-to-end contradiction detection (200-ruling benchmark)

| System | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Retrieval only | 0.745 | 0.619 | 0.963 | 0.754 |
| LLM-verify | 0.770 | 0.642 | 0.975 | 0.775 |
| **Hybrid (retrieval + LLM)** | **0.890** | **0.811** | **0.951** | **0.875** |

Positive = contradiction (misqualification). Hybrid calls the LLM only on retrieval-flagged cases, reducing API calls while preserving recall.

### Retrieval metrics (fine-tuned E5 + reranker, n=200)

| Query block | Strict R@1 | Strict R@5 | Strict R@10 | MRR |
|---|---|---|---|---|
| ustanovil (facts) | 0.365 | 0.545 | 0.605 | 0.444 |
| postanovil (operative) | 0.505 | 0.550 | 0.555 | 0.524 |

*Strict = exact article + part match; Soft = article match only.*

## Datasets

| Dataset | Description | Link |
|---|---|---|
| Training triplets | 43,292 synthetic (query, positive, hard negative) triplets for retrieval fine-tuning | [letitbE/russian-legal-contradiction-triplets](https://huggingface.co/datasets/letitbE/russian-legal-contradiction-triplets) |
| Benchmark | 200 synthetic court rulings with contradiction labels (~40% corrupted) | [letitbE/russian-legal-contradiction-benchmark](https://huggingface.co/datasets/letitbE/russian-legal-contradiction-benchmark) |

## Repository Structure

```
src/
  pipeline.py              — main 4-stage pipeline (LegalContradictionPipeline)
  llm_judge.py             — LLM judge via any OpenAI-compatible API
  app.py                   — FastAPI web service
  static/index.html        — web frontend
  evaluate_retrieval.py    — retrieval metrics (R@k, MRR)
  evaluate_e2e.py          — cross-block e2e evaluation on real rulings
  evaluate_benchmark_e2e.py— e2e evaluation on synthetic benchmark
  evaluate_hybrid.py       — hybrid evaluation reusing cached retrieval
  retrieval/
    chunking.py            — article-part chunker for legal codes

scripts/
  build_training_triplets.py       — base triplet construction
  generate_deepseek_queries.py     — synthetic query generation via DeepSeek
  build_intra_article_triplets.py  — intra-article hard negatives
  build_hard_negative_triplets.py  — mined hard negatives from retriever errors
  generate_hard_negative_queries.py
  generate_missing_parts_queries.py
  build_synthetic_benchmark.py     — 200-ruling benchmark from real skeletons
  build_test_dataset.py
  scrape_sudact.py                 — sudact.ru ruling parser
  harvest_sudact_selenium.py       — Selenium-based ruling harvester
  upload_to_hf.py                  — HuggingFace dataset upload

notebooks/
  01–03   data preparation and chunking experiments
  04–10   E5 fine-tuning: baseline → hard negatives → final model
  11, 13  reranker: zero-shot eval and fine-tuning
  15–16   GPU inference and e2e evaluation on benchmark
```

## Setup

```bash
pip install -r requirements.txt
```

Place legal code documents in `data/raw/Кодексы и инструкции/` and trained model weights in `e5_final_best/` and `bge_ranker/`.

**LLM judge** requires an OpenAI-compatible API key:
```bash
export LLM_API_KEY=<your_api_key>
export LLM_API_URL=<endpoint_url>   # optional, defaults to OpenAI
export LLM_MODEL=<model_name>       # optional, defaults to gpt-4o-mini
```

## Running

**Web service:**
```bash
uvicorn src.app:app --reload
```

**CLI evaluation:**
```bash
# retrieval metrics
python src/evaluate_retrieval.py --data data/test_dataset.xlsx

# e2e on benchmark (retrieval / llm / hybrid)
python src/evaluate_benchmark_e2e.py --mode hybrid

# hybrid using cached GPU retrieval results
python src/evaluate_hybrid.py
```

## Training Data Construction

Queries are synthetic court ruling fragments generated by DeepSeek-V3. Hard negatives come from three sources:

1. **Intra-article** — other parts of the same article (targets "right article, wrong part" errors)
2. **TF-IDF confusable** — articles with similar vocabulary from other codes
3. **Mined** — top-30 retriever errors after initial fine-tuning

## License

MIT
