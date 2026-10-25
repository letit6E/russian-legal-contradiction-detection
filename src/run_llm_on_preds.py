"""
LLM-прогон по retrieval-предсказаниям из e2e_retrieval_results_tk.jsonl.

Читает JSONL, где каждая строка — одно постановление с retrieval-результатами.
Запускает LLM-судью на каждом и записывает augmented JSONL с llm_* полями.

Запуск (нужны env-переменные LLM_API_KEY, LLM_API_URL, LLM_MODEL):
    python src/run_llm_on_preds.py \\
        --input data/benchmark/e2e_retrieval_results_tk.jsonl \\
        --output data/benchmark/e2e_llm_results_tk.jsonl

Возобновляемо: уже готовые id пропускаются.
"""

import os
import json
import argparse
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load_done_ids(out_path: Path) -> set:
    if not out_path.exists():
        return set()
    ids = set()
    with open(out_path) as f:
        for line in f:
            try:
                ids.add(json.loads(line)['id'])
            except Exception:
                pass
    return ids


def run_llm_judge(rec: dict, model: str, token: str, verify: bool) -> dict:
    """Вызывает LLM-судью по деянию + найденным нормам."""
    from llm_judge import judge_deed_vs_cited, _post_chat

    deed       = rec['ustanovil']
    code       = rec['code']
    c_art      = rec['cited_article']
    c_part     = rec['cited_part']
    part_exists= rec['part_exists']

    # Полный текст процитированной статьи из retrieved (все части)
    cited_text = None
    if rec.get('retrieved'):
        # берём все части той же статьи
        same_art = [n for n in rec['retrieved']
                    if n.get('article') and c_art and
                    n['article'].strip().split()[-1].rstrip('.') == c_art]
        if same_art:
            cited_text = '\n'.join(n['text'] for n in same_art[:6])

    try:
        result = judge_deed_vs_cited(
            deed=deed,
            article=c_art,
            part=c_part,
            cited_part_text=cited_text,
            part_exists=part_exists,
            code=code,
            model=model,
            token=token,
            verify=verify,
        )
        return {
            'llm_is_contradiction': result.get('is_contradiction'),
            'llm_correct_part':     result.get('correct_part'),
            'llm_explanation':      result.get('explanation', ''),
            'llm_raw':              result.get('raw', '')[:500],
            'llm_error':            None,
        }
    except Exception as e:
        return {
            'llm_is_contradiction': None,
            'llm_correct_part':     None,
            'llm_explanation':      '',
            'llm_raw':              '',
            'llm_error':            str(e)[:200],
        }


def metrics(rows):
    tp = fp = tn = fn = skipped = 0
    for r in rows:
        t    = r['true_err']
        pred = r.get('llm_is_contradiction')
        if pred is None:
            skipped += 1; continue
        if t and pred:      tp += 1
        elif t and not pred: fn += 1
        elif not t and pred: fp += 1
        else:                tn += 1
    n = tp + fp + tn + fn
    pr = tp/(tp+fp) if tp+fp else 0
    rc = tp/(tp+fn) if tp+fn else 0
    f1 = 2*pr*rc/(pr+rc) if pr+rc else 0
    return {
        'n': n, 'skipped': skipped,
        'accuracy':  round((tp+tn)/n, 3) if n else 0,
        'precision': round(pr, 3),
        'recall':    round(rc, 3),
        'f1':        round(f1, 3),
        'tp': tp, 'fp': fp, 'tn': tn, 'fn': fn,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--input',  default='data/benchmark/e2e_retrieval_results_tk.jsonl')
    ap.add_argument('--output', default='')
    ap.add_argument('--delay',  type=float, default=0.3)
    args = ap.parse_args()

    in_path  = ROOT / args.input
    out_path = ROOT / (args.output or args.input.replace('.jsonl', '_llm.jsonl'))

    assert in_path.exists(), f'Нет файла: {in_path}'
    out_path.parent.mkdir(parents=True, exist_ok=True)

    token  = os.environ.get('LLM_API_KEY') or ''
    model  = os.environ.get('LLM_MODEL', 'gpt-4o-mini')
    verify = os.environ.get('LLM_SKIP_SSL_VERIFY') != '1'

    if not token:
        raise RuntimeError('Установи LLM_API_KEY в окружении')
    print(f'Модель: {model}')
    print(f'Input:  {in_path}')
    print(f'Output: {out_path}')

    recs      = [json.loads(l) for l in open(in_path)]
    done_ids  = load_done_ids(out_path)
    print(f'Всего: {len(recs)}, уже готово: {len(done_ids)}')

    out_f = open(out_path, 'a', encoding='utf-8')
    results = list(done_ids)

    processed_rows = []
    if out_path.exists() and len(done_ids):
        with open(out_path) as f:
            processed_rows = [json.loads(l) for l in f]

    for i, rec in enumerate(recs):
        if rec['id'] in done_ids:
            continue
        llm_res = run_llm_judge(rec, model, token, verify)
        row = rec.copy()
        row.update(llm_res)
        out_f.write(json.dumps(row, ensure_ascii=False) + '\n')
        out_f.flush()
        processed_rows.append(row)

        tag = 'ERR' if llm_res['llm_is_contradiction'] else 'OK '
        if llm_res['llm_is_contradiction'] is None:
            tag = '???'
        true_tag = 'err' if rec['true_err'] else 'ok '
        print(f"  [{i+1}/{len(recs)}] {rec['id']} [{rec['code']}]"
              f" true={true_tag} llm={tag}"
              f" | {llm_res.get('llm_explanation','')[:80]}")
        time.sleep(args.delay)

    out_f.close()

    print('\n' + '=' * 60)
    print('ИТОГОВЫЕ МЕТРИКИ (LLM-детекция):')
    print('=' * 60)
    for scope, codes in [('all', None), ('КоАП', ['КоАП']), ('УК', ['УК']), ('ТК', ['ТК'])]:
        subset = [r for r in processed_rows if (codes is None or r.get('code') in codes)]
        m = metrics(subset)
        print(f'[{scope}]  n={m["n"]}  acc={m["accuracy"]} pre={m["precision"]}'
              f' rec={m["recall"]} F1={m["f1"]}'
              f'  (tp={m["tp"]} fp={m["fp"]} tn={m["tn"]} fn={m["fn"]}'
              f' skip={m["skipped"]})')

    print(f'\nПолные результаты: {out_path}')


if __name__ == '__main__':
    main()
