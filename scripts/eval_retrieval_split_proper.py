import json
import re
from pathlib import Path

ROOT = Path('.')
res_file = ROOT / 'data' / 'benchmark' / 'e2e_retrieval_results_tk.jsonl'

def _norm_art(x):
    m = re.search(r"(\d+(?:\.\d+)*)", str(x))
    return m.group(1).rstrip(".") if m else None

def _norm_part(x):
    s = str(x).rstrip(".").rstrip(")")
    try:
        f = float(s); return str(int(f)) if f == int(f) else str(f)
    except ValueError:
        return s

rows = [json.loads(l) for l in open(res_file)]

def calc_metrics(subset):
    soft = {k: 0 for k in (1,3,5,10)}
    strict = {k: 0 for k in (1,3,5,10)}
    smrr = stmrr = 0.0
    n = len(subset)
    if n == 0: return {}

    for r in subset:
        g_art = _norm_art(r['gold_article'])
        g_part = _norm_part(r['gold_part']) if r['gold_part'] is not None else None
        has_p = g_part is not None

        sr = str_ = None
        for rank, nrm in enumerate(r.get('retrieved', [])):
            a = _norm_art(nrm['article'])
            p = _norm_part(nrm['part'])
            # Assuming code/doc matches, since it's already filtered in the pipeline
            ok = (a == g_art)
            if ok and sr is None:
                sr = rank
                smrr += 1/(rank+1)
            if ok and has_p and p == g_part and str_ is None:
                str_ = rank
                stmrr += 1/(rank+1)

        for k in (1,3,5,10):
            if sr is not None and sr < k: soft[k] += 1
            if str_ is not None and str_ < k: strict[k] += 1

    return {
        'n': n,
        'soft_r1': round(soft[1]/n, 3), 'soft_r10': round(soft[10]/n, 3), 'soft_mrr': round(smrr/n, 3),
        'strict_r1': round(strict[1]/n, 3), 'strict_r10': round(strict[10]/n, 3), 'strict_mrr': round(stmrr/n, 3)
    }

# Wait, in e2e_retrieval_results_tk.jsonl, if part_exists is False, is retrieved empty?
# Let's check if we should skip those or treat them as 0.
# The retrieval task is to find the gold article based on the ustanovil block.
# The ustanovil block is ALWAYS valid and generated from the gold article.
# So the retriever SHOULD be able to find it, regardless of whether the cited_part exists or not.
# If the pipeline skipped retrieval because part_exists is False (which is a shortcut for contradiction detection),
# then 'retrieved' will be empty, and the retrieval metrics will be unfairly 0 for those.
# Let's see if 'retrieved' is empty for those.

correct = [r for r in rows if r['is_correct']]
contradictory = [r for r in rows if not r['is_correct']]

print("Correct rulings:", calc_metrics(correct))
print("Contradictory rulings:", calc_metrics(contradictory))

# Let's also check how many contradictory rulings have empty 'retrieved'
empty_retrieved = sum(1 for r in contradictory if not r.get('retrieved'))
print(f"Contradictory rulings with empty 'retrieved': {empty_retrieved} out of {len(contradictory)}")
