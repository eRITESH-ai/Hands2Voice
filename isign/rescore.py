"""Re-score test_predictions.csv the way ISLiM does (lowercase, strip):
  - sacreBLEU B1-B4 (tokenize=13a, corpus level)
  - PS-BLEU B1-B4 (PoseStitch-SLT reference: str.split() tokens, add-1 smoothing)
  - chrF
Usage: python rescore.py runs/ps_full/test_predictions.csv
"""
import math, sys
from collections import Counter

import pandas as pd
import sacrebleu


def ngrams(tokens, max_order):
    c = Counter()
    for n in range(1, max_order + 1):
        for i in range(len(tokens) - n + 1):
            c[tuple(tokens[i:i + n])] += 1
    return c


def ps_bleu(refs, hyps, max_order=4, smooth=True):
    """Standard NMT-style corpus BLEU (as in PoseStitch-SLT), with add-1 smoothing."""
    match, possible, ref_len, hyp_len = [0] * max_order, [0] * max_order, 0, 0
    for r, h in zip(refs, hyps):
        r, h = r.split(), h.split()
        ref_len += len(r); hyp_len += len(h)
        overlap = ngrams(h, max_order) & ngrams(r, max_order)
        for g, k in overlap.items():
            match[len(g) - 1] += k
        for n in range(1, max_order + 1):
            if len(h) - n + 1 > 0:
                possible[n - 1] += len(h) - n + 1
    if smooth:
        prec = [(match[i] + 1.0) / (possible[i] + 1.0) for i in range(max_order)]
    else:
        prec = [match[i] / possible[i] if possible[i] else 0.0 for i in range(max_order)]
    geo = math.exp(sum(math.log(p) for p in prec) / max_order) if min(prec) > 0 else 0.0
    ratio = hyp_len / max(1, ref_len)
    bp = 1.0 if ratio > 1.0 else math.exp(1 - 1.0 / max(ratio, 1e-9))
    return round(geo * bp * 100, 2)


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "runs/ps_full/test_predictions.csv"
    df = pd.read_csv(path, keep_default_na=False)
    refs = [str(r).strip().lower() for r in df.reference]
    hyps = [str(h).strip().lower() for h in df.prediction]
    print(f"file: {path} | sentences: {len(refs)}")
    sb = [round(sacrebleu.metrics.BLEU(max_ngram_order=n, tokenize="13a")
                .corpus_score(hyps, [refs]).score, 2) for n in range(1, 5)]
    ps = [ps_bleu(refs, hyps, n) for n in range(1, 5)]
    chrf = round(sacrebleu.corpus_chrf(hyps, [refs]).score, 2)
    print(f"sacreBLEU  B1 {sb[0]:6.2f} | B2 {sb[1]:6.2f} | B3 {sb[2]:6.2f} | B4 {sb[3]:6.2f}")
    print(f"PS-BLEU    B1 {ps[0]:6.2f} | B2 {ps[1]:6.2f} | B3 {ps[2]:6.2f} | B4 {ps[3]:6.2f}")
    print(f"chrF       {chrf:.2f}")


if __name__ == "__main__":
    main()
