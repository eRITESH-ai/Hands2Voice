"""What does the trained model actually read from the signing? (causal input interventions)

For each test clip we replace ONE part of the input with the same part from a different video,
and measure how much worse the model gets at predicting the correct sentence.
  share lost = 0%   the model does not use that part
  share lost = 100% as bad as watching a completely different video
Also splits the result by word type: numbers, names, other words.
Run in venv:  python diagnose.py
"""
import argparse, os

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from train_npz import Pose2Text, preprocess

BODY, LEFT, RIGHT = range(0, 33), range(33, 54), range(54, 75)
FACE, ARMS = range(0, 11), range(11, 23)


def stretch(d, T):
    return d[np.linspace(0, len(d) - 1, T).round().astype(int)]


def swap(x, d, pts):
    y = x.copy()
    p = np.array(list(pts))
    for c in (2 * p, 2 * p + 1, 150 + p):
        y[:, c] = d[:, c]
    return y


def hands(x, d, what):
    """what='shape': keep each wrist path, take the finger shape from d. 'path': the opposite."""
    y = x.copy()
    for h in (LEFT, RIGHT):
        w, p = h[0], np.array(list(h))
        ok = (x[:, 150 + w] == 0) & (d[:, 150 + w] == 0)
        for k in (0, 1):
            keep, new = x[:, 2 * p + k], d[:, 2 * p + k]
            kw, nw = keep[:, :1], new[:, :1]
            mix = kw + (new - nw) if what == "shape" else nw + (keep - kw)
            y[np.ix_(ok, 2 * p + k)] = mix[ok]
    return y


def interventions(x, d, rng):
    T = len(x)
    d = stretch(d, T)
    return {
        "real video": x,
        "whole video from another clip": d,
        "both hands": swap(x, d, [*LEFT, *RIGHT]),
        "left hand": swap(x, d, LEFT),
        "right hand": swap(x, d, RIGHT),
        "finger shape only": hands(x, d, "shape"),
        "hand path only": hands(x, d, "path"),
        "body (all 33 points)": swap(x, d, BODY),
        "arms and shoulders": swap(x, d, ARMS),
        "head points": swap(x, d, FACE),
        "frozen (one still frame)": np.repeat(x[T // 2:T // 2 + 1], T, 0),
        "frames in random order": x[rng.permutation(T)],
        "video played backwards": x[::-1].copy(),
    }


def word_type(text, start):
    s = text.rfind(" ", 0, start + 1) + 1
    e = text.find(" ", start + 1)
    w = text[s:e if e > 0 else len(text)]
    if any(c.isdigit() for c in w):
        return "numbers"
    return "names" if s > 0 and w[:1].isupper() else "other words"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="runs/clean100")
    p.add_argument("--data", default="data/isign_feats")
    p.add_argument("--model", default="google-t5/t5-small")
    p.add_argument("--n", type=int, default=1500)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    rng = np.random.default_rng(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(a.model)
    model = Pose2Text(a.model)
    model.load_state_dict(torch.load(os.path.join(a.run, "best.pt"), map_location="cpu"))
    model.to(dev).eval()

    sp = pd.read_csv(os.path.join(a.run, "splits.csv"))
    te = sp[sp.split == "test"].merge(pd.read_csv(os.path.join(a.data, "train_ready.csv"))[["uid", "text"]], on="uid")
    te = te.merge(pd.read_csv(os.path.join(a.data, "index.csv"))[["uid", "shard"]], on="uid")
    te = te.sample(min(a.n, len(te)), random_state=a.seed).reset_index(drop=True)
    opened = {}

    def feats(r):
        if r.shard not in opened:
            opened[r.shard] = np.load(os.path.join(a.data, r.shard))
        return preprocess(opened[r.shard][r.uid], 256)

    rows = []
    for i, r in te.iterrows():
        j = int(rng.integers(len(te)))
        while te.video_id[j] == r.video_id:
            j = int(rng.integers(len(te)))
        variants = interventions(feats(r), feats(te.loc[j]), rng)
        enc = tok(r.text, max_length=64, truncation=True, return_offsets_mapping=True)
        ids = torch.tensor(enc["input_ids"], device=dev)
        kinds = [word_type(r.text, s) if e > s else "end" for s, e in enc["offset_mapping"]]
        x = torch.from_numpy(np.stack(list(variants.values())).astype(np.float32)).to(dev)
        with torch.no_grad():
            h, m = model.encode(x, torch.ones(x.shape[:2], dtype=torch.long, device=dev))
            lab = ids.repeat(len(x), 1)
            logits = model.t5(inputs_embeds=h, attention_mask=m, labels=lab).logits.float()
            nll = F.cross_entropy(logits.transpose(1, 2), lab, reduction="none").cpu().numpy()
        for name, v in zip(variants, nll):
            for k in ("numbers", "names", "other words"):
                sel = [t for t, q in enumerate(kinds) if q == k]
                if sel:
                    rows.append((i, name, k, float(v[sel].sum()), len(sel)))
        if (i + 1) % 250 == 0:
            print(f"{i + 1}/{len(te)} clips", flush=True)

    d = pd.DataFrame(rows, columns=["clip", "change", "type", "nll", "n"])
    order = list(variants)
    d.to_csv(os.path.join(a.run, "diagnose_clips.csv"), index=False)

    def table(q):
        g = q.groupby(["clip", "change"])[["nll", "n"]].sum().unstack("change")
        N, C = g["nll"][order].to_numpy(), g["n"][order[0]].to_numpy()

        def share(ix):
            v = N[ix].sum(0) / C[ix].sum()
            return v, 100 * (v - v[0]) / (v[1] - v[0])
        v, s = share(np.arange(len(C)))
        b = np.stack([share(rng.integers(len(C), size=len(C)))[1] for _ in range(300)])
        return v, s, np.percentile(b, 2.5, 0), np.percentile(b, 97.5, 0), int(C.sum())

    v, s, lo, hi, n = table(d)
    print(f"\nmodel {a.run} | {len(te)} unseen-video clips | {n:,} word pieces")
    print(f"\n{'changed part':32s} {'error':>6s} {'share lost':>11s}   95% range")
    for k, name in enumerate(order):
        print(f"{name:32s} {v[k]:6.3f} {s[k]:10.0f}%   {lo[k]:.0f} to {hi[k]:.0f}")
    print(f"\n{'word type':14s} {'pieces':>7s} {'error, real':>12s} {'error, other clip':>18s} {'gain from video':>16s}")
    for k in ("numbers", "names", "other words"):
        q = d[d.type == k]
        if len(q):
            v, _, _, _, n = table(q)
            print(f"{k:14s} {n:7,d} {v[0]:12.3f} {v[1]:18.3f} {v[1] - v[0]:16.3f}")


if __name__ == "__main__":
    main()
