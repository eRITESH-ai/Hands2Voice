"""Hands2Voice baseline: iSign pose keypoints -> small encoder -> T5 -> English sentence.

Debug run (a few minutes):
  python train_npz.py --data data/isign_feats --out runs/debug --limit_rows 2000 --epochs 2
Full run:
  python train_npz.py --data data/isign_feats --out runs/full --epochs 20
Re-running the same command resumes from runs/<name>/last.pt.
"""
import argparse, json, os, random, time, warnings

import numpy as np
import pandas as pd
import sacrebleu
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer, T5ForConditionalGeneration

warnings.filterwarnings("ignore", category=RuntimeWarning)  # all-NaN frames in nanmedian


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/isign_feats")
    p.add_argument("--out", default="runs/debug")
    p.add_argument("--model", default="google-t5/t5-small")
    p.add_argument("--split_dir", default="", help="folder with isign_{train,val,test}_pose_stitch.csv")
    p.add_argument("--limit_rows", type=int, default=0, help="0 = use all training clips")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--bs", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--warmup", type=float, default=0.05, help="fraction of steps")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--max_frames", type=int, default=256)
    p.add_argument("--max_tok", type=int, default=64)
    p.add_argument("--beams", type=int, default=4)
    p.add_argument("--val_batches", type=int, default=30, help="batches used for validation each epoch")
    p.add_argument("--test_batches", type=int, default=0, help="0 = whole test split")
    p.add_argument("--log_every", type=int, default=100)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--test_only", action="store_true", help="skip training, test best.pt")
    return p.parse_args()


# ---------------- data ----------------
def make_splits(df, seed=42, val_frac=0.05, test_frac=0.05):
    """Split by VIDEO (never by clip) and separately per source, so every source is in val/test."""
    split = pd.Series("train", index=df.index)
    rng = random.Random(seed)
    for _, g in df.groupby("source"):
        vids = sorted(g.video_id.unique())
        rng.shuffle(vids)
        nt, nv = max(1, round(len(vids) * test_frac)), max(1, round(len(vids) * val_frac))
        test_v, val_v = set(vids[:nt]), set(vids[nt:nt + nv])
        split[g.index[g.video_id.isin(test_v)]] = "test"
        split[g.index[g.video_id.isin(val_v)]] = "val"
    return split


def preprocess(a, max_frames):
    """(T,75,2) pixel coords -> (T',225): coords centred on the shoulders and scaled by
    shoulder width, plus a 'missing' flag per point. Points 0-32 = body (11/12 = shoulders)."""
    a = a.astype(np.float32)
    if a.shape[0] == 0:
        a = np.full((1, 75, 2), np.nan, np.float32)
    if a.shape[0] > max_frames:
        a = a[np.linspace(0, a.shape[0] - 1, max_frames).round().astype(int)]
    sh = a[:, [11, 12], :]
    center = np.nanmedian(sh.mean(1), axis=0)
    width = np.nanmedian(np.linalg.norm(sh[:, 0] - sh[:, 1], axis=-1))
    if not np.all(np.isfinite(center)):
        center = np.nan_to_num(np.nanmean(a.reshape(-1, 2), 0))
    if not np.isfinite(width) or width < 1e-3:
        width = float(np.nan_to_num(np.nanstd(a))) or 1.0
    a = (a - center) / width
    miss = np.isnan(a[..., 0]).astype(np.float32)
    a = np.clip(np.nan_to_num(a, nan=0.0), -10, 10)
    return np.concatenate([a.reshape(len(a), -1), miss], 1)


class ClipDS(Dataset):
    def __init__(self, df, data_dir, max_frames):
        self.uids, self.shards = df.uid.tolist(), df.shard.tolist()
        self.texts, self.srcs = df.text.tolist(), df.source.tolist()
        self.dir, self.mf, self._open = data_dir, max_frames, {}

    def __len__(self):
        return len(self.uids)

    def __getitem__(self, i):
        name = self.shards[i]
        if name not in self._open:  # each worker opens shards lazily and keeps them open
            self._open[name] = np.load(os.path.join(self.dir, name))
        a = self._open[name][self.uids[i]]
        return torch.from_numpy(preprocess(a, self.mf)), self.texts[i], i


class Collate:
    def __init__(self, tok, max_tok):
        self.tok, self.max_tok = tok, max_tok

    def __call__(self, batch):
        feats, texts, idx = zip(*batch)
        B, T, D = len(feats), max(len(f) for f in feats), feats[0].shape[1]
        x, m = torch.zeros(B, T, D), torch.zeros(B, T, dtype=torch.long)
        for i, f in enumerate(feats):
            x[i, :len(f)], m[i, :len(f)] = f, 1
        enc = self.tok(list(texts), max_length=self.max_tok, truncation=True,
                       padding=True, return_tensors="pt")
        labels = enc.input_ids.masked_fill(enc.attention_mask == 0, -100)
        return x, m, labels, torch.tensor(idx)


# ---------------- model ----------------
class Pose2Text(nn.Module):
    """Keypoints -> MLP -> 2x time downsampling -> T5 encoder-decoder."""

    def __init__(self, t5_name, in_dim=225, dropout=0.1):
        super().__init__()
        self.t5 = T5ForConditionalGeneration.from_pretrained(t5_name)
        d = self.t5.config.d_model
        self.proj = nn.Sequential(nn.Linear(in_dim, d), nn.LayerNorm(d), nn.GELU(),
                                  nn.Dropout(dropout), nn.Linear(d, d))
        self.down = nn.Conv1d(d, d, 3, stride=2, padding=1)

    def encode(self, x, m):
        h = self.down(self.proj(x).transpose(1, 2)).transpose(1, 2)
        return h, m[:, ::2]

    def forward(self, x, m, labels):
        h, m = self.encode(x, m)
        return self.t5(inputs_embeds=h, attention_mask=m, labels=labels).loss

    @torch.no_grad()
    def generate(self, x, m, **kw):
        h, m = self.encode(x, m)
        return self.t5.generate(inputs_embeds=h, attention_mask=m, **kw)


# ---------------- evaluation ----------------
def scores(hyps, refs):
    if not hyps:
        return {"bleu": 0.0, "chrf": 0.0, "n": 0}
    return {"bleu": round(sacrebleu.corpus_bleu(hyps, [refs]).score, 2),
            "chrf": round(sacrebleu.corpus_chrf(hyps, [refs]).score, 2), "n": len(hyps)}


@torch.no_grad()
def evaluate(model, dl, tok, args, dev, max_batches=0, mode="normal"):
    """mode: normal | zeros (no video at all) | shuffle (video from a different clip).
    If 'zeros' or 'shuffle' score close to 'normal', the model is ignoring the signing."""
    model.eval()
    ds, hyps, refs, srcs = dl.dataset, [], [], []
    for bi, (x, m, _, idx) in enumerate(dl):
        if max_batches and bi >= max_batches:
            break
        x, m = x.to(dev), m.to(dev)
        if mode == "zeros":
            x = torch.zeros_like(x)
        elif mode == "shuffle":
            perm = torch.roll(torch.arange(len(x), device=dev), 1)
            x, m = x[perm], m[perm]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model.generate(x, m, max_new_tokens=args.max_tok, num_beams=args.beams)
        hyps += tok.batch_decode(out, skip_special_tokens=True)
        refs += [ds.texts[i] for i in idx.tolist()]
        srcs += [ds.srcs[i] for i in idx.tolist()]
    model.train()
    res = scores(hyps, refs)
    res["by_source"] = {s: scores([h for h, k in zip(hyps, srcs) if k == s],
                                  [r for r, k in zip(refs, srcs) if k == s]) for s in sorted(set(srcs))}
    return res, list(zip(srcs, refs, hyps))


# ---------------- main ----------------
def main():
    args = get_args()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    dev = "cuda"
    os.makedirs(args.out, exist_ok=True)

    idx = pd.read_csv(os.path.join(args.data, "index.csv"))[["uid", "shard"]]
    if args.split_dir:  # use a published split (e.g. PoseStitch) with its own (simplified) text
        parts = []
        for s in ("train", "val", "test"):
            p = pd.read_csv(os.path.join(args.split_dir, f"isign_{s}_pose_stitch.csv"))[["uid", "text"]]
            parts.append(p.assign(split=s))
        df = pd.concat(parts, ignore_index=True)
        meta = pd.read_csv(os.path.join(args.data, "iSign_v1.1.csv"))[["uid"]]
        meta = meta.merge(pd.read_csv(os.path.join(args.data, "train_ready.csv"))[["uid", "source"]],
                          on="uid", how="left")
        df = df.merge(meta, on="uid", how="left")
        df["source"] = df.source.fillna("other")
        n0 = df.groupby("split").size().to_dict()
        df = df.merge(idx, on="uid", how="inner").dropna(subset=["text"]).reset_index(drop=True)
        df["text"] = df.text.astype(str)
        print("split clips listed:", n0, "| found in shards:", df.groupby("split").size().to_dict())
    else:
        df = pd.read_csv(os.path.join(args.data, "train_ready.csv"))
        df = df.merge(idx, on="uid", how="inner").dropna(subset=["text"]).reset_index(drop=True)
        df["split"] = make_splits(df, args.seed)
    df[[c for c in ("uid", "video_id", "source", "split") if c in df]].to_csv(
        os.path.join(args.out, "splits.csv"), index=False)
    tr, va, te = (df[df.split == s].reset_index(drop=True) for s in ("train", "val", "test"))
    va = va.sample(frac=1, random_state=args.seed).reset_index(drop=True)  # mix sources for val subset
    if args.limit_rows:
        k = max(200, args.limit_rows // 10)
        tr = tr.sample(min(args.limit_rows, len(tr)), random_state=args.seed)
        va = va.sample(min(k, len(va)), random_state=args.seed)
        te = te.sample(min(k, len(te)), random_state=args.seed)
    print(f"clips  train {len(tr):,} | val {len(va):,} | test {len(te):,}")

    tok = AutoTokenizer.from_pretrained(args.model)
    model = Pose2Text(args.model).to(dev)
    print(f"model  {args.model} | params {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M")

    col = Collate(tok, args.max_tok)
    kw = dict(num_workers=args.workers, collate_fn=col, pin_memory=True,
              persistent_workers=args.workers > 0)
    dl_tr = DataLoader(ClipDS(tr, args.data, args.max_frames), args.bs, shuffle=True, drop_last=True, **kw)
    dl_va = DataLoader(ClipDS(va, args.data, args.max_frames), args.bs, shuffle=False, **kw)
    dl_te = DataLoader(ClipDS(te, args.data, args.max_frames), args.bs, shuffle=False, **kw)

    best_path, last_path = os.path.join(args.out, "best.pt"), os.path.join(args.out, "last.pt")
    if not args.test_only:
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
        total = args.epochs * len(dl_tr)
        warm = max(1, int(total * args.warmup))
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: min((s + 1) / warm, max(0.0, (total - s) / max(1, total - warm))))
        start, best = 0, -1.0
        if os.path.exists(last_path):
            ck = torch.load(last_path, map_location=dev, weights_only=False)
            model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
            sched.load_state_dict(ck["sched"]); start, best = ck["epoch"], ck["best"]
            print(f"resumed from epoch {start} (best val BLEU {best})")

        model.train()
        for ep in range(start, args.epochs):
            t0, run = time.time(), 0.0
            for it, (x, m, y, _) in enumerate(dl_tr, 1):
                x, m, y = x.to(dev, non_blocking=True), m.to(dev), y.to(dev)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = model(x, m, y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
                run += loss.item()
                if it % args.log_every == 0 or it == len(dl_tr):
                    print(f"ep {ep + 1} | step {it}/{len(dl_tr)} | loss {run / it:.3f} | "
                          f"{(time.time() - t0) / 60:.1f} min", flush=True)
            res, samples = evaluate(model, dl_va, tok, args, dev, args.val_batches)
            print(f"== ep {ep + 1} VAL  BLEU {res['bleu']} | chrF {res['chrf']} | n {res['n']}")
            for s, r, h in samples[:3]:
                print(f"   [{s}] REF: {r}\n          OUT: {h}")
            if res["bleu"] > best:
                best = res["bleu"]
                torch.save(model.state_dict(), best_path)
                print("   saved best.pt")
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                        "epoch": ep + 1, "best": best}, last_path)

    # ---- final test with controls ----
    model.load_state_dict(torch.load(best_path, map_location=dev))
    results = {}
    for mode in ("normal", "zeros", "shuffle"):
        res, samples = evaluate(model, dl_te, tok, args, dev, args.test_batches, mode)
        results[mode] = res
        print(f"== TEST {mode:8s} BLEU {res['bleu']} | chrF {res['chrf']} | n {res['n']} | "
              + " ".join(f"{s}: {v['bleu']}" for s, v in res["by_source"].items()))
        if mode == "normal":
            pd.DataFrame(samples, columns=["source", "reference", "prediction"]).to_csv(
                os.path.join(args.out, "test_predictions.csv"), index=False)
    with open(os.path.join(args.out, "test_results.json"), "w") as f:
        json.dump(results, f, indent=2)
    print("saved test_results.json and test_predictions.csv in", args.out)


if __name__ == "__main__":  # required on Windows for DataLoader workers
    main()
