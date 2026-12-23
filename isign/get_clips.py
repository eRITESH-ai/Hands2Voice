"""Fetch a few iSign TEST sentence videos without downloading the 58 GB dataset.

Picks clips from the clean (video-separated) test split, so the model never saw these videos:
  random = picked blindly (a fair picture of the model)
  best   = where the model did best in the saved test (shows what a good case looks like)
Run in venv, after `hf auth login`:
  python get_clips.py
"""
import argparse, io, os, zipfile

import pandas as pd
import sacrebleu

REPO = "datasets/Exploration-Lab/iSign"
PARTS = ["iSign-videos_v1.1_part_aa", "iSign-videos_v1.1_part_ab"]


class Joined(io.RawIOBase):
    """Several files read as one, so the split zip opens without joining it on disk."""

    def __init__(self, files, sizes):
        self.files, self.sizes, self.total, self.pos = files, sizes, sum(sizes), 0

    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.pos

    def seek(self, off, whence=0):
        self.pos = off + (0, self.pos, self.total)[whence]
        return self.pos

    def readinto(self, buf):
        start = 0
        for f, size in zip(self.files, self.sizes):
            if self.pos < start + size:
                f.seek(self.pos - start)
                data = f.read(min(len(buf), start + size - self.pos))
                buf[:len(data)] = data
                self.pos += len(data)
                return len(data)
            start += size
        return 0


def open_remote():
    from huggingface_hub import HfFileSystem
    fs = HfFileSystem()
    paths = [f"{REPO}/{p}" for p in PARTS]
    return Joined([fs.open(p, "rb", block_size=2 ** 20) for p in paths], [fs.info(p)["size"] for p in paths])


def choose(run, n_random, n_best, seed):
    sp = pd.read_csv(os.path.join(run, "splits.csv"))
    te = sp[sp.split == "test"].reset_index(drop=True)
    pr = pd.read_csv(os.path.join(run, "test_predictions.csv"), keep_default_na=False)
    if len(te) != len(pr) or list(te.source) != list(pr.source):
        raise SystemExit("splits.csv and test_predictions.csv do not line up")
    te["reference"], te["saved_prediction"] = pr.reference, pr.prediction
    te = te[(te.source == "news") & te.reference.str.split().str.len().between(6, 15)].copy()
    te["score"] = [sacrebleu.sentence_chrf(h, [r]).score for h, r in zip(te.saved_prediction, te.reference)]
    best = te.sort_values("score", ascending=False).drop_duplicates("video_id").head(n_best)
    rand = te.drop(best.index).drop_duplicates("video_id").sample(n_random, random_state=seed)
    return pd.concat([rand.assign(kind="random"), best.assign(kind="best")], ignore_index=True)


def main(opener=open_remote):
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="runs/clean100")
    p.add_argument("--out", default="clips")
    p.add_argument("--random", type=int, default=3)
    p.add_argument("--best", type=int, default=2)
    p.add_argument("--seed", type=int, default=1)
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    sel = choose(a.run, a.random, a.best, a.seed)
    print("opening the remote zip (reads only its file list) ...", flush=True)
    with zipfile.ZipFile(io.BufferedReader(opener(), 2 ** 20)) as z:
        names = {os.path.splitext(os.path.basename(n))[0]: n for n in z.namelist() if not n.endswith("/")}
        print(f"{len(names):,} videos listed")
        files = []
        for i, r in sel.iterrows():
            if r.uid not in names:
                raise SystemExit(f"{r.uid} not in the zip. Example names: {list(names.values())[:3]}")
            name = f"sent{i + 1}" + os.path.splitext(names[r.uid])[1]
            with open(os.path.join(a.out, name), "wb") as f:
                f.write(z.read(names[r.uid]))
            files.append(name)
            print(f"saved {name} [{r.kind}] {r.reference}", flush=True)
    sel.insert(0, "file", files)
    sel.drop(columns="score").to_csv(os.path.join(a.out, "sentences.csv"), index=False)
    print("done: list saved in", os.path.join(a.out, "sentences.csv"))


if __name__ == "__main__":
    main()
