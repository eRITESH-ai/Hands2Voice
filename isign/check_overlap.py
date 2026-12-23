"""Count how many val/test clips of the PoseStitch split come from videos also used in training."""
import argparse, os

import pandas as pd


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/isign_feats")
    p.add_argument("--split_dir", default="ISLiM/data/splits")
    a = p.parse_args()
    ready = pd.read_csv(os.path.join(a.data, "train_ready.csv"))[["uid", "video_id"]]
    vid = dict(zip(ready.uid, ready.video_id))
    sets = {}
    for s in ("train", "val", "test"):
        d = pd.read_csv(os.path.join(a.split_dir, f"isign_{s}_pose_stitch.csv"))
        d["video"] = [vid.get(u, u.rsplit("-", 1)[0].rstrip("-")) for u in d.uid]
        sets[s] = d
        print(f"{s:5s}: {len(d):,} clips from {d.video.nunique():,} videos")
    train = set(sets["train"].video)
    for s in ("val", "test"):
        shared = sets[s].video.isin(train)
        print(f"{s}: {shared.mean() * 100:.1f}% of clips come from videos also in train")


if __name__ == "__main__":
    main()
