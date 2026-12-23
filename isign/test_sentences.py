"""Translate the fetched iSign clips and compare with the correct sentences.

For each clip it prints:
  CORRECT  the true English sentence
  DATASET  the model's output from iSign's own keypoints (what the test score is based on)
  VIDEO    the model's output from OUR keypoints, extracted from the video (the live path)
If DATASET and VIDEO are similar, our live keypoint extraction is right.
Run in venv:  python test_sentences.py
"""
import argparse, os

import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer

from train_npz import Pose2Text, preprocess


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--clips", default="clips")
    p.add_argument("--data", default="data/isign_feats")
    p.add_argument("--ckpt", default="runs/clean100/best.pt")
    p.add_argument("--model", default="google-t5/t5-small")
    a = p.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(a.model)
    model = Pose2Text(a.model)
    model.load_state_dict(torch.load(a.ckpt, map_location="cpu"))
    model.to(dev).eval()

    def translate(kp):
        x = torch.from_numpy(preprocess(kp, 256)).unsqueeze(0).to(dev)
        m = torch.ones(1, x.shape[1], dtype=torch.long, device=dev)
        out = model.generate(x, m, max_new_tokens=64, num_beams=4)  # same settings as the test score
        return tok.batch_decode(out, skip_special_tokens=True)[0]

    shard = pd.read_csv(os.path.join(a.data, "index.csv")).set_index("uid").shard
    print("\nmodel:", a.ckpt)
    for r in pd.read_csv(os.path.join(a.clips, "sentences.csv")).itertuples():
        ref = np.load(os.path.join(a.data, shard[r.uid]))[r.uid]
        path = os.path.join(a.clips, os.path.splitext(r.file)[0] + ".npy")
        ours = np.load(path) if os.path.exists(path) else None
        print(f"\n{r.file}  [{r.kind}]")
        print("  CORRECT:", r.reference)
        print("  DATASET:", translate(ref), f"({len(ref)} frames)")
        print("  VIDEO:  ", f"{translate(ours)} ({len(ours)} frames)" if ours is not None
              else f"no {path}: run extract_video.py first")


if __name__ == "__main__":
    main()
