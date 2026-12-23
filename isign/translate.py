"""Translate keypoint files (.npy from extract_video.py) into English with a trained model.

Usage (run in the training venv):
  python translate.py --ckpt runs/ps_small100/best.pt clips/test1.npy clips/test2.npy
Shows the top 3 candidate sentences per clip (for the 'confirm' step of the app).
"""
import argparse, time

import numpy as np
import torch
from transformers import AutoTokenizer

from train_npz import Pose2Text, preprocess


def main():
    p = argparse.ArgumentParser()
    p.add_argument("files", nargs="+", help=".npy keypoint files, shape (frames, 75, 2)")
    p.add_argument("--ckpt", default="runs/ps_small100/best.pt")
    p.add_argument("--model", default="google-t5/t5-small", help="must match the trained model")
    p.add_argument("--max_frames", type=int, default=256)
    p.add_argument("--beams", type=int, default=5)
    p.add_argument("--top", type=int, default=3)
    p.add_argument("--cpu", action="store_true")
    a = p.parse_args()

    dev = "cpu" if a.cpu or not torch.cuda.is_available() else "cuda"
    tok = AutoTokenizer.from_pretrained(a.model)
    model = Pose2Text(a.model)
    model.load_state_dict(torch.load(a.ckpt, map_location="cpu"))
    model.to(dev).eval()
    print(f"loaded {a.ckpt} on {dev}\n")

    for f in a.files:
        kp = np.load(f)
        x = torch.from_numpy(preprocess(kp, a.max_frames)).unsqueeze(0).to(dev)
        m = torch.ones(1, x.shape[1], dtype=torch.long, device=dev)
        t0 = time.time()
        with torch.no_grad():
            out = model.generate(x, m, max_new_tokens=64, num_beams=a.beams,
                                 num_return_sequences=min(a.top, a.beams),
                                 no_repeat_ngram_size=3, repetition_penalty=1.3)
        texts = tok.batch_decode(out, skip_special_tokens=True)
        print(f"{f}  ({kp.shape[0]} frames, {kp.shape[0] / 25:.1f} s, translated in {time.time() - t0:.2f} s)")
        for i, t in enumerate(texts, 1):
            print(f"   {i}. {t}")
        print()


if __name__ == "__main__":
    main()
