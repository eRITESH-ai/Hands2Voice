"""Check that every keypoint shard opens and holds the number of clips listed in index.csv."""
import argparse, os

import numpy as np
import pandas as pd


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/isign_feats")
    a = p.parse_args()
    bad = []
    for name, want in pd.read_csv(os.path.join(a.data, "index.csv")).shard.value_counts().sort_index().items():
        try:
            got = len(np.load(os.path.join(a.data, name)).files)
        except Exception as e:
            got = type(e).__name__
        if got != want:
            bad.append(name)
            print(f"{name}: found {got}, expected {want}")
    print("bad shards:", bad or "none")


if __name__ == "__main__":
    main()
