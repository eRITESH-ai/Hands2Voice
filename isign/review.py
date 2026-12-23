"""Make a page that plays each test clip beside its correct sentence and the model's translation."""
import argparse, html, os, webbrowser

import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer

from train_npz import Pose2Text, preprocess

PAGE = """<!doctype html><meta charset="utf-8"><title>Clip review</title>
<style>body{font:16px/1.5 system-ui;max-width:1000px;margin:24px auto;padding:0 16px}
.c{display:flex;gap:20px;flex-wrap:wrap;border-top:1px solid #bbb;padding:18px 0}
video{width:400px;max-width:100%;background:#000}.t{flex:1;min-width:280px}
#n{position:sticky;top:0;background:#fff;padding:10px 0;font-weight:600}label{margin-right:16px}</style>
<h1>Clip review</h1><p>Watch each clip, compare the sentences, then mark the VIDEO translation.</p>
<div id="n"></div>ROWS<script>
function count(){var o=[];["Correct","Partly","Wrong"].forEach(function(k){
o.push(k+": "+document.querySelectorAll('input[value="'+k+'"]:checked').length)});
document.getElementById("n").textContent=o.join("   |   ")+"   |   of TOTAL"}
document.addEventListener("change",count);count()</script>"""


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--clips", default="review")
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
        return tok.batch_decode(model.generate(x, m, max_new_tokens=64, num_beams=4), skip_special_tokens=True)[0]

    shard = pd.read_csv(os.path.join(a.data, "index.csv")).set_index("uid").shard
    d = pd.read_csv(os.path.join(a.clips, "sentences.csv"))
    d["dataset"] = [translate(np.load(os.path.join(a.data, shard[u]))[u]) for u in d.uid]
    d["video"] = [translate(np.load(os.path.join(a.clips, os.path.splitext(f)[0] + ".npy"))) for f in d.file]
    rows = ""
    for i, r in enumerate(d.itertuples()):
        marks = "".join(f'<label><input type="radio" name="r{i}" value="{k}"> {k}</label>'
                        for k in ("Correct", "Partly", "Wrong"))
        rows += (f'<div class="c"><video controls preload="metadata" src="{r.file}"></video><div class="t">'
                 f"<b>{i + 1}. Correct sentence</b><br>{html.escape(r.reference)}<br><br>"
                 f"<b>Model, from the VIDEO</b><br>{html.escape(r.video)}<br><br>"
                 f"<b>Model, from DATASET keypoints</b><br>{html.escape(r.dataset)}<br><br>{marks}</div></div>")
        print(f"\n{i + 1}. CORRECT: {r.reference}\n   VIDEO:   {r.video}\n   DATASET: {r.dataset}")
    d.to_csv(os.path.join(a.clips, "results.csv"), index=False)
    page = os.path.abspath(os.path.join(a.clips, "review.html"))
    with open(page, "w", encoding="utf-8") as f:
        f.write(PAGE.replace("ROWS", rows).replace("TOTAL", str(len(d))))
    print(f"\nVIDEO and DATASET identical: {(d.video == d.dataset).sum()} of {len(d)}\nopened {page}")
    webbrowser.open("file:///" + page.replace("\\", "/"))


if __name__ == "__main__":
    main()
