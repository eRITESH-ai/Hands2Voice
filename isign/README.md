# ISL sentence translation (pose to text)

Translates Indian Sign Language sentences into English from body and hand keypoints.

`video -> MediaPipe (75 keypoints) -> normalisation (225 values per frame) -> projection to 512 -> temporal convolution (stride 2) -> T5-small encoder-decoder -> English`

The projection and convolution are trained from scratch and T5-small is fine-tuned, 61.7M parameters in total. Data: [iSign v1.1](https://huggingface.co/datasets/Exploration-Lab/iSign) (gated, CC BY-NC-SA).

## Results

| Run | Test split | BLEU-4 | chrF | No video | Wrong video |
| --- | --- | --- | --- | --- | --- |
| 100 epochs | Video-separated (6,358 clips) | **4.07** | 21.92 | 0.06 | 0.47 |
| 20 epochs | Video-separated | 2.04 | 17.83 | 0.0 | 0.51 |
| 100 epochs | PoseStitch (6,304 clips) | **6.82** | 24.16 | 0.0 | 0.29 |
| 20 epochs | PoseStitch | 4.54 | 20.43 | 0.21 | 0.35 |

Published on the PoseStitch split, not reproduced here: ISLiM 5.85, PoseStitch-SLT 3.43.

BLEU-4 is the sacreBLEU corpus score. The two splits are not comparable: the video-separated split keeps case and punctuation, while the PoseStitch split uses lowercase text with names replaced by "person".

**The PoseStitch split shares videos between train and test:** 99.1% of its test clips come from videos that are also in training (`check_overlap.py`). Our own split keeps every video in one set only.

### Limits

- Most sentences are not translated correctly. Names and numbers are often wrong, and wrong output can still sound fluent. Do not use it without a person confirming the text.
- Each result is a single training run.
- The splits separate videos, not signers, so performance on new signers is unknown.
- Face keypoints are not used.

## Use

Run from a folder that holds `data/isign_feats` (keypoint shards, `index.csv`, `train_ready.csv`). Neither the data nor the trained weights are in this repository.

```
pip install -r isign/requirements.txt          # environment 1: training and translation
pip install -r isign/requirements-video.txt    # environment 2: keypoints from video

python isign/train_npz.py --data data/isign_feats --out runs/clean100 --epochs 100
python isign/extract_video.py --video clip.mp4 --out clip.npy
python isign/translate.py --ckpt runs/clean100/best.pt clip.npy
```

| Script | Purpose |
| --- | --- |
| `train_npz.py` | Train and test, with no-video and wrong-video controls. `--split_dir` uses the PoseStitch split |
| `rescore.py` | sacreBLEU, PS-BLEU and chrF on saved predictions |
| `extract_video.py` | Video or webcam to keypoints |
| `translate.py` | Keypoints to the top 3 sentences |
| `get_clips.py`, `test_sentences.py`, `review.py` | Fetch a few iSign test videos and compare translations |
| `diagnose.py` | Replace parts of the input to measure what the model relies on |
| `check_shards.py`, `check_overlap.py` | Data integrity and split leakage |
