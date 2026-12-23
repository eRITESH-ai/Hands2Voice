"""Video file or webcam -> MediaPipe Holistic -> keypoints in the same format as the training shards.

Output: .npy with shape (frames, 75, 2), float16, pixel coordinates, NaN where a point is missing.
Point order: 33 body, 21 left hand, 21 right hand (same as iSign training data). Resampled to 25 fps.

Usage (run in venv_rt):
  python extract_video.py --video my_clip.mp4 --out clips/my_clip.npy --show
  python extract_video.py --webcam --out clips/webcam.npy          (press q to stop)
"""
import argparse, os, time

import cv2
import mediapipe as mp
import numpy as np

TARGET_FPS = 25.0  # iSign frame rate
mp_h = mp.solutions.holistic
draw = mp.solutions.drawing_utils


def frame_points(res, w, h):
    kp = np.full((75, 2), np.nan, np.float32)
    for lms, off in ((res.pose_landmarks, 0), (res.left_hand_landmarks, 33), (res.right_hand_landmarks, 54)):
        if lms:
            for i, lm in enumerate(lms.landmark):
                kp[off + i] = (lm.x * w, lm.y * h)
    return kp


def resample(kps, times):
    """Pick the frame nearest to each 1/25 s tick, so speed matches the training data."""
    times = np.asarray(times) - times[0]
    ticks = np.arange(0, times[-1] + 1e-6, 1 / TARGET_FPS)
    idx = np.clip(np.searchsorted(times, ticks), 0, len(times) - 1)
    return np.stack(kps)[idx]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--video", help="path to a video file")
    p.add_argument("--webcam", action="store_true", help="use the webcam instead (press q to stop)")
    p.add_argument("--cam", type=int, default=0, help="webcam number")
    p.add_argument("--out", required=True, help="output .npy path")
    p.add_argument("--show", action="store_true", help="show the video with detected points")
    a = p.parse_args()
    if not a.video and not a.webcam:
        p.error("give --video PATH or --webcam")

    cap = cv2.VideoCapture(a.cam, cv2.CAP_DSHOW) if a.webcam else cv2.VideoCapture(a.video)
    if not cap.isOpened():
        raise SystemExit("could not open " + ("webcam" if a.webcam else a.video))
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    show = a.show or a.webcam

    kps, times, n = [], [], 0
    with mp_h.Holistic(model_complexity=1, refine_face_landmarks=False,
                       min_detection_confidence=0.5, min_tracking_confidence=0.5) as hol:
        t0 = time.time()
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            h, w = frame.shape[:2]
            res = hol.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            kps.append(frame_points(res, w, h))
            times.append(time.time() - t0 if a.webcam else n / src_fps)
            n += 1
            if show:
                vis = frame.copy()
                for lms, conn in ((res.pose_landmarks, mp_h.POSE_CONNECTIONS),
                                  (res.left_hand_landmarks, mp_h.HAND_CONNECTIONS),
                                  (res.right_hand_landmarks, mp_h.HAND_CONNECTIONS)):
                    if lms:
                        draw.draw_landmarks(vis, lms, conn)
                vis = cv2.flip(vis, 1) if a.webcam else vis  # mirror only the preview, never the data
                cv2.putText(vis, f"frames {n}  (q = stop)", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                cv2.imshow("Hands2Voice keypoints", vis)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    cap.release()
    cv2.destroyAllWindows()
    if not kps:
        raise SystemExit("no frames read")

    out = (resample(kps, times) if a.webcam else np.stack(kps)).astype(np.float16)
    fps = TARGET_FPS if a.webcam else src_fps
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    np.save(a.out, out)
    no_hands = np.mean(np.isnan(out[:, 33:, 0]).all(1))
    no_body = np.mean(np.isnan(out[:, 11, 0]))
    print(f"read {n} frames at {src_fps:.0f} fps -> saved {len(out)} frames at {fps:.0f} fps "
          f"({len(out) / fps:.1f} s), shape {out.shape}")
    print(f"frames with no hands: {no_hands:.0%} | frames with no body: {no_body:.0%}")
    print("saved", a.out)


if __name__ == "__main__":
    main()
