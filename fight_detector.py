"""
Fight detection on CCTV video (motion model).

The model: MobileNetV2 (per frame, inside TimeDistributed) -> BiLSTM(128) -> Dense -> sigmoid.
Its input is not raw frames but the *frame difference* |f(t+1) - f(t)| x 3 over 16 frames
sampled every ~0.32 s, so it learns motion instead of memorising the scene.
Trained on RWF-2000 (real surveillance clips). Test accuracy on the official RWF-2000 val split: 84.0%.

Usage from the command line:
    python fight_detector.py demo/demo_input.mp4 --out output.mp4
"""
import argparse
import json
import os
from collections import deque
from datetime import datetime

import cv2
import numpy as np
from tensorflow import keras
from tensorflow.keras import layers

HERE = os.path.dirname(os.path.abspath(__file__))
WEIGHTS = os.path.join(HERE, "model", "motion_model_rwf2000_weights.h5")

NUM_FRAMES = 16                                  # frames per window
IMG_SIZE = 128
DIFF_GAIN = 3.0                                  # amplify frame differences
SAMPLE_SEC = (29 * 5 / 30) / (NUM_FRAMES - 1)    # ~0.32 s between sampled frames (same as training)
CUT_THR = 40.0                                   # whole-scene change -> reset the buffer
COOLDOWN = 8.0                                   # seconds between two alerts


def build_model(num_frames=NUM_FRAMES - 1, img_size=IMG_SIZE):
    """Same architecture as training. weights=None: every weight comes from the .h5 file (works offline)."""
    base = keras.applications.MobileNetV2(input_shape=(img_size, img_size, 3), include_top=False,
                                          weights=None, pooling="avg")
    inp = keras.Input(shape=(num_frames, img_size, img_size, 3))
    x = layers.Rescaling(1 / 127.5, offset=-1)(inp)
    x = layers.TimeDistributed(base, name="frame_features")(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Bidirectional(layers.LSTM(128))(x)
    x = layers.Dropout(0.4)(x)
    x = layers.Dense(64, activation="relu")(x)
    out = layers.Dense(1, activation="sigmoid")(x)
    return keras.Model(inp, out, name="mobilenet_bilstm_motion")


def load_model(weights=WEIGHTS):
    """
    The weights were saved with TF 2.10 after fine-tuning, so the backbone weights are stored
    trainable-first. Newer Keras loads them by position and fails, so we match them by name.
    """
    import h5py

    model = build_model()
    base = model.get_layer("frame_features").layer
    with h5py.File(weights, "r") as f:
        # backbone: "block_14_expand/kernel:0" -> layer "block_14_expand", weight "kernel"
        g = f["frame_features"]
        saved = {n.decode() if isinstance(n, bytes) else n: g[n][()] for n in g.attrs["weight_names"]}
        for layer in base.layers:
            for w in layer.weights:
                key = f"{layer.name}/{w.name}:0"
                if key not in saved:                       # DepthwiseConv2D: "kernel" was "depthwise_kernel"
                    key = f"{layer.name}/depthwise_{w.name}:0"
                w.assign(saved.pop(key))
        if saved:
            raise ValueError(f"unused backbone weights: {list(saved)[:5]}")
        # head layers keep their order, so position-based loading is safe
        bidir = [l for l in model.layers if isinstance(l, layers.Bidirectional)]
        dense = [l for l in model.layers if isinstance(l, layers.Dense)]
        for lname, target in zip(["bidirectional", "dense", "dense_1"], bidir + dense):
            g = f[lname]
            target.set_weights([g[n][()] for n in g.attrs["weight_names"]])
    return model


class FastRunner:
    """
    Same maths as model(diff_window), but faster for streams: TimeDistributed applies MobileNetV2
    to each motion frame independently, so each frame's features are computed once and reused by
    the next 14 windows (one backbone call per sampled frame instead of 15).
    """

    def __init__(self, model):
        td = model.get_layer("frame_features")
        rescale = [l for l in model.layers if isinstance(l, layers.Rescaling)][0]
        f_in = keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
        self.features = keras.Model(f_in, td.layer(rescale(f_in)))
        h_in = keras.Input(shape=(NUM_FRAMES - 1, td.layer.output.shape[-1]))
        x = h_in
        for l in model.layers[model.layers.index(td) + 1:]:
            x = l(x)
        self.head = keras.Model(h_in, x)
        self.feats = deque(maxlen=NUM_FRAMES - 1)

    def reset(self):
        self.feats.clear()

    def push(self, prev_frame, frame):
        """add one motion frame; returns the fight probability once 15 are buffered, else None"""
        d = np.clip(np.abs(frame - prev_frame) * DIFF_GAIN, 0, 255)[None]
        self.feats.append(self.features(d, training=False)[0].numpy())
        if len(self.feats) < NUM_FRAMES - 1:
            return None
        return float(self.head(np.stack(self.feats)[None], training=False)[0, 0])


def analyze_video(model, source, out_path=None, threshold=0.5, consecutive=2,
                  camera_id="CAM-01", alert_dir=None, progress=None):
    """
    Runs the model over a video the way a live camera would be processed.
    Returns (timeline, alerts):
      timeline: list of (video_time_sec, fight_probability) for each analysed window
      alerts:   list of JSON-ready dicts (the payload the backend receives)
    """
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {source}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps < 1 or fps > 120:
        fps = 30
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0

    runner = model if isinstance(model, FastRunner) else FastRunner(model)
    runner.reset()
    buf, writer = deque(maxlen=NUM_FRAMES), None
    next_t, frame_i, streak, prob = 0.0, 0, 0, 0.0
    last_alert_t = -1e9
    timeline, alerts = [], []
    if alert_dir:
        os.makedirs(alert_dir, exist_ok=True)

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = frame_i / fps
        frame_i += 1

        if t >= next_t:
            next_t += SAMPLE_SEC
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            small = cv2.resize(rgb, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA).astype(np.float32)

            # scene cut (light switched, camera moved): start over instead of reading it as motion
            if buf and np.abs(small - buf[-1]).mean() > CUT_THR:
                buf.clear()
                runner.reset()
                streak, prob = 0, 0.0
            p = runner.push(buf[-1], small) if buf else None
            buf.append(small)

            if p is not None:
                prob = p
                timeline.append((round(t, 2), prob))
                streak = streak + 1 if prob >= threshold else 0

                if streak >= consecutive and t - last_alert_t > COOLDOWN:
                    last_alert_t = t
                    ts = datetime.now().isoformat(timespec="seconds")
                    alert = {"camera_id": camera_id, "timestamp": ts,
                             "video_time_sec": round(t, 1), "confidence": round(prob, 3)}
                    if alert_dir:
                        snap = os.path.join(alert_dir, f"{camera_id}_{t:06.1f}s.jpg")
                        cv2.imwrite(snap, frame)
                        alert["snapshot"] = snap
                    alerts.append(alert)

        if out_path:
            fight = streak >= consecutive
            color = (0, 0, 255) if fight else (0, 200, 0)
            h, w = frame.shape[:2]
            if fight:
                cv2.rectangle(frame, (0, 0), (w - 1, h - 1), color, 6)
            label = "FIGHT!" if fight else ("Normal" if len(buf) == NUM_FRAMES else "warming up...")
            cv2.putText(frame, f"{label}  p={prob:.2f}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            cv2.putText(frame, camera_id, (10, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            if writer is None:
                # .webm (VP8) plays in any browser; .mp4 (mp4v) plays in desktop players
                fourcc = "VP80" if out_path.lower().endswith(".webm") else "mp4v"
                writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*fourcc), fps, (w, h))
            writer.write(frame)

        if progress and total:
            progress(min(frame_i / total, 1.0))

    cap.release()
    if writer:
        writer.release()
    return timeline, alerts


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Fight detection on a CCTV video")
    ap.add_argument("source", help="video path, or 0 for the webcam")
    ap.add_argument("--out", help="save an annotated copy of the video")
    ap.add_argument("--threshold", type=float, default=0.5)
    args = ap.parse_args()
    src = int(args.source) if args.source.isdigit() else args.source
    m = load_model()
    tl, al = analyze_video(m, src, out_path=args.out, threshold=args.threshold,
                           alert_dir=os.path.join(HERE, "alerts_output"))
    print(f"windows analysed: {len(tl)} | alerts: {len(al)}")
    for a in al:
        print(json.dumps(a, ensure_ascii=False))
