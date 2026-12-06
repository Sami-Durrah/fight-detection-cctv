# Fight Detection on CCTV — MobileNetV2 + BiLSTM

The AI component of a **smart prison management system** (4th-year team project, 4 students).
**My role:** the entire AI part — data preparation, models, training, evaluation, live inference, and the alert format sent to the backend.

![Fight detected](screenshots/detection_fight_red_frame.jpg)

## Idea
The model watches a camera stream and, as soon as it sees a fight, raises an alert with the camera ID, time, confidence and a snapshot.

**Key insight:** the model does not look at raw frames, it looks at the **difference between consecutive frames (motion)**. On raw RGB frames accuracy was 69% (the model memorized places and people); on motion frames, with the same architecture and data, it reached **84%**.

## Results
| Dataset | Test set | Accuracy |
|---|---|---|
| **RWF-2000** (real surveillance footage) | official validation split, 400 unseen clips | **84.0%** (fight recall 83%) |
| Hockey Fights | 150 clips | **96.67%** |

On RWF-2000 this beats ConvLSTM (77%), I3D RGB+flow (81.5%) and C3D (82.75%) from the original paper, and is below Flow Gated Network (87.25%). Note: the paper's models were trained from scratch, while this one uses an ImageNet-pretrained MobileNetV2.

![Confusion matrix](results/rwf2000/motion_model_confusion_matrix.png)

## Architecture
- **Input:** 16 frames sampled every 0.32 s (~5 s), resized to 128×128 → 15 motion frames: `|f(t+1) − f(t)| × 3`.
- **MobileNetV2** inside `TimeDistributed` for per-frame features → **BiLSTM(128)** → Dense → sigmoid.
- **Two-stage training:** frozen backbone, then fine-tuning of the last 30 layers (BatchNorm frozen) at lr 3e-5.
- **Augmentation:** horizontal flip, time reversal, brightness changes; EarlyStopping and ReduceLROnPlateau.

## Live inference
- Frames are sampled by **time**, so it works with any camera FPS.
- **Scene-change detector:** if the whole image changes suddenly, the buffer resets instead of treating it as motion.
- Two consecutive positive windows before alerting, and an **8-second cooldown** between alerts.
- Alerts are emitted as JSON:
  ```json
  {"camera_id": "CAM-01", "timestamp": "2026-11-15T14:16:55", "video_time_sec": 35.2, "confidence": 0.97, "snapshot": "alerts/CAM-01_....jpg"}
  ```

![App timeline and alerts](screenshots/app_timeline_and_alerts.jpg)

## Run
```bash
pip install -r requirements.txt
streamlit run app.py                                   # web UI on http://localhost:8501
python fight_detector.py demo/demo_input.mp4 --out output.mp4
python fight_detector.py 0                             # laptop webcam
```
On Windows you can also double-click `run.bat`.

## Repository
| Path | Contents |
|---|---|
| `fight_detector.py` | Model definition, weight loading, live inference with alerts |
| `app.py` | Streamlit interface |
| `notebooks/fight_detection_rwf2000_training.ipynb` | Full training and evaluation code |
| `model/motion_model_rwf2000_weights.h5` | Trained motion-model weights (15 MB) |
| `results/` | Training curves and confusion matrices (RWF-2000 and Hockey) |
| `demo/` | Demo clip, annotated output and alert snapshots |

## Notes
- Datasets are not included (RWF-2000 is ~4.4 GB); download them from their official sources. The demo clip is a short surveillance sample used only to show the pipeline.
- Trained on a 4 GB GPU with TensorFlow 2.10; the app runs on CPU with TensorFlow 2.20 (weights are loaded by name because layer order differs between versions).
- The notebook was rebuilt from the original training cells in order and has no saved outputs; the original results are in `results/`.

## Tech
TensorFlow · Keras · MobileNetV2 · BiLSTM · OpenCV · NumPy · Streamlit

---
**Sami Durrah AlOmari** · [Portfolio](https://sami-durrah.github.io)
