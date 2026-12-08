<p align="center">
  <h1 align="center">🖐️ Hand Detection</h1>
  <p align="center">
    <b>Reads hand photos from a dataset, marks the hand and counts its fingers, and saves the results as downloadable files!</b><br>
    Lightweight OpenCV pipeline — no heavy MediaPipe by default.
  </p>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.11%20%7C%203.12-blue" alt="Python">
  <img src="https://img.shields.io/badge/OpenCV-4.11-5C3EE8" alt="OpenCV">
  <img src="https://img.shields.io/badge/OpenCV--only-light-brightgreen" alt="OpenCV only, lightweight">
  <img src="https://img.shields.io/badge/license-MIT-green" alt="MIT">
</p>

---

## 🖼️ Dataset

30 hand photos in the `dataset/` folder, evenly sampled from the public
hand-gesture dataset on GitHub:
[`shimaazizi/HandGesture-Recognizer`](https://github.com/shimaazizi/HandGesture-Recognizer)
(MIT-licensed; 200 images, 4 classes — resized to 256×256 here):

| Pose | Files | Count |
|---|---|---|
| ✋ Open palm | `01_open_palm_*.jpg` – `08_open_palm_*.jpg` | 8 |
| ✌️ Peace sign | `09_peace_*.jpg` – `15_peace_*.jpg` | 7 |
| 👍 Thumbs up | `16_thumbs_up_*.jpg` – `22_thumbs_up_*.jpg` | 7 |
| ✊ Fist | `23_fist_*.jpg` – `30_fist_*.jpg` | 8 |

Outputs are saved to `output/` (annotated images + `report.txt` + `results.json`) —
on GitHub Actions they are uploaded as a downloadable artifact.

---

## ✨ Features

| Feature | Description |
|---|---|
| 🗂️ **Dataset mode** | Hand photos are read from `dataset/`, processed, and saved to `output/` (GitHub Actions artifact) |
| 🖐️ **Light hand detection (default)** | Pure OpenCV: skin-color segmentation + finger counting from contour convexity defects (estimated) — no MediaPipe |
| ✌️ **Exact hand pose (optional)** | With the optional `vision` extra: 21-landmark skeleton + pose name (open palm, peace, thumbs up, fist…) |
| ⚡ **Fast** | Large photos are downscaled automatically; processing runs off the async event loop |

> ℹ️ The light skin-color mode is approximate: on the bundled 30-photo dataset it
> finds a hand contour in about half the photos (backgrounds/skin tones vary a lot).
> The optional exact MediaPipe mode is the accurate path for messy photos.

## 📸 How to use

Put hand photos in the `dataset/` folder and run it. Outputs land in `output/`:

```
output/
├── 01_open_palm_01_annotated.jpg
├── ...
├── report.txt      # human-readable results per photo
└── results.json    # structured results (hands, fingers, poses)
```

Example `report.txt` entry:

```
=== 01_open_palm_01.jpg (1/30)
🖐️ Image analysis result
──────────────────
✋ Hand 1 (Unknown): 2 finger(s) — Hand · 2 fingers (OpenCV estimate)
```

## 🚀 Quick start

### 1) Run locally
```bash
git clone https://github.com/OWNER/hand-detection.git
cd hand-detection

python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Process the dataset: outputs go to output/
PYTHONPATH=src python -m hand_detection.dataset_runner
```

### 2) Run with GitHub Actions — dataset to downloadable artifact 🎓

There is one workflow:

| Workflow | When it runs | Secrets needed |
|---|---|---|
| **Process hand dataset (manual)** (`process-dataset.yml`) | Manually: processes the hand photos in `dataset/` and uploads `output/` as the `annotated-results` artifact | — none |

**Steps:**

1. Commit your photos into the repo's `dataset/` folder.
2. Go to the **Actions** tab → **Process hand dataset (manual)** → **Run workflow**
   → set the max number of photos to process.
3. When the run finishes, open it and scroll to the **Artifacts** section at the bottom
   of the Summary page → download **`annotated-results`** (a zip with the annotated
   images + `report.txt` + `results.json`). 📸
4. Run logs are on the same job page in GitHub.

> 💡 **Lightweight:** only OpenCV is installed (no MediaPipe, no multi-hundred-MB jax).
> Fingers are counted with skin segmentation + convexity defects.
> For the exact mode (21-landmark skeleton) you can optionally install it:
> `pip install -e ".[vision]"`.
>
> The generated `output/` folder is git-ignored and never committed.

## 🗂️ Project structure

```
hand-detection/
├── .github/workflows/process-dataset.yml  # manual Action: hand dataset → artifact
├── dataset/                     # 30 hand photos (open palm / peace / thumbs up / fist)
├── src/hand_detection/
│   ├── dataset_runner.py        # read dataset photos, detect hands, save outputs to output/
│   ├── detector.py              # light OpenCV hand detection; MediaPipe optional (exact)
│   ├── gestures.py              # finger counting + pose classification (exact mode)
│   └── config.py                # settings from environment variables
└── requirements.txt / pyproject.toml
```

## 🖐️ Supported hand poses (exact MediaPipe mode)

> This table applies to the optional MediaPipe mode (21-landmark skeleton + per-finger names).
> The default light mode only **estimates the finger count**.

| Extended fingers | Pose | Emoji |
|---|---|---|
| All 5 | Open Palm | ✋ |
| None | Fist | ✊ |
| Index only | Pointing | ☝️ |
| Index + middle | Peace | ✌️ |
| Index + pinky | Rock On | 🤘 |
| Thumb + index + pinky | I Love You | 🤟 |
| Thumb only | Thumbs Up | 👍 |
| No thumb, 4 fingers | Four | 4️⃣ |
| No thumb/pinky | Three | 3️⃣ |

Finger counting in the exact mode is **rotation-invariant** (upside-down or
sideways hands work too), because it compares the fingertip-to-wrist distance
against the previous joint instead of raw image coordinates.

## ▶️ Run locally

```bash
pip install -r requirements.txt
PYTHONPATH=src python -m hand_detection.dataset_runner
# outputs: output/*_annotated.jpg, output/report.txt, output/results.json
```

## ⚙️ Environment variables

| Variable | Default | Description |
|---|---|---|
| `DATASET_DIR` | `dataset` | Input hand-photos folder |
| `OUTPUT_DIR` | `output` | Where annotated results are saved |
| `MAX_DATASET_PHOTOS` | `30` | Max photos processed per run |
| `MAX_IMAGE_DIM` | `1600` | Max long side (px) before processing |
| `LOG_LEVEL` | `INFO` | Log level |

## 🛣️ Roadmap

- [ ] More poses in light mode (pointing, rock-on…) with better counting
- [ ] A "count the fingers" learning mode for kids 🎨
- [ ] Video / GIF support

## 📄 License

MIT — free to use and modify. Dataset samples: see the source repository above.
