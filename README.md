# Hand Detection

Reads hand photos from `dataset/`, marks the hand and counts fingers (OpenCV skin segmentation + contour defects), saves annotated images + `report.txt` + `results.json` to `output/`.

## Run

```bash
pip install -r requirements.txt
python main.py
```

Optional: `python main.py DATASET_DIR OUTPUT_DIR`

## GitHub Actions

`.github/workflows/run.yml` — run manually from the Actions tab; downloads `output/` as an artifact.

## Structure

```
main.py          # everything
dataset/         # input photos
requirements.txt
```

MIT. Dataset: [shimaazizi/HandGesture-Recognizer](https://github.com/shimaazizi/HandGesture-Recognizer)
