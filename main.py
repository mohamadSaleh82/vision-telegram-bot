"""Hand detection: reads photos from dataset/, counts fingers, saves to output/.

Run:
    python main.py

Optional: python main.py DATASET_DIR OUTPUT_DIR
"""

import json
import sys
from pathlib import Path

import cv2
import numpy as np

DATASET_DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("dataset")
OUTPUT_DIR = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("output")
MAX_PHOTOS = 30
MAX_DIM = 1600
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
COLORS = [(255, 180, 0), (0, 220, 120)]
GESTURES = {
    5: ("Open Palm", "✋"),
    4: ("Hand - 4 fingers", "🖐️"),
    3: ("Hand - 3 fingers", "🖐️"),
    2: ("Hand - 2 fingers", "✌️"),
    1: ("Hand - 1 finger", "☝️"),
    0: ("Hand", "🖐️"),
}


def resize(img):
    h, w = img.shape[:2]
    longest = max(h, w)
    if longest <= MAX_DIM or longest == 0:
        return img
    s = MAX_DIM / longest
    return cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)


def fit_scale(text, max_width, base=0.55):
    scale = base
    while scale > 0.3:
        (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
        if tw <= max_width:
            break
        scale -= 0.05
    return scale


def label_box(img, xy, text, color):
    x, y = xy
    scale = fit_scale(text, img.shape[1] - 16)
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
    x = max(0, min(x, max(0, img.shape[1] - tw - 16)))
    y = max(th + 10, y)
    cv2.rectangle(img, (x, y - th - 10), (x + tw + 12, y + 4), color, -1)
    cv2.putText(img, text, (x + 6, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 2, cv2.LINE_AA)


def add_info_bar(img, text, height=44):
    bar = np.full((height, img.shape[1], 3), 25, dtype=np.uint8)
    scale = fit_scale(text, img.shape[1] - 20, base=0.7)
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
    x = max(10, (img.shape[1] - tw) // 2)
    cv2.putText(bar, text, (x, (height + th) // 2 + 2), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 2, cv2.LINE_AA)
    return np.vstack([img, bar])


def detect_hands(img):
    """Skin segmentation + convexity defects -> [(finger_count, gesture, emoji)]. Draws on img."""
    img_h, img_w = img.shape[:2]
    ycrcb = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
    mask = cv2.inRange(ycrcb, (0, 133, 77), (255, 173, 127))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)

    hands = []
    for cnt in contours:
        if len(hands) >= 2:
            break
        area = cv2.contourArea(cnt)
        if area < 0.01 * img_w * img_h or area > 0.90 * img_w * img_h:
            continue
        bx, by, bw, bh = cv2.boundingRect(cnt)

        finger_count = 1
        valleys = []
        hull_idx = cv2.convexHull(cnt, returnPoints=False)
        if hull_idx is not None and len(hull_idx) >= 3:
            defects = cv2.convexityDefects(cnt, hull_idx)
            if defects is not None:
                defects = defects[:, 0, :]
                max_depth = float(defects[:, 3].max()) / 256.0
                threshold = max(0.50 * max_depth, 0.05 * min(img_w, img_h))
                cands = sorted((d for d in defects if d[3] / 256.0 > threshold), key=lambda d: -d[3])
                min_gap = 0.06 * max(img_w, img_h)
                for d in cands:
                    pt = (int(cnt[d[2]][0][0]), int(cnt[d[2]][0][1]))
                    if pt[1] > by + 0.75 * bh:
                        continue
                    if all((pt[0] - v[0]) ** 2 + (pt[1] - v[1]) ** 2 >= min_gap**2 for v in valleys):
                        valleys.append(pt)
                finger_count = min(5, len(valleys) + 1)

        color = COLORS[len(hands) % len(COLORS)]
        cv2.drawContours(img, [cnt], -1, color, 3)
        if hull_idx is not None and len(hull_idx) >= 3:
            cv2.polylines(img, [cnt[hull_idx].reshape(-1, 2)], True, color, 2, cv2.LINE_AA)
        for v in valleys:
            cv2.circle(img, v, 8, (60, 60, 255), -1)
            cv2.circle(img, v, 8, (255, 255, 255), 2)

        gesture, emoji = GESTURES.get(finger_count, ("Hand", "🖐️"))
        hands.append({"fingers": finger_count, "gesture": gesture, "emoji": emoji})
        label_box(img, (bx, by - 8), f"HAND | ~{finger_count} FINGERS", color)
    return hands


def process(path):
    img = cv2.imread(str(path))
    if img is None:
        print(f"skip {path.name}: not a decodable image")
        return None
    img = resize(img)
    hands = detect_hands(img)
    summary = f"{len(hands)} HAND(S)" + (f" | {hands[0]['gesture'].upper()}" if hands else "")
    return add_info_bar(img, summary), hands


def main():
    if DATASET_DIR.is_file():
        files = [DATASET_DIR]
    elif DATASET_DIR.is_dir():
        files = sorted(p for p in DATASET_DIR.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)
    else:
        files = []
    files = files[:MAX_PHOTOS]
    if not files:
        raise SystemExit(f"No images found in '{DATASET_DIR}'. Put JPG/PNG files there.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    report, records = [], []
    for i, path in enumerate(files, 1):
        result = process(path)
        if result is None:
            continue
        img, hands = result
        cv2.imwrite(str(OUTPUT_DIR / f"{path.stem}_annotated.jpg"), img)
        lines = ["🖐️ Image analysis result", "─" * 18]
        for j, h in enumerate(hands, 1):
            lines.append(f"{h['emoji']} Hand {j}: {h['fingers']} finger(s) - {h['gesture']} (estimate)")
        if not hands:
            lines.append("🤷 No hand found!")
        report.append(f"=== {path.name} ({i}/{len(files)})\n" + "\n".join(lines) + "\n")
        records.append({"file": path.name, "hands": [{"fingers": h["fingers"], "gesture": h["gesture"]} for h in hands]})
        print(f"{i}/{len(files)} {path.name} -> {hands}")

    (OUTPUT_DIR / "report.txt").write_text("\n".join(report), encoding="utf-8")
    (OUTPUT_DIR / "results.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    print(f"Done - {len(records)} photo(s) saved to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
