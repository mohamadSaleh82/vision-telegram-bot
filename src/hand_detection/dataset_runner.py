"""Dataset mode: read hand photos from a dataset folder, process each one, and
save the annotated results (images + report.txt + results.json) to OUTPUT_DIR.
Then exit.

Run it (locally or from GitHub Actions):
    PYTHONPATH=src python -m hand_detection.dataset_runner

Env: DATASET_DIR (default: dataset), OUTPUT_DIR (default: output),
MAX_DATASET_PHOTOS (default: 30), MAX_IMAGE_DIM (default: 1600),
LOG_LEVEL (default: INFO).
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
from pathlib import Path

from .config import Settings
from .detector import AnalysisResult, VisionDetector
from .gestures import FINGER_NAMES_EN, FINGER_ORDER

logger = logging.getLogger(__name__)

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def list_dataset_images(dataset_dir: str | Path, limit: int | None = None) -> list[Path]:
    """Image files in the dataset dir (or the single file), sorted, capped."""
    path = Path(dataset_dir)
    if path.is_file():
        files = [path] if path.suffix.lower() in IMAGE_SUFFIXES else []
    elif path.is_dir():
        files = sorted(
            p for p in path.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
        )
    else:
        files = []
    if limit and limit > 0:
        files = files[:limit]
    return files


def build_caption(result: AnalysisResult) -> str:
    """English text summary of one analyzed photo (used in report.txt)."""
    lines = ["🖐️ Image analysis result", "─" * 18]
    if result.hands:
        for i, hand in enumerate(result.hands, 1):
            side = hand.handedness if hand.handedness.lower().startswith(("l", "r")) else "Unknown"
            head = (
                f"{hand.gesture_emoji} Hand {i} ({side}): {hand.finger_count} finger(s) "
                f"— {hand.gesture_en}"
            )
            if hand.pattern is not None:
                fingers = ", ".join(
                    f"{FINGER_NAMES_EN[name]} {'[up]' if on else '[-]'}"
                    for name, on in zip(FINGER_ORDER, hand.pattern)
                )
                lines.append(f"{head}\n{fingers}")
            else:  # light OpenCV estimate: we only know the count, not which fingers
                lines.append(f"{head} (OpenCV estimate)")
    if not result.hands:
        lines.append(
            "🤷 No hand found!\n"
            "💡 Tip: good lighting, and keep the hand facing the camera, in focus."
        )
    lines += result.warnings
    return "\n".join(lines)


def _plain(caption_html: str) -> str:
    return re.sub(r"<[^>]+>", "", caption_html)


async def _process_all(detector: VisionDetector, files, out_dir: Path) -> int:
    saved = 0
    report: list[str] = []
    records: list[dict] = []
    for i, path in enumerate(files, 1):
        img = detector.decode(path.read_bytes())
        if img is None:
            logger.warning("skip %s: not a decodable image", path.name)
            continue
        result = await asyncio.to_thread(detector.analyze, img)
        jpg = await asyncio.to_thread(detector.encode_jpg, result.image)
        out_path = out_dir / f"{path.stem}_annotated.jpg"
        out_path.write_bytes(jpg)
        saved += 1
        caption = build_caption(result)
        report.append(f"=== {path.name} ({i}/{len(files)})\n{_plain(caption)}\n")
        records.append(
            {
                "file": path.name,
                "hands": [
                    {
                        "handedness": h.handedness,
                        "fingers": h.finger_count,
                        "gesture": h.gesture_en,
                        "pattern": h.pattern,
                    }
                    for h in result.hands
                ],
            }
        )
        logger.info("saved %s -> %s (%s/%s)", path.name, out_path, i, len(files))
    (out_dir / "report.txt").write_text("\n".join(report), encoding="utf-8")
    (out_dir / "results.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    return saved


async def process_dataset(
    settings: Settings, detector: VisionDetector | None = None
) -> int:
    """Process the dataset and save outputs to settings.output_dir.

    Returns the number of photos saved.
    """
    files = list_dataset_images(settings.dataset_dir, settings.max_dataset_photos)
    if not files:
        raise RuntimeError(
            f"No images found in dataset dir '{settings.dataset_dir}'. "
            "Put JPG/PNG files there (or set DATASET_DIR)."
        )
    detector = detector or VisionDetector()
    out_dir = Path(settings.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    return await _process_all(detector, files, out_dir)


async def _amain() -> int:
    settings = Settings.from_env()
    logging.basicConfig(
        level=getattr(logging, settings.log_level, logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    logger.info(
        "dataset mode: dir=%s output=%s limit=%s",
        settings.dataset_dir, settings.output_dir, settings.max_dataset_photos,
    )
    saved = await process_dataset(settings)
    logger.info("done — %s photo(s) saved to %s", saved, settings.output_dir)
    return saved


def main() -> None:
    asyncio.run(_amain())


if __name__ == "__main__":
    main()
