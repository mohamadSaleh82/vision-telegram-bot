"""Hand detector (lightweight by default): OpenCV only.

If the optional heavy `mediapipe` extra is installed it is used
(21-landmark skeleton + exact pose names); otherwise a light OpenCV
fallback segments skin colour and counts fingers from convexity
defects of the hand contour.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import cv2
import numpy as np

from .gestures import analyze_hand

logger = logging.getLogger(__name__)

# MediaPipe HAND_CONNECTIONS (pairs of landmark indices forming the skeleton)
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),            # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),            # index
    (5, 9), (9, 10), (10, 11), (11, 12),       # middle
    (9, 13), (13, 14), (14, 15), (15, 16),     # ring
    (13, 17), (17, 18), (18, 19), (19, 20),    # pinky
    (0, 17),                                    # palm base
]
FINGERTIPS = [4, 8, 12, 16, 20]

# BGR colours (bright, readable on photos)
HAND_COLORS = [(255, 180, 0), (0, 220, 120), (200, 120, 255), (0, 200, 255)]
TIP_COLOR = (60, 60, 255)


@dataclass
class HandResult:
    handedness: str                       # "Left" / "Right" / "Unknown"
    gesture_en: str
    gesture_emoji: str
    pattern: list[bool] | None            # [thumb, index, middle, ring, pinky] or None (estimated)
    landmarks_px: list[tuple[int, int]]
    estimated_count: int | None = None    # used when pattern is None (OpenCV fallback)

    @property
    def finger_count(self) -> int:
        if self.pattern is not None:
            return sum(self.pattern)
        return self.estimated_count or 0


@dataclass
class AnalysisResult:
    image: np.ndarray                     # annotated BGR image
    hands: list[HandResult] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def prepare_image(image_bgr: np.ndarray, max_dim: int = 1600) -> np.ndarray:
    """Downscale very large photos so detection stays fast."""
    h, w = image_bgr.shape[:2]
    longest = max(h, w)
    if longest <= max_dim or longest == 0:
        return image_bgr
    scale = max_dim / longest
    return cv2.resize(
        image_bgr, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA
    )


def _fit_scale(text: str, max_width: int, base_scale: float = 0.55) -> float:
    """Shrink Hershey text scale until it fits max_width (min 0.3)."""
    scale = base_scale
    while scale > 0.3:
        (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
        if tw <= max_width:
            break
        scale -= 0.05
    return scale


def _label_box(img: np.ndarray, xy: tuple[int, int], text: str, color) -> None:
    x, y = xy
    scale = _fit_scale(text, img.shape[1] - 16)
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
    x = max(0, min(x, max(0, img.shape[1] - tw - 16)))
    y = max(th + 10, y)
    cv2.rectangle(img, (x, y - th - 10), (x + tw + 12, y + 4), color, -1)
    cv2.putText(img, text, (x + 6, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 2, cv2.LINE_AA)


def draw_hand(img: np.ndarray, landmarks_px: list[tuple[int, int]], label: str, color) -> None:
    for a, b in HAND_CONNECTIONS:
        cv2.line(img, landmarks_px[a], landmarks_px[b], color, 3, cv2.LINE_AA)
    for i, pt in enumerate(landmarks_px):
        if i in FINGERTIPS:
            cv2.circle(img, pt, 9, TIP_COLOR, -1)
            cv2.circle(img, pt, 9, (255, 255, 255), 2)
        else:
            cv2.circle(img, pt, 5, color, -1)
            cv2.circle(img, pt, 5, (255, 255, 255), 1)
    xs = [p[0] for p in landmarks_px]
    ys = [p[1] for p in landmarks_px]
    _label_box(img, (min(xs), min(ys) - 8), label, color)


def add_info_bar(img: np.ndarray, text: str, bar_height: int = 44) -> np.ndarray:
    """Append a dark summary bar at the bottom of the annotated image."""
    bar = np.zeros((bar_height, img.shape[1], 3), dtype=np.uint8)
    bar[:] = (25, 25, 25)
    scale = _fit_scale(text, img.shape[1] - 20, base_scale=0.7)
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
    x = max(10, (img.shape[1] - tw) // 2)
    y = (bar_height + th) // 2 + 2
    cv2.putText(bar, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 2, cv2.LINE_AA)
    return np.vstack([img, bar])


class VisionDetector:
    """Stateless per-call detector (safe to call from worker threads)."""

    def analyze(self, image_bgr: np.ndarray) -> AnalysisResult:
        img = prepare_image(image_bgr)
        annotated = img.copy()
        result = AnalysisResult(image=annotated)
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w = img.shape[:2]

        self._detect_hands(rgb, img, w, h, result)

        # OpenCV-fallback hands have no landmarks: they are already drawn
        # directly by _hands_opencv.
        for i, hand in enumerate(result.hands):
            if not hand.landmarks_px:
                continue
            label = (
                f"HAND {i + 1} | {hand.handedness} | {hand.finger_count} FINGERS"
                f" | {hand.gesture_en.upper()}"
            )
            draw_hand(result.image, hand.landmarks_px, label, HAND_COLORS[i % len(HAND_COLORS)])

        summary = (
            f"{len(result.hands)} HAND(S)"
            + (f" | {result.hands[0].gesture_en.upper()}" if result.hands else "")
        )
        result.image = add_info_bar(result.image, summary)
        return result

    # -- hands ---------------------------------------------------------
    def _detect_hands(self, rgb, bgr, w, h, result: AnalysisResult) -> None:
        try:
            import mediapipe as mp
        except ImportError:
            self._hands_opencv(bgr, result)  # lightweight default path
            return
        with mp.solutions.hands.Hands(
            static_image_mode=True, max_num_hands=4, min_detection_confidence=0.4
        ) as hands:
            out = hands.process(rgb)
        if not out.multi_hand_landmarks:
            return
        handedness = ["Unknown"] * len(out.multi_hand_landmarks)
        if out.multi_handedness:
            handedness = [c.classification[0].label for c in out.multi_handedness]
        for landmarks, label in zip(out.multi_hand_landmarks, handedness):
            pts = [(lm.x, lm.y, lm.z) for lm in landmarks.landmark]
            gesture = analyze_hand(pts)
            result.hands.append(
                HandResult(
                    handedness=label,
                    gesture_en=gesture.name_en,
                    gesture_emoji=gesture.emoji,
                    pattern=list(gesture.pattern),
                    landmarks_px=[(round(x * w), round(y * h)) for x, y, _ in pts],
                )
            )

    # -- hands, light OpenCV fallback (no MediaPipe) -------------------
    @staticmethod
    def _gesture_for_count(n: int) -> tuple[str, str]:
        return {
            5: ("Open Palm", "✋"),
            4: ("Hand · 4 fingers", "🖐️"),
            3: ("Hand · 3 fingers", "🖐️"),
            2: ("Hand · 2 fingers", "✌️"),
            1: ("Hand · 1 finger", "☝️"),
        }.get(n, ("Hand", "🖐️"))

    def _hands_opencv(self, bgr, result: AnalysisResult) -> None:
        """Skin-colour segmentation + convexity-defect finger counting.

        Light and dependency-free, but approximate: works best on a hand
        against a contrasting background with fingers spread apart.
        """
        img_h, img_w = bgr.shape[:2]
        ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
        mask = cv2.inRange(ycrcb, (0, 133, 77), (255, 173, 127))  # skin range
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contours = sorted(contours, key=cv2.contourArea, reverse=True)

        for cnt in contours:
            if len(result.hands) >= 2:
                break
            area = cv2.contourArea(cnt)
            if area < 0.01 * img_w * img_h or area > 0.90 * img_w * img_h:
                continue
            bx, by, bw0, bh0 = cv2.boundingRect(cnt)

            finger_count = 1
            valleys: list[tuple[int, int]] = []
            hull_idx = cv2.convexHull(cnt, returnPoints=False)
            if hull_idx is not None and len(hull_idx) >= 3:
                defects = cv2.convexityDefects(cnt, hull_idx)
                if defects is not None:
                    defects = defects[:, 0, :]
                    max_depth = float(defects[:, 3].max()) / 256.0
                    threshold = max(0.50 * max_depth, 0.05 * min(img_w, img_h))
                    cands = sorted(
                        (d for d in defects if d[3] / 256.0 > threshold),
                        key=lambda d: -d[3],
                    )
                    min_gap = 0.06 * max(img_w, img_h)
                    for d in cands:
                        pt = (int(cnt[d[2]][0][0]), int(cnt[d[2]][0][1]))
                        # skip wrist-side defects near the bottom of the blob
                        # (they are palm edges, not valleys between fingers)
                        if pt[1] > by + 0.75 * bh0:
                            continue
                        if all((pt[0] - v[0]) ** 2 + (pt[1] - v[1]) ** 2 >= min_gap**2 for v in valleys):
                            valleys.append(pt)
                    finger_count = min(5, len(valleys) + 1)

            color = HAND_COLORS[len(result.hands) % len(HAND_COLORS)]
            cv2.drawContours(result.image, [cnt], -1, color, 3)
            if hull_idx is not None and len(hull_idx) >= 3:
                hull_pts = cnt[hull_idx].reshape(-1, 2)
                cv2.polylines(result.image, [hull_pts], True, color, 2, cv2.LINE_AA)
            for v in valleys:
                cv2.circle(result.image, v, 8, TIP_COLOR, -1)
                cv2.circle(result.image, v, 8, (255, 255, 255), 2)

            en, emoji = self._gesture_for_count(finger_count)
            result.hands.append(
                HandResult(
                    handedness="Unknown",
                    gesture_en=en,
                    gesture_emoji=emoji,
                    pattern=None,
                    landmarks_px=[],
                    estimated_count=finger_count,
                )
            )
            _label_box(result.image, (bx, by - 8), f"HAND | ~{finger_count} FINGERS", color)

    # -- decoding helper ------------------------------------------------
    @staticmethod
    def decode(image_bytes: bytes) -> np.ndarray | None:
        arr = np.frombuffer(image_bytes, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        return img

    @staticmethod
    def encode_jpg(image_bgr: np.ndarray, quality: int = 88) -> bytes:
        ok, buf = cv2.imencode(".jpg", image_bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
        if not ok:
            raise RuntimeError("failed to encode annotated image")
        return buf.tobytes()
