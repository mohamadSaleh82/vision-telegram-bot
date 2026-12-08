r"""Gesture + finger-counting logic (pure Python, no OpenCV/MediaPipe needed).

MediaPipe Hands gives 21 landmarks per hand:

    4  8 12 16 20      <- fingertips (thumb, index, middle, ring, pinky)
    |  |  |  |  |
    3  7 11 15 19
    |  |  |  |  |
    2  6 10 14 18
   /   |  |  |  |
  1    5  9 13 17      <- knuckles (MCP)
    \  |  |  |  /
     0                <- wrist
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Sequence

# Landmark indices
WRIST = 0
THUMB_TIP, THUMB_IP = 4, 3
FINGERS = {
    "thumb": (1, 2, 3, 4),      # cmc, mcp, ip, tip
    "index": (5, 6, 7, 8),      # mcp, pip, dip, tip
    "middle": (9, 10, 11, 12),
    "ring": (13, 14, 15, 16),
    "pinky": (17, 18, 19, 20),
}
FINGER_ORDER = ["thumb", "index", "middle", "ring", "pinky"]
FINGER_NAMES_EN = {
    "thumb": "Thumb",
    "index": "Index",
    "middle": "Middle",
    "ring": "Ring",
    "pinky": "Pinky",
}

# (thumb, index, middle, ring, pinky) -> (name, emoji)
_GESTURES: dict[tuple[bool, ...], tuple[str, str]] = {
    (True, True, True, True, True): ("Open Palm", "✋"),
    (False, False, False, False, False): ("Fist", "✊"),
    (False, True, False, False, False): ("Pointing", "☝️"),
    (False, True, True, False, False): ("Peace", "✌️"),
    (False, True, False, False, True): ("Rock On", "🤘"),
    (True, True, False, False, True): ("I Love You", "🤟"),
    (True, False, False, False, True): ("Hang Loose", "🤙"),
    (True, False, False, False, False): ("Thumbs Up", "👍"),
    (False, True, True, True, True): ("Four", "4️⃣"),
    (False, True, True, True, False): ("Three", "3️⃣"),
    (False, True, True, False, True): ("Custom", "🖐️"),
}


@dataclass(frozen=True)
class GestureResult:
    name_en: str
    emoji: str
    pattern: tuple[bool, bool, bool, bool, bool]

    @property
    def finger_count(self) -> int:
        return sum(self.pattern)


def _xy(point) -> tuple[float, float]:
    """Accept tuples/lists or objects with .x/.y (MediaPipe landmarks)."""
    if hasattr(point, "x") and hasattr(point, "y"):
        return float(point.x), float(point.y)
    return float(point[0]), float(point[1])


def _dist(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def count_fingers(landmarks: Sequence) -> list[bool]:
    """Return [thumb, index, middle, ring, pinky] extended flags.

    Rotation-invariant: a finger is extended when its tip is clearly
    farther from the wrist than its previous joint. This works for
    upside-down / sideways hands too, unlike a raw y-comparison.
    """
    if len(landmarks) != 21:
        raise ValueError(f"expected 21 hand landmarks, got {len(landmarks)}")
    pts = [_xy(p) for p in landmarks]
    wrist = pts[WRIST]

    extended: list[bool] = []
    # Thumb: tip must travel well beyond the IP joint (guards fist folds).
    extended.append(_dist(pts[THUMB_TIP], wrist) > _dist(pts[THUMB_IP], wrist) * 1.10)
    # Other fingers: tip beyond the PIP joint.
    for name in FINGER_ORDER[1:]:
        _, pip, _, tip = FINGERS[name]
        extended.append(_dist(pts[tip], wrist) > _dist(pts[pip], wrist) * 1.08)
    return extended


def classify_gesture(extended: Iterable[bool]) -> GestureResult:
    pattern = tuple(bool(x) for x in extended)
    if len(pattern) != 5:
        raise ValueError(f"expected 5 finger flags, got {len(pattern)}")
    name_en, emoji = _GESTURES.get(pattern, ("Custom Gesture", "🖐️"))
    return GestureResult(name_en=name_en, emoji=emoji, pattern=pattern)  # type: ignore[arg-type]


def analyze_hand(landmarks: Sequence) -> GestureResult:
    """Convenience: landmarks -> gesture + finger pattern."""
    return classify_gesture(count_fingers(landmarks))
