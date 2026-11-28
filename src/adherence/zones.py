"""The caregiver-marked medication zone: container touches and pours.

Until a real container detector exists, "the container was touched" means a
hand point (wrist, index, pinky or thumb) stayed inside the zone rectangle for
``touch_min_frames`` frames. A "pour" (syrup into a spoon or cup) means both
hands were at the zone and close together for ``pour_min_s``.

Zone coordinates are normalised image coordinates [x_min, y_min, x_max, y_max],
so the same zone works at any resolution. Mark it once per room on a frame
from the installed camera.
"""

from .events import ContainerTouch, Pour


class MedicationZone:
    def __init__(self, rect):
        if rect is None or len(rect) != 4:
            raise ValueError("zone rect must be [x_min, y_min, x_max, y_max]")
        x0, y0, x1, y1 = (float(v) for v in rect)
        if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
            raise ValueError(f"zone rect must be normalised and non-empty: {rect}")
        self.rect = (x0, y0, x1, y1)

    def contains(self, point):
        if point is None:
            return False
        x, y = point
        x0, y0, x1, y1 = self.rect
        return x0 <= x <= x1 and y0 <= y <= y1

    def to_pixels(self, frame_w, frame_h):
        x0, y0, x1, y1 = self.rect
        return int(x0 * frame_w), int(y0 * frame_h), int(x1 * frame_w), int(y1 * frame_h)


class ZoneTracker:
    """Feed FrameFeatures in time order; ``update`` returns new ContainerTouch / Pour events."""

    def __init__(self, zone, cfg):
        self.zone = zone
        self.cfg = cfg
        self._inside = {"left": 0, "right": 0}
        self._outside = {"left": 0, "right": 0}
        self._touching = {"left": False, "right": False}
        self._first_in = {"left": None, "right": None}
        self._pour_start = None
        self._pour_last = None

    def update(self, feats):
        z = self.cfg.zone
        out = []
        for side in ("left", "right"):
            inside = self.zone.contains(feats.hand_norm.get(side))
            if inside:
                if self._inside[side] == 0:
                    self._first_in[side] = feats.t
                self._inside[side] += 1
                self._outside[side] = 0
                if not self._touching[side] and self._inside[side] >= z.touch_min_frames:
                    self._touching[side] = True
                    out.append(ContainerTouch(t=self._first_in[side], hand=side, source="zone"))
            else:
                self._outside[side] += 1
                if self._outside[side] >= z.release_frames:
                    self._touching[side] = False
                    self._inside[side] = 0
        out.extend(self._update_pour(feats))
        return out

    def _update_pour(self, feats):
        z = self.cfg.zone
        both_in = all(self.zone.contains(feats.hand_norm.get(s)) for s in ("left", "right"))
        together = feats.hands_apart is not None and feats.hands_apart <= z.pour_hands_distance
        if both_in and together:
            if self._pour_start is None:
                self._pour_start = feats.t
            self._pour_last = feats.t
            return []
        return self._end_pour()

    def _end_pour(self):
        out = []
        if self._pour_start is not None and self._pour_last - self._pour_start >= self.cfg.zone.pour_min_s:
            out.append(Pour(t_start=self._pour_start, t_end=self._pour_last))
        self._pour_start = self._pour_last = None
        return out

    def flush(self):
        return self._end_pour()
