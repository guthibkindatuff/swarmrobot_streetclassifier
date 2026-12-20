"""
Input contract: what the robots send and what we know about each road segment.

Robot side (one record per pass over one segment) -> Traversal
Map side (one record per segment)                 -> SegmentMeta

Both have from_dict() so JSON can be loaded directly. See README.md for examples.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

from . import config as C

IST = timezone(timedelta(hours=5, minutes=30))


def parse_time(value) -> datetime:
    """ISO string or datetime -> timezone-aware datetime. Naive times are assumed IST."""
    if isinstance(value, datetime):
        dt = value
    else:
        dt = datetime.fromisoformat(str(value))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=IST)
    return dt


# ---------------------------------------------------------------------------
# Map side
# ---------------------------------------------------------------------------
@dataclass
class SegmentMeta:
    segment_id: str
    length_m: float
    road_class: str = "local"          # arterial | collector | local | lane | path
    width_m: float | None = None       # carriageway width; None -> default for class
    width_source: str = "unknown"      # osm | measured | default
    surface: str = "paved"             # paved | unpaved (or any OSM surface value)
    name: str = ""
    osm_highway: str = ""
    geometry: list = field(default_factory=list)   # [(lon, lat), ...]

    def __post_init__(self):
        if self.length_m <= 0:
            raise ValueError(f"segment {self.segment_id}: length_m must be > 0")
        if self.width_m is None:
            self.width_m = C.DEFAULT_WIDTH_M.get(self.road_class, 4.0)
            self.width_source = "default"
        self.geometry = [tuple(p) for p in self.geometry]

    @property
    def surface_class(self) -> str:
        return "unpaved" if self.surface.lower() in C.UNPAVED_SURFACES else "paved"

    @staticmethod
    def from_dict(d: dict) -> "SegmentMeta":
        return SegmentMeta(
            segment_id=str(d["segment_id"]),
            length_m=float(d["length_m"]),
            road_class=d.get("road_class", "local"),
            width_m=None if d.get("width_m") is None else float(d["width_m"]),
            width_source=d.get("width_source", "measured" if d.get("width_m") is not None else "unknown"),
            surface=d.get("surface", "paved") or "paved",
            name=d.get("name", "") or "",
            osm_highway=d.get("osm_highway", "") or "",
            geometry=d.get("geometry", []),
        )


# ---------------------------------------------------------------------------
# Robot side
# ---------------------------------------------------------------------------
@dataclass
class Detection:
    type: str                          # canonical type (see config.TYPE_ALIASES)
    t: float                           # seconds from start of the traversal
    confidence: float                  # detector confidence 0..1
    severity: int | None = None        # 1..3 if the unit already graded it
    area_frac: float | None = None     # bbox area / frame area
    est_diameter_cm: float | None = None
    blocked_frac: float | None = None  # obstruction: share of road width blocked
    extent_m: float | None = None      # cracks: length of road affected by this crack run
    image_ref: str = ""                # path/URL of the small crop sent to the server

    @staticmethod
    def from_dict(d: dict) -> "Detection":
        raw = str(d["type"])
        canon = C.TYPE_ALIASES.get(raw)
        if canon is None:
            raise ValueError(f"unknown detection type {raw!r}; add it to config.TYPE_ALIASES")
        conf = float(d.get("confidence", 0.5))
        if not 0.0 <= conf <= 1.0:
            raise ValueError(f"confidence out of range: {conf}")
        return Detection(
            type=canon,
            t=float(d.get("t", 0.0)),
            confidence=conf,
            severity=None if d.get("severity") is None else int(d["severity"]),
            area_frac=None if d.get("area_frac") is None else float(d["area_frac"]),
            est_diameter_cm=None if d.get("est_diameter_cm") is None else float(d["est_diameter_cm"]),
            blocked_frac=None if d.get("blocked_frac") is None else float(d["blocked_frac"]),
            extent_m=None if d.get("extent_m") is None else float(d["extent_m"]),
            image_ref=d.get("image_ref", "") or "",
        )


@dataclass
class AccelSummary:
    rms: float                         # dynamic vertical acceleration rms, m/s^2 (gravity removed)
    impacts: list = field(default_factory=list)    # [(t_seconds, peak_m_s2), ...]

    @staticmethod
    def from_dict(d: dict) -> "AccelSummary":
        if "az" in d:   # raw samples sent instead of a summary
            return summarize_accel(d["az"], float(d["sample_hz"]),
                                   float(d.get("t0", 0.0)))
        return AccelSummary(
            rms=float(d["rms"]),
            impacts=[(float(i["t"]), float(i["peak"])) for i in d.get("impacts", [])],
        )


def summarize_accel(az, sample_hz: float, t0: float = 0.0,
                    threshold: float | None = None, exclude=()) -> AccelSummary:
    """Raw vertical accelerometer samples (m/s^2, gravity included) -> summary.

    exclude: [(t_start, t_end), ...] windows (seconds) left out of the rms, e.g. around
    detected speed breakers, so a deliberate bump does not read as a rough road.
    Impacts are still reported; the classifier explains them away using the camera.
    """
    threshold = C.IMPACT_THRESHOLD if threshold is None else threshold
    n = len(az)
    if n == 0:
        return AccelSummary(rms=0.0, impacts=[])
    mean = sum(az) / n
    dyn = [a - mean for a in az]
    keep = [x for i, x in enumerate(dyn)
            if not any(a <= t0 + i / sample_hz <= b for a, b in exclude)]
    rms = math.sqrt(sum(x * x for x in keep) / len(keep)) if keep else 0.0
    impacts, last_t = [], -1e9
    for i, x in enumerate(dyn):
        if abs(x) >= threshold:
            t = t0 + i / sample_hz
            if t - last_t >= 0.5:               # one impact per half second
                impacts.append((t, abs(x)))
                last_t = t
            elif impacts and abs(x) > impacts[-1][1]:
                impacts[-1] = (impacts[-1][0], abs(x))
    return AccelSummary(rms=rms, impacts=impacts)


@dataclass
class Traversal:
    traversal_id: str
    unit_id: str
    segment_id: str
    start_time: datetime
    duration_s: float
    speed_mps: float
    daylight: bool = True
    dry: bool = True
    frames_analyzed: int = 0
    coverage_frac: float = 1.0         # share of segment with usable video
    quality: float = 1.0               # unit's own blur/exposure score 0..1
    detections: list = field(default_factory=list)
    accel: AccelSummary | None = None

    def pos_m(self, t: float, length_m: float) -> float:
        """Position along the segment of an event at time t (assumes steady speed)."""
        if self.duration_s <= 0:
            return 0.0
        return max(0.0, min(1.0, t / self.duration_s)) * length_m

    @staticmethod
    def from_dict(d: dict) -> "Traversal":
        cond = d.get("conditions", {})
        video = d.get("video", {})
        accel = d.get("accel")
        return Traversal(
            traversal_id=str(d["traversal_id"]),
            unit_id=str(d["unit_id"]),
            segment_id=str(d["segment_id"]),
            start_time=parse_time(d["start_time"]),
            duration_s=float(d["duration_s"]),
            speed_mps=float(d["speed_mps"]),
            daylight=bool(cond.get("daylight", True)),
            dry=bool(cond.get("dry", True)),
            frames_analyzed=int(video.get("frames_analyzed", 0)),
            coverage_frac=float(video.get("coverage_frac", 1.0)),
            quality=float(video.get("quality", 1.0)),
            detections=[Detection.from_dict(x) for x in d.get("detections", [])],
            accel=AccelSummary.from_dict(accel) if accel else None,
        )

    def rejection_reason(self) -> str | None:
        """Why this pass cannot be used for rating (None if usable)."""
        if C.REJECT_IF_NOT_DAYLIGHT and not self.daylight:
            return "not daylight"
        if C.REJECT_IF_NOT_DRY and not self.dry:
            return "not dry"
        if self.quality < C.MIN_VIDEO_QUALITY:
            return f"video quality {self.quality:.2f} below {C.MIN_VIDEO_QUALITY}"
        if self.coverage_frac < C.MIN_COVERAGE_FRAC:
            return f"video coverage {self.coverage_frac:.2f} below {C.MIN_COVERAGE_FRAC}"
        return None
