"""
Synthetic two-survey dataset for demos and tests. EVERYTHING HERE IS SIMULATED.

A 4x4 grid of streets near central Kolkata (24 segments). A hidden ground truth is
sensed by simulated robots with noise (missed detections, false positives, wrong
positions, jittery accelerometer). Output is in the same JSON shape real robots should
send, so this file doubles as an example of the input format.

Planned story (segment ids in brackets):
  Survey 1 (2026-12-12) -> Survey 2 (2026-12-19)
  [H00] severe pothole is repaired
  [H20] new pothole appears
  [V11] alley gets a parked-vehicle obstruction -> ambulance access blocked
  [V03] arterial is resurfaced (rough + cracked -> smooth)
  [H10] street deteriorates
  [H31] open manhole appears
  [H01] has a speed breaker (must NOT be flagged as a pothole)
  [V10] has a hidden dip the camera cannot see (unexplained bump -> re-audit hint)
  [V22] last visited 2026-10-27 -> goes stale
  [H32] never visited -> unsurveyed
  [V02] only visit in survey 2 is at dusk -> rejected, keeps survey-1 rating
  [H11] one wet-weather pass rejected in survey 2, one valid pass kept
"""
from __future__ import annotations

import math
import random
from datetime import datetime, timedelta

from . import config as C
from .export import _haversine_m
from .schema import IST, SegmentMeta

SURVEY1 = datetime(2026, 12, 12, 9, 0, tzinfo=IST)
SURVEY2 = datetime(2026, 12, 19, 9, 0, tzinfo=IST)
OLD_VISIT = datetime(2026, 10, 27, 10, 0, tzinfo=IST)
AS_OF_1 = datetime(2026, 12, 12, 18, 0, tzinfo=IST)
AS_OF_2 = datetime(2026, 12, 19, 23, 0, tzinfo=IST)

LAT0, LON0 = 22.5726, 88.3639
DLAT, DLON = 0.0008, 0.00088          # ~90 m grid spacing

STALE_SEG, UNSURVEYED_SEG = "V22", "H32"
DUSK_ONLY_SEG, WET_SEG = "V02", "H11"


def _node(r, c):
    return (LON0 + c * DLON, LAT0 - r * DLAT)


def build_segments() -> list:
    segs = []

    def add(sid, a, b, road_class, name, width=None, surface="paved"):
        geom = [_node(*a), _node(*b)]
        length = _haversine_m(geom[0], geom[1])
        segs.append(SegmentMeta(sid, round(length, 1), road_class, width,
                                "measured" if width else "unknown", surface, name, "", geom))

    for r in range(4):
        for c in range(3):
            cls = "arterial" if r == 0 else "collector" if r == 2 else "local"
            add(f"H{r}{c}", (r, c), (r, c + 1), cls, f"{cls.title()} H{r}{c} (demo)")
    for r in range(3):
        for c in range(4):
            sid = f"V{r}{c}"
            if c == 3:
                add(sid, (r, c), (r + 1, c), "arterial", f"Arterial {sid} (demo)")
            elif c == 0:
                add(sid, (r, c), (r + 1, c), "collector", f"Collector {sid} (demo)")
            elif sid == "V11":
                add(sid, (r, c), (r + 1, c), "lane", "Alley V11 (demo)", width=3.0)
            elif sid == "V21":
                add(sid, (r, c), (r + 1, c), "lane", "Unpaved lane V21 (demo)", surface="gravel")
            else:
                add(sid, (r, c), (r + 1, c), "local", f"Local {sid} (demo)")
    return segs


def _base_truth(segs, rng):
    truth = {}
    for s in segs:
        rough = {"arterial": 0.8, "collector": 1.0, "local": 1.2, "lane": 1.6}.get(s.road_class, 1.2)
        t = {"roughness": rough * rng.uniform(0.7, 1.3), "potholes": [], "cracks": [],
             "speed_breakers": [], "hidden_dips": [], "manholes": [], "obstruction": None}
        if rng.random() < 0.35:
            t["potholes"].append({"pos": rng.uniform(10, s.length_m - 10), "diam": rng.choice([15, 25, 35])})
        if rng.random() < 0.3:
            t["cracks"].append({"pos": rng.uniform(5, 40), "extent": rng.uniform(4, 15), "type": "crack_linear"})
        truth[s.segment_id] = t
    return truth


def build_truths(segs, rng):
    t1 = _base_truth(segs, rng)
    # hand-placed story
    t1["H00"].update(roughness=1.3, potholes=[{"pos": 45.0, "diam": 60}])
    t1["H20"].update(potholes=[])
    t1["V11"].update(roughness=1.6, potholes=[], obstruction=None)
    t1["V03"].update(roughness=3.4, potholes=[], cracks=[{"pos": 10.0, "extent": 40.0, "type": "crack_alligator"}])
    t1["H10"].update(roughness=1.0, potholes=[], cracks=[])
    t1["H31"].update(potholes=[], manholes=[])
    t1["H01"].update(potholes=[], speed_breakers=[20.0])
    t1["V10"].update(potholes=[], hidden_dips=[55.0])

    t2 = {k: dict(v) for k, v in t1.items()}
    for k in t2:
        t2[k]["potholes"] = list(t1[k]["potholes"])
        t2[k]["cracks"] = list(t1[k]["cracks"])
    t2["H00"].update(potholes=[], roughness=1.0)                                        # repaired
    t2["H20"].update(potholes=[{"pos": 30.0, "diam": 45}])                              # new pothole
    t2["V11"].update(obstruction={"pos": 40.0, "blocked": 0.7})                         # parked vehicle
    t2["V03"].update(roughness=0.7, cracks=[])                                          # resurfaced
    t2["H10"].update(roughness=2.6, cracks=[{"pos": 20.0, "extent": 25.0, "type": "crack_alligator"}])
    t2["H31"].update(manholes=[50.0])                                                   # open manhole
    return t1, t2


# ---------------------------------------------------------------------------
# sensor simulation
# ---------------------------------------------------------------------------
def _simulate(rng, seg, truth, when, unit, tid, daylight=True, dry=True):
    speed = rng.uniform(1.2, 1.8)
    duration = seg.length_m / speed
    quality = rng.uniform(0.78, 0.98)
    coverage = rng.uniform(0.9, 1.0)

    def t_of(pos):
        pos = max(0.0, min(seg.length_m, pos + rng.gauss(0, 1.0)))
        return round(pos / seg.length_m * duration, 2)

    dets, impacts = [], []
    img = [0]

    def add_det(typ, pos, conf, **extra):
        img[0] += 1
        d = {"type": typ, "t": t_of(pos), "confidence": round(conf, 2),
             "image_ref": f"crops/{tid}_{img[0]}.jpg"}
        d.update(extra)
        dets.append(d)

    for p in truth["potholes"]:
        if rng.random() < 0.9:
            add_det("D40", p["pos"], rng.uniform(0.72, 0.97), est_diameter_cm=round(p["diam"] * rng.uniform(0.85, 1.15)))
        if rng.random() < 0.9:
            impacts.append({"t": t_of(p["pos"]), "peak": round(7 + p["diam"] / 10 + rng.uniform(-1, 1), 1)})
    for pos in truth["speed_breakers"]:
        if rng.random() < 0.9:
            add_det("speed_breaker", pos, rng.uniform(0.8, 0.97))
        impacts.append({"t": t_of(pos), "peak": round(rng.uniform(8, 10), 1)})
    for pos in truth["hidden_dips"]:
        impacts.append({"t": t_of(pos), "peak": round(rng.uniform(7.5, 9), 1)})
    for pos in truth["manholes"]:
        if rng.random() < 0.85:
            add_det("open_manhole", pos, rng.uniform(0.78, 0.95))
    ob = truth["obstruction"]
    if ob and rng.random() < 0.95:
        add_det("obstruction", ob["pos"], rng.uniform(0.82, 0.97),
                blocked_frac=round(max(0.0, min(1.0, ob["blocked"] + rng.uniform(-0.05, 0.05))), 2))
    for c in truth["cracks"]:
        if rng.random() < 0.9:
            add_det("D20" if c["type"] == "crack_alligator" else "D00", c["pos"],
                    rng.uniform(0.7, 0.95), extent_m=round(c["extent"] * rng.uniform(0.8, 1.2), 1))
    if rng.random() < 0.05:   # false positive pothole
        add_det("D40", rng.uniform(5, seg.length_m - 5), rng.uniform(0.4, 0.7), est_diameter_cm=15)
    if rng.random() < 0.05:   # spurious bump
        impacts.append({"t": t_of(rng.uniform(5, seg.length_m - 5)), "peak": 6.5})

    rms = truth["roughness"] * (speed / C.REFERENCE_SPEED_MPS) ** C.SPEED_EXPONENT * math.exp(rng.gauss(0, 0.1))
    return {
        "traversal_id": tid, "unit_id": unit, "segment_id": seg.segment_id,
        "start_time": when.isoformat(), "duration_s": round(duration, 1), "speed_mps": round(speed, 2),
        "conditions": {"daylight": daylight, "dry": dry},
        "video": {"frames_analyzed": int(duration * 5), "coverage_frac": round(coverage, 2),
                  "quality": round(quality, 2)},
        "detections": sorted(dets, key=lambda d: d["t"]),
        "accel": {"rms": round(rms, 3), "impacts": sorted(impacts, key=lambda i: i["t"])},
    }


def build_demo(seed: int = 7) -> dict:
    rng = random.Random(seed)
    segs = build_segments()
    by_id = {s.segment_id: s for s in segs}
    t1, t2 = build_truths(segs, rng)
    two_units_1 = {s.segment_id for s in segs if s.road_class == "arterial"} | {"H00", "V10"}
    two_units_2 = two_units_1 | {"H20", "V11", "H31", "H10"}

    trs, n = [], 0

    def run(sid, truth, base, label, count, **cond):
        nonlocal n
        for u in range(count):
            n += 1
            when = base + timedelta(minutes=rng.randint(0, 240))
            trs.append(_simulate(rng, by_id[sid], truth[sid], when, f"R{(n % 8) + 1}",
                                 f"{label}-{sid}-{u + 1}", **cond))

    for s in segs:
        sid = s.segment_id
        if sid == STALE_SEG:
            run(sid, t1, OLD_VISIT, "S0", 1)
            continue
        if sid == UNSURVEYED_SEG:
            continue
        run(sid, t1, SURVEY1, "S1", 2 if sid in two_units_1 else 1)
    for s in segs:
        sid = s.segment_id
        if sid in (STALE_SEG, UNSURVEYED_SEG):
            continue
        if sid == DUSK_ONLY_SEG:
            run(sid, t2, SURVEY2 + timedelta(hours=9), "S2", 1, daylight=False)
            continue
        if sid == WET_SEG:
            run(sid, t2, SURVEY2, "S2wet", 1, dry=False)
        run(sid, t2, SURVEY2, "S2", 2 if sid in two_units_2 else 1)
    return {"segments": segs, "traversals": trs, "truth_1": t1, "truth_2": t2,
            "as_of_1": AS_OF_1, "as_of_2": AS_OF_2}
