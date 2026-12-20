"""
The classifier: robot traversals in, per-segment condition records out.

Pipeline for one segment:
  1. split passes into valid / rejected (daylight, dry, video quality, coverage)
  2. fuse camera detections across passes into physical hazards (cluster, confirm,
     corroborate with the accelerometer, track repairs)
  3. aggregate roughness and cracking with recency weighting
  4. score each road-user group, convert to 1-5 stars (5 = best, as in iRAP)
  5. ambulance access, confidence, alert level, repair priority, re-audit hints

Everything is recomputed from the raw passes for a given `as_of` time, so snapshots at
different dates are consistent and survey-to-survey diffs are trivial.

This is a surface-condition and hazard rating from robot sensors. It is "iRAP-style"
(attribute coding, 1-5 stars with 5 best, per road-user group) but it is NOT an iRAP
star rating, which needs accredited coding and iRAP's own risk model.
"""
from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from typing import Iterable

from . import config as C
from .schema import IST, SegmentMeta, Traversal, Detection, parse_time

DISCLAIMER = ("Surface-condition and hazard rating from robot sensors. Not a certified "
              "road-safety or iRAP star rating.")


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------
def _clip(x, lo=0.0, hi=1.0):
    return max(lo, min(hi, x))


def _days(a: datetime, b: datetime) -> float:
    return (a - b).total_seconds() / 86400.0


def _band(value, bands):
    for upper, label in bands:
        if value < upper:
            return label
    return bands[-1][1]


def stars_from_damage(damage: float) -> int:
    return _band(damage, C.STAR_BANDS)


def severity_of(det: Detection) -> int:
    if det.severity is not None:
        return int(_clip(det.severity, 1, 3))
    if det.type == "pothole":
        if det.est_diameter_cm is not None:
            return _band(det.est_diameter_cm, C.POTHOLE_SEVERITY_BY_DIAMETER)
        if det.area_frac is not None:
            return _band(det.area_frac, C.POTHOLE_SEVERITY_BY_AREA_FRAC)
        return 2
    if det.type == "open_manhole":
        return 3
    if det.type == "crack_linear":
        return 1
    return 2


def _freshness(age_days: float) -> float:
    if age_days <= 7:
        return 1.0
    if age_days <= C.STALE_DAYS:
        return 1.0 - 0.5 * (age_days - 7) / (C.STALE_DAYS - 7)
    return 0.3


# ---------------------------------------------------------------------------
# hazards: camera detections fused across passes
# ---------------------------------------------------------------------------
@dataclass
class Observation:
    traversal_id: str
    unit_id: str
    time: datetime
    pos_m: float
    confidence: float
    quality: float
    severity: int
    blocked_frac: float | None
    image_ref: str
    corroborated: bool


@dataclass
class Hazard:
    hazard_id: str
    segment_id: str
    type: str
    pos_m: float
    severity: int
    status: str            # unconfirmed | active | likely_repaired | resolved | dismissed
    confidence: float
    observations: list
    misses: int = 0
    blocked_frac: float | None = None

    @property
    def weight(self) -> float:
        return {"active": 1.0, "likely_repaired": C.LIKELY_REPAIRED_WEIGHT}.get(self.status, 0.0)

    @property
    def n_observations(self) -> int:
        return len({o.traversal_id for o in self.observations})

    def to_dict(self) -> dict:
        refs, seen = [], set()
        for o in sorted(self.observations, key=lambda o: -o.confidence):
            if o.image_ref and o.image_ref not in seen:
                refs.append(o.image_ref)
                seen.add(o.image_ref)
        return {
            "hazard_id": self.hazard_id,
            "segment_id": self.segment_id,
            "type": self.type,
            "pos_m": round(self.pos_m, 1),
            "severity": self.severity,
            "status": self.status,
            "confidence": round(self.confidence, 2),
            "n_observations": self.n_observations,
            "accel_corroborated": any(o.corroborated for o in self.observations),
            "misses_since_last_seen": self.misses,
            "blocked_frac": self.blocked_frac,
            "first_seen": min(o.time for o in self.observations).isoformat(),
            "last_seen": max(o.time for o in self.observations).isoformat(),
            "image_refs": refs[:3],
        }


def _impact_positions(tr: Traversal, meta: SegmentMeta):
    if not tr.accel:
        return []
    return [(tr.pos_m(t, meta.length_m), peak) for t, peak in tr.accel.impacts]


def _breaker_positions(tr: Traversal, meta: SegmentMeta):
    return [tr.pos_m(d.t, meta.length_m) for d in tr.detections if d.type == "speed_breaker"]


def _near(p, positions, window):
    return any(abs(p - q) <= window for q in positions)


def build_hazards(meta: SegmentMeta, trs: list) -> list:
    """trs: valid traversals of one segment, sorted oldest -> newest."""
    clusters = []
    for tr in trs:
        impacts = [p for p, _ in _impact_positions(tr, meta)]
        breakers = _breaker_positions(tr, meta)
        for d in tr.detections:
            if d.type not in C.POINT_HAZARD_TYPES:
                continue
            pos = tr.pos_m(d.t, meta.length_m)
            corroborated = (d.type in C.ACCEL_SIGNATURE_TYPES
                            and _near(pos, impacts, C.CORROBORATION_WINDOW_M)
                            and not _near(pos, breakers, C.SPEED_BREAKER_WINDOW_M))
            obs = Observation(tr.traversal_id, tr.unit_id, tr.start_time, pos, d.confidence,
                              tr.quality, severity_of(d), d.blocked_frac, d.image_ref, corroborated)
            best = None
            for c in clusters:
                if c["type"] == d.type and abs(c["pos"] - pos) <= C.HAZARD_CLUSTER_RADIUS_M:
                    if best is None or abs(c["pos"] - pos) < abs(best["pos"] - pos):
                        best = c
            if best is None:
                clusters.append({"type": d.type, "pos": pos, "obs": [obs]})
            else:
                best["obs"].append(obs)
                best["pos"] = sum(o.pos_m for o in best["obs"]) / len(best["obs"])

    hazards = []
    for c in sorted(clusters, key=lambda c: c["pos"]):
        obs = c["obs"]
        first = obs[0]
        tot = sum(o.confidence for o in obs)
        if tot > 0:
            sev = round(sum(o.confidence * o.severity for o in obs) / tot)
        else:
            sev = round(sum(o.severity for o in obs) / len(obs))
        sev = int(_clip(sev, 1, 3))

        remainder = 1.0
        for o in obs:
            remainder *= 1.0 - _clip(o.confidence * o.quality)
        conf = 1.0 - remainder
        corroborated = any(o.corroborated for o in obs)
        if corroborated:
            conf = 1.0 - (1.0 - conf) * 0.5
        conf = min(conf, 0.99)

        n_obs = len({o.traversal_id for o in obs})
        max_conf = max(o.confidence for o in obs)

        # misses: later passes that looked properly and did not see it.
        # For potholes the accelerometer has a vote: if the road still bumps at that spot,
        # a camera miss is not evidence of repair. Camera AND accelerometer quiet on a
        # hazard that earlier bumped counts double.
        last_seen = max(o.time for o in obs)
        misses = 0
        for tr in trs:
            if tr.start_time <= last_seen:
                continue
            if tr.coverage_frac < C.MIN_COVERAGE_FOR_MISS or tr.quality < C.MIN_QUALITY_FOR_MISS:
                continue
            if c["type"] in C.ACCEL_SIGNATURE_TYPES and tr.accel is not None:
                bumps = _near(c["pos"], [p for p, _ in _impact_positions(tr, meta)],
                              C.CORROBORATION_WINDOW_M)
                if bumps:
                    continue                      # still bumpy: camera probably missed it
                misses += 2 if corroborated else 1
            else:
                misses += 1

        confirm_bar = C.CONFIRM_CONFIDENCE_BY_TYPE.get(c["type"], C.HIGH_CONFIDENCE)
        confirmed = (n_obs >= C.CONFIRM_PASSES
                     or max_conf >= confirm_bar
                     or any(o.corroborated and o.confidence >= C.CORROBORATED_MIN_CONF for o in obs))
        downgrade_at = C.DOWNGRADE_MISSES_BY_TYPE.get(c["type"], 1)
        resolved_at = C.RESOLVED_MISSES_BY_TYPE.get(c["type"], C.RESOLVED_MISSES)

        if not confirmed:
            status = "dismissed" if misses >= C.DISMISS_MISSES else "unconfirmed"
        elif misses < downgrade_at:
            status = "active"
        elif misses < resolved_at:
            status = "likely_repaired"
        else:
            status = "resolved"

        blocked = None
        if c["type"] == "obstruction":
            latest = max(obs, key=lambda o: o.time)
            blocked = latest.blocked_frac if latest.blocked_frac is not None else 0.5

        hazards.append(Hazard(
            hazard_id=f"{meta.segment_id}/{c['type']}/{first.traversal_id}/{round(first.pos_m)}m",
            segment_id=meta.segment_id, type=c["type"], pos_m=c["pos"], severity=sev,
            status=status, confidence=conf, observations=obs, misses=misses, blocked_frac=blocked))
    return hazards


# ---------------------------------------------------------------------------
# aggregation of continuous measurements
# ---------------------------------------------------------------------------
def _roughness_norm(tr: Traversal) -> float | None:
    if tr.accel is None:
        return None
    speed = max(tr.speed_mps, 0.3)
    cal = C.UNIT_CALIBRATION.get(tr.unit_id, 1.0)
    return tr.accel.rms * cal * (C.REFERENCE_SPEED_MPS / speed) ** C.SPEED_EXPONENT


def _crack_cover(tr: Traversal, meta: SegmentMeta) -> float:
    total = 0.0
    for d in tr.detections:
        if d.type in C.CRACK_TYPES and d.confidence >= C.MIN_DET_CONF:
            extent = d.extent_m if d.extent_m is not None else C.CRACK_DEFAULT_EXTENT_M
            total += C.CRACK_TYPE_WEIGHT[d.type] * extent * d.confidence
    return _clip(total / meta.length_m)


def _weighted_mean(pairs):
    """pairs: [(value, weight)] -> weighted mean or None."""
    w = sum(wt for _, wt in pairs)
    if w <= 0:
        return None
    return sum(v * wt for v, wt in pairs) / w


def _unexplained_impacts(tr: Traversal, meta: SegmentMeta) -> int:
    camera = [tr.pos_m(d.t, meta.length_m) for d in tr.detections if d.type in C.POINT_HAZARD_TYPES]
    breakers = _breaker_positions(tr, meta)
    n = 0
    for p, _ in _impact_positions(tr, meta):
        if not _near(p, camera, C.CORROBORATION_WINDOW_M) and not _near(p, breakers, C.SPEED_BREAKER_WINDOW_M):
            n += 1
    return n


# ---------------------------------------------------------------------------
# rating per road-user group
# ---------------------------------------------------------------------------
def _rate_group(group: str, meta: SegmentMeta, comp: dict, hazards: list) -> dict:
    impact = C.GROUP_MAX_IMPACT[group if group in C.GROUP_MAX_IMPACT else "car"]
    reasons = []

    scores = {}
    if comp["roughness_score"] is not None:
        scores["roughness"] = comp["roughness_score"]
    k = C.POTHOLE_TOLERANCE[group]
    scores["pothole"] = 1.0 - math.exp(-comp["pothole_load"] / k)
    scores["crack"] = _clip(comp["crack_cover"] / C.CRACK_COVER_MAX)

    ok = 1.0
    for name, sc in scores.items():
        ok *= 1.0 - impact[name] * sc
    base = 100.0 * (1.0 - ok)

    live = [h for h in hazards if h.weight > 0]
    potholes = [h for h in live if h.type == "pothole"]
    floor = 0.0
    for h in potholes:
        if h.severity == 3:
            floor = max(floor, C.SEVERE_POTHOLE_FLOOR[group] * h.weight)
    damage = max(base, floor)
    surface_damage = damage          # before hazard penalties: surface condition only

    penalty = 0.0
    for h in live:
        if h.type in ("footpath_missing", "footpath_blocked") and meta.road_class not in C.FOOTPATH_EXPECTED_CLASSES:
            continue
        p = C.HAZARD_PENALTY.get(h.type, {}).get(group, 0.0) * h.weight
        if h.type == "obstruction":
            p *= (h.blocked_frac if h.blocked_frac is not None else 0.5)
        if p > 0:
            penalty += p
            reasons.append(_hazard_reason(h))
    damage = _clip(damage + penalty, 0.0, 100.0)

    if "roughness" in scores and scores["roughness"] >= 0.25:
        band = C.ROUGHNESS_BANDS[meta.surface_class]
        word = "very rough" if scores["roughness"] >= 0.6 else "rough"
        reasons.insert(0, f"surface {word} (roughness {comp['roughness_index']:.1f}; "
                          f"poor above {band['poor_min']:.1f})")
    if potholes:
        sev3 = sum(1 for h in potholes if h.severity == 3)
        txt = f"{len(potholes)} pothole{'s' if len(potholes) != 1 else ''}"
        if sev3:
            txt += f" ({sev3} severe)"
        if any(h.status == "likely_repaired" for h in potholes):
            txt += ", some pending repair check"
        reasons.append(txt + f" in {meta.length_m:.0f} m")
        if floor > base:
            reasons.append("a severe pothole sets a minimum damage level for this group")
    if scores["crack"] >= 0.25:
        reasons.append(f"cracking over about {comp['crack_cover'] * 100:.0f}% of length (weighted)")
    return {"stars": stars_from_damage(damage), "damage_index": round(damage, 1),
            "surface_damage_index": round(surface_damage, 1), "reasons": reasons}


def _hazard_reason(h: Hazard) -> str:
    names = {"open_manhole": "open manhole", "waterlogging": "standing water", "debris": "debris",
             "footpath_missing": "no footpath", "footpath_blocked": "footpath blocked",
             "obstruction": "obstruction"}
    s = names.get(h.type, h.type)
    if h.type == "obstruction" and h.blocked_frac is not None:
        s += f" blocking {h.blocked_frac * 100:.0f}% of width"
    if h.status == "likely_repaired":
        s += " (pending repair check)"
    return s


def _ambulance(meta: SegmentMeta, hazards: list, rating: dict, status: str) -> dict:
    live = [h for h in hazards if h.weight > 0]
    blocked_frac = 0.0
    for h in live:
        if h.type == "obstruction":
            blocked_frac = max(blocked_frac, (h.blocked_frac or 0.5) * h.weight)
    clear = meta.width_m * (1.0 - _clip(blocked_frac))
    reasons = []
    access = "accessible"
    if clear < C.AMBULANCE_BLOCKED_BELOW_M:
        access = "blocked"
        reasons.append(f"clear width about {clear:.1f} m, below {C.AMBULANCE_BLOCKED_BELOW_M} m")
    elif clear < C.AMBULANCE_RESTRICTED_BELOW_M:
        access = "restricted"
        reasons.append(f"clear width about {clear:.1f} m, below {C.AMBULANCE_RESTRICTED_BELOW_M} m")
    if access != "blocked":
        if rating["stars"] <= C.AMBULANCE_POOR_STARS:
            access = "restricted"
            reasons.append("surface too damaged for fast, smooth passage")
        for h in live:
            if h.type == "open_manhole":
                access = "restricted"
                reasons.append("open manhole")
            elif h.type == "waterlogging":
                access = "restricted"
                reasons.append("standing water")
    if blocked_frac > 0:
        reasons.append("obstruction reduces usable width")
    certainty = "high"
    if meta.width_source == "default":
        certainty = "low"
        reasons.append("width is a default for this road class, not measured")
    if status == "not_recently_audited":
        certainty = "low"
        reasons.append("data older than %d days" % C.STALE_DAYS)
    return {"access": access, "clear_width_m": round(clear, 1), "certainty": certainty,
            "reasons": reasons}


# ---------------------------------------------------------------------------
# one segment
# ---------------------------------------------------------------------------
def _empty_assessment(meta: SegmentMeta, as_of: datetime, rejected: list) -> dict:
    return {
        "segment_id": meta.segment_id, "name": meta.name, "road_class": meta.road_class,
        "length_m": meta.length_m, "width_m": meta.width_m, "width_source": meta.width_source,
        "surface": meta.surface_class, "as_of": as_of.isoformat(), "status": "unsurveyed",
        "last_survey": None, "days_since_survey": None, "n_valid_passes": 0,
        "rejected": rejected, "components": None, "ratings": None, "condition": None,
        "general_stars": None,
        "ambulance": {"access": "unknown", "clear_width_m": None, "certainty": "none",
                      "reasons": ["no valid survey yet"]},
        "hazards": [], "confidence": 0.0,
        "alert": {"level": "none", "reasons": []}, "priority_score": 0.0,
        "reaudit": {"score": 1.0, "reasons": ["never surveyed"]},
        "disclaimer": DISCLAIMER,
    }


def assess_segment(meta: SegmentMeta, traversals: Iterable[Traversal], as_of: datetime) -> dict:
    usable, rejected = [], []
    for tr in sorted(traversals, key=lambda t: t.start_time):
        if tr.start_time > as_of:
            continue
        why = tr.rejection_reason()
        if why:
            rejected.append({"traversal_id": tr.traversal_id, "time": tr.start_time.isoformat(),
                             "reason": why})
        else:
            usable.append(tr)
    if not usable:
        return _empty_assessment(meta, as_of, rejected)

    newest = usable[-1]
    age = _days(as_of, newest.start_time)
    status = "current" if age <= C.STALE_DAYS else "not_recently_audited"
    recent = [t for t in usable if _days(as_of, t.start_time) <= C.STALE_DAYS] or [newest]

    # ---- hazards
    hazards = build_hazards(meta, usable)

    # ---- continuous components (weights measured back from the newest valid pass)
    def w_of(tr):
        return (0.5 ** (_days(newest.start_time, tr.start_time) / C.HALF_LIFE_DAYS)
                * tr.quality * tr.coverage_frac)

    rough_pairs = [(r, w_of(t)) for t in usable if (r := _roughness_norm(t)) is not None]
    rough = _weighted_mean(rough_pairs)
    crack = _weighted_mean([(_crack_cover(t, meta), w_of(t)) for t in usable]) or 0.0
    if rough is not None:
        band = C.ROUGHNESS_BANDS[meta.surface_class]
        rough_score = _clip((rough - band["good_max"]) / (band["poor_min"] - band["good_max"]))
    else:
        rough_score = None
    load = sum(h.weight * C.SEVERITY_WEIGHT[h.severity] for h in hazards if h.type == "pothole")
    load /= max(meta.length_m, C.POTHOLE_MIN_LENGTH_M) / 100.0
    comp = {"roughness_index": None if rough is None else round(rough, 2),
            "roughness_score": None if rough_score is None else round(rough_score, 3),
            "pothole_load": round(load, 2), "crack_cover": round(crack, 3)}

    # ---- ratings
    ratings = {g: _rate_group(g, meta, comp, hazards) for g in C.GROUPS}
    amb_rating = _rate_group("ambulance", meta, comp, hazards)
    # "condition" is surface only (potholes, roughness, cracks); obstructions etc. are not surface
    general_damage = max(ratings["car"]["surface_damage_index"], ratings["two_wheeler"]["surface_damage_index"])
    general_stars = stars_from_damage(general_damage)
    ambulance = _ambulance(meta, hazards, amb_rating, status)

    # ---- confidence
    n_recent = len(recent)
    passes_f = 1.0 - 0.5 ** n_recent
    cov = sum(t.coverage_frac for t in recent) / n_recent
    qual = sum(t.quality for t in recent) / n_recent
    pot = [h for h in hazards if h.type in C.ACCEL_SIGNATURE_TYPES and h.status in ("active", "likely_repaired")]
    if pot:
        corr = sum(1 for h in pot if any(o.corroborated for o in h.observations)) / len(pot)
        agree = 0.8 + 0.2 * corr
    else:
        agree = 1.0
    sensor_f = 1.0 if rough is not None else 0.85
    fresh = _freshness(age)
    confidence = _clip(passes_f * cov * qual * agree * sensor_f * fresh)

    # ---- alert + priority
    vuln = {g: ratings[g] for g in C.ALERT_GROUPS}
    worst_g = min(vuln, key=lambda g: vuln[g]["stars"])
    worst_stars = vuln[worst_g]["stars"]
    worst_damage = max(v["damage_index"] for v in vuln.values())
    critical = any(h.status == "active" and (h.type == "open_manhole"
                   or (h.type == "pothole" and h.severity == 3
                       and (h.n_observations >= 2 or any(o.corroborated for o in h.observations))))
                   for h in hazards)
    alert_reasons = []
    level = "none"
    if status == "current":
        if worst_stars <= C.ALERT_MAX_STARS and (n_recent >= C.ALERT_MIN_PASSES or critical):
            level = "immediate"
            alert_reasons.append(f"{worst_stars} star(s) for {worst_g.replace('_', ' ')}s, "
                                 f"confirmed by {n_recent} pass(es)" if n_recent >= C.ALERT_MIN_PASSES
                                 else f"{worst_stars} star(s) for {worst_g.replace('_', ' ')}s with a critical hazard")
        if ambulance["access"] == "blocked":
            level = "immediate"
            alert_reasons.append("ambulance access blocked")
        if level == "none" and (worst_stars <= 3 or any(h.status == "active" for h in hazards)):
            level = "weekly"
            alert_reasons.append("damage worth scheduling for repair")
    base = worst_damage
    if ambulance["access"] == "blocked":
        base = max(base, 80.0)
    priority = base * C.ROAD_CLASS_EXPOSURE.get(meta.road_class, 1.0) * (0.5 + 0.5 * confidence)

    # ---- re-audit hints for the routing side
    unconfirmed = sum(1 for h in hazards if h.status == "unconfirmed")
    pending = sum(1 for h in hazards if h.status == "likely_repaired")
    unexplained = _unexplained_impacts(newest, meta)
    r_reasons, r_score = [], 0.0
    if status == "not_recently_audited":
        r_score = max(r_score, 0.8)
        r_reasons.append(f"last valid pass {age:.0f} days ago")
    if pending:
        r_score = max(r_score, 0.75)
        r_reasons.append(f"{pending} repair(s) awaiting verification")
    if unconfirmed:
        crit_unconf = any(h.status == "unconfirmed" and h.type in C.CRITICAL_TYPES for h in hazards)
        r_score = max(r_score, 0.9 if crit_unconf else 0.7)
        r_reasons.append(f"{unconfirmed} unconfirmed hazard(s) need a second look"
                         + (" (includes a safety-critical type)" if crit_unconf else ""))
    if unexplained:
        r_score = max(r_score, 0.6)
        r_reasons.append(f"{unexplained} unexplained bump(s) in latest pass")
    if confidence < 0.5:
        r_score = max(r_score, 0.5)
        r_reasons.append(f"low confidence ({confidence:.2f})")
    if not r_reasons:
        r_score = round(min(0.3, age / C.STALE_DAYS * 0.3), 2)

    return {
        "segment_id": meta.segment_id, "name": meta.name, "road_class": meta.road_class,
        "length_m": meta.length_m, "width_m": meta.width_m, "width_source": meta.width_source,
        "surface": meta.surface_class, "as_of": as_of.isoformat(), "status": status,
        "last_survey": newest.start_time.isoformat(), "days_since_survey": round(age, 1),
        "n_valid_passes": n_recent, "rejected": rejected,
        "components": comp, "ratings": ratings,
        "condition": C.CONDITION_FROM_STARS[general_stars], "general_stars": general_stars,
        "ambulance": ambulance,
        "hazards": [h.to_dict() for h in hazards if h.status != "dismissed"],
        "confidence": round(confidence, 2),
        "confidence_factors": {"passes": round(passes_f, 2), "coverage": round(cov, 2),
                               "video_quality": round(qual, 2), "sensor_agreement": round(agree, 2),
                               "accelerometer_present": rough is not None, "freshness": round(fresh, 2)},
        "alert": {"level": level, "reasons": alert_reasons},
        "priority_score": round(priority, 1),
        "reaudit": {"score": round(r_score, 2), "reasons": r_reasons,
                    "unconfirmed_hazards": unconfirmed, "pending_repair_checks": pending,
                    "unexplained_impacts": unexplained},
        "disclaimer": DISCLAIMER,
    }


# ---------------------------------------------------------------------------
# whole network
# ---------------------------------------------------------------------------
class RoadClassifier:
    def __init__(self, segments: Iterable[SegmentMeta]):
        self.segments = {s.segment_id: s for s in segments}
        self._traversals = defaultdict(list)

    def add_traversal(self, tr: Traversal):
        if tr.segment_id not in self.segments:
            raise ValueError(f"traversal {tr.traversal_id}: unknown segment_id {tr.segment_id!r}")
        self._traversals[tr.segment_id].append(tr)

    def add_traversals(self, trs: Iterable[Traversal]):
        for t in trs:
            self.add_traversal(t)

    def add_from_dicts(self, dicts: Iterable[dict]):
        self.add_traversals(Traversal.from_dict(d) for d in dicts)

    def assess(self, segment_id: str, as_of=None) -> dict:
        as_of = parse_time(as_of) if as_of is not None else datetime.now(IST)
        return assess_segment(self.segments[segment_id], self._traversals[segment_id], as_of)

    def snapshot(self, as_of=None) -> dict:
        as_of = parse_time(as_of) if as_of is not None else datetime.now(IST)
        return {sid: assess_segment(m, self._traversals[sid], as_of)
                for sid, m in self.segments.items()}


def diff_snapshots(prev: dict, curr: dict) -> list:
    """Compare two snapshots; return a list of change events, most important first."""
    events = []
    for sid, c in curr.items():
        p = prev.get(sid)
        name = c.get("name") or sid
        if p is None or p["status"] == "unsurveyed":
            if c["status"] != "unsurveyed":
                events.append({"segment_id": sid, "event": "first_survey",
                               "detail": f"{name}: first valid survey, {c['condition']} ({c['general_stars']} stars)"})
            continue
        ph = {h["hazard_id"]: h for h in p["hazards"]}
        for h in c["hazards"]:
            old = ph.get(h["hazard_id"])
            label = h["type"].replace("_", " ")
            if old is None and h["status"] in ("active", "unconfirmed"):
                ev = "new_hazard" if h["status"] == "active" else "possible_new_hazard"
                events.append({"segment_id": sid, "event": ev, "hazard_id": h["hazard_id"],
                               "detail": f"{name}: {label} at {h['pos_m']} m (severity {h['severity']}, {h['status']})"})
            elif old is not None:
                if old["status"] == "unconfirmed" and h["status"] == "active":
                    events.append({"segment_id": sid, "event": "hazard_confirmed", "hazard_id": h["hazard_id"],
                                   "detail": f"{name}: {label} at {h['pos_m']} m confirmed"})
                if old["status"] == "active" and h["status"] == "likely_repaired":
                    events.append({"segment_id": sid, "event": "possible_repair", "hazard_id": h["hazard_id"],
                                   "detail": f"{name}: {label} at {h['pos_m']} m not seen on latest pass, repair pending verification"})
                if old["status"] in ("active", "likely_repaired") and h["status"] == "resolved":
                    events.append({"segment_id": sid, "event": "repaired", "hazard_id": h["hazard_id"],
                                   "detail": f"{name}: {label} at {h['pos_m']} m repaired"})
        if p["ratings"] and c["ratings"]:
            down, up = [], []
            for g in C.GROUPS:
                a, b = p["ratings"][g]["stars"], c["ratings"][g]["stars"]
                moved = abs(p["ratings"][g]["damage_index"] - c["ratings"][g]["damage_index"])
                if moved < C.MIN_DAMAGE_CHANGE_FOR_EVENT:
                    continue
                if b < a:
                    down.append(f"{g.replace('_', ' ')} {a}->{b}")
                elif b > a:
                    up.append(f"{g.replace('_', ' ')} {a}->{b}")
            if down:
                events.append({"segment_id": sid, "event": "stars_dropped",
                               "detail": f"{name}: stars down: " + ", ".join(down)})
            if up:
                events.append({"segment_id": sid, "event": "stars_improved",
                               "detail": f"{name}: stars up: " + ", ".join(up)})
        if p["ambulance"]["access"] != c["ambulance"]["access"]:
            events.append({"segment_id": sid, "event": "ambulance_access_changed",
                           "detail": f"{name}: ambulance access {p['ambulance']['access']} -> {c['ambulance']['access']}"})
        if p["status"] == "current" and c["status"] == "not_recently_audited":
            events.append({"segment_id": sid, "event": "went_stale",
                           "detail": f"{name}: not audited for {c['days_since_survey']:.0f} days"})
    order = {"ambulance_access_changed": 0, "new_hazard": 1, "stars_dropped": 2, "possible_new_hazard": 3,
             "hazard_confirmed": 4, "possible_repair": 5, "repaired": 6, "stars_improved": 7,
             "went_stale": 8, "first_survey": 9}
    events.sort(key=lambda e: order.get(e["event"], 99))
    return events
