"""
Outputs: GeoJSON map layers, ranked repair CSV, immediate-alert JSON, and the
"ontology" object export (Segment / Hazard / Traversal / Unit / Alert with ID links).
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

from . import config as C


def _haversine_m(a, b) -> float:
    (lon1, lat1), (lon2, lat2) = a, b
    r = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dphi, dl = p2 - p1, math.radians(lon2 - lon1)
    h = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(h))


def geometry_length_m(coords) -> float:
    return sum(_haversine_m(coords[i], coords[i + 1]) for i in range(len(coords) - 1))


def point_along(coords, pos_m: float, length_m: float):
    """(lon, lat) at pos_m along the segment; scales to the drawn geometry length."""
    total = geometry_length_m(coords)
    if total <= 0 or len(coords) < 2:
        return coords[0]
    target = max(0.0, min(1.0, pos_m / length_m)) * total
    run = 0.0
    for i in range(len(coords) - 1):
        seg = _haversine_m(coords[i], coords[i + 1])
        if run + seg >= target and seg > 0:
            f = (target - run) / seg
            (x1, y1), (x2, y2) = coords[i], coords[i + 1]
            return (x1 + f * (x2 - x1), y1 + f * (y2 - y1))
        run += seg
    return coords[-1]


def _write(path, text):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")
    return str(p)


def segments_geojson(snapshot: dict, segments: dict) -> dict:
    feats = []
    for sid, a in snapshot.items():
        geom = segments[sid].geometry
        if len(geom) < 2:
            continue
        props = {
            "segment_id": sid, "name": a["name"], "road_class": a["road_class"],
            "status": a["status"], "as_of": a["as_of"], "last_survey": a["last_survey"],
            "days_since_survey": a["days_since_survey"], "condition": a["condition"],
            "general_stars": a["general_stars"], "confidence": a["confidence"],
            "ambulance_access": a["ambulance"]["access"],
            "ambulance_certainty": a["ambulance"]["certainty"],
            "alert_level": a["alert"]["level"], "priority_score": a["priority_score"],
            "active_hazards": sum(1 for h in a["hazards"] if h["status"] == "active"),
            "reaudit_score": a["reaudit"]["score"],
            "disclaimer": a["disclaimer"],
        }
        for g in C.GROUPS:
            r = a["ratings"][g] if a["ratings"] else None
            props[f"stars_{g}"] = r["stars"] if r else None
            props[f"damage_{g}"] = r["damage_index"] if r else None
            props[f"why_{g}"] = "; ".join(r["reasons"]) if r else ""
        feats.append({"type": "Feature", "properties": props,
                      "geometry": {"type": "LineString", "coordinates": [list(c) for c in geom]}})
    return {"type": "FeatureCollection", "features": feats}


def hazards_geojson(snapshot: dict, segments: dict, include=("active", "likely_repaired", "unconfirmed")) -> dict:
    feats = []
    for sid, a in snapshot.items():
        meta = segments[sid]
        if len(meta.geometry) < 2:
            continue
        for h in a["hazards"]:
            if h["status"] not in include:
                continue
            lon, lat = point_along(meta.geometry, h["pos_m"], meta.length_m)
            props = dict(h)
            props["image_refs"] = ", ".join(h["image_refs"])
            props["segment_name"] = a["name"]
            feats.append({"type": "Feature", "properties": props,
                          "geometry": {"type": "Point", "coordinates": [lon, lat]}})
    return {"type": "FeatureCollection", "features": feats}


def repair_rows(snapshot: dict) -> list:
    rows = []
    for sid, a in snapshot.items():
        if a["alert"]["level"] == "none":
            continue
        vuln = {g: a["ratings"][g] for g in C.ALERT_GROUPS}
        worst_g = min(vuln, key=lambda g: (vuln[g]["stars"], -vuln[g]["damage_index"]))
        live = [h for h in a["hazards"] if h["status"] in ("active", "likely_repaired")]
        live.sort(key=lambda h: (-h["severity"], -h["confidence"]))
        summary = "; ".join(f"{h['type'].replace('_', ' ')} sev{h['severity']} @ {h['pos_m']} m" for h in live[:4])
        img = next((r for h in live for r in h["image_refs"]), "")
        rows.append({
            "alert_level": a["alert"]["level"], "segment_id": sid, "name": a["name"],
            "road_class": a["road_class"], "priority_score": a["priority_score"],
            "worst_group": worst_g, "worst_group_stars": vuln[worst_g]["stars"],
            "damage_index": vuln[worst_g]["damage_index"],
            "hazards": summary, "ambulance_access": a["ambulance"]["access"],
            "confidence": a["confidence"], "last_survey": a["last_survey"], "image_ref": img,
            "why": "; ".join(a["alert"]["reasons"] + vuln[worst_g]["reasons"]),
        })
    rows.sort(key=lambda r: (0 if r["alert_level"] == "immediate" else 1, -r["priority_score"]))
    for i, r in enumerate(rows, 1):
        r["rank"] = i
    return rows


def write_repair_csv(snapshot: dict, path) -> str:
    rows = repair_rows(snapshot)
    cols = ["rank", "alert_level", "segment_id", "name", "road_class", "priority_score",
            "worst_group", "worst_group_stars", "damage_index", "hazards", "ambulance_access",
            "confidence", "last_survey", "image_ref", "why"]
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    return str(p)


def alerts_json(snapshot: dict) -> list:
    return [r for r in repair_rows(snapshot) if r["alert_level"] == "immediate"]


def ontology_objects(classifier, snapshot: dict) -> dict:
    """Object tables linked by ID: Segment <- Hazard, Segment <- Traversal -> Unit, Segment <- Alert."""
    segs, hazards, travs, alerts, units = [], [], [], [], {}
    for sid, a in snapshot.items():
        segs.append({
            "segment_id": sid, "name": a["name"], "road_class": a["road_class"],
            "length_m": a["length_m"], "width_m": a["width_m"], "width_source": a["width_source"],
            "surface": a["surface"], "status": a["status"], "condition": a["condition"],
            "general_stars": a["general_stars"],
            "stars": {g: a["ratings"][g]["stars"] for g in C.GROUPS} if a["ratings"] else None,
            "ambulance_access": a["ambulance"]["access"], "confidence": a["confidence"],
            "last_survey": a["last_survey"], "priority_score": a["priority_score"],
            "reaudit_score": a["reaudit"]["score"],
        })
        for h in a["hazards"]:
            hazards.append(h)
        if a["alert"]["level"] != "none":
            alerts.append({"alert_id": f"alert/{sid}", "segment_id": sid, "level": a["alert"]["level"],
                           "reasons": a["alert"]["reasons"], "priority_score": a["priority_score"],
                           "as_of": a["as_of"]})
        for tr in classifier._traversals[sid]:
            reason = tr.rejection_reason()
            travs.append({"traversal_id": tr.traversal_id, "segment_id": sid, "unit_id": tr.unit_id,
                          "time": tr.start_time.isoformat(), "valid": reason is None,
                          "rejection_reason": reason, "n_detections": len(tr.detections)})
            u = units.setdefault(tr.unit_id, {"unit_id": tr.unit_id, "n_traversals": 0})
            u["n_traversals"] += 1
    return {"segments": segs, "hazards": hazards, "traversals": travs, "alerts": alerts,
            "units": list(units.values())}


def write_all(classifier, snapshot: dict, outdir) -> dict:
    out = Path(outdir)
    paths = {
        "segments_geojson": _write(out / "segments.geojson",
                                   json.dumps(segments_geojson(snapshot, classifier.segments), indent=1)),
        "hazards_geojson": _write(out / "hazards.geojson",
                                  json.dumps(hazards_geojson(snapshot, classifier.segments), indent=1)),
        "repair_list_csv": write_repair_csv(snapshot, out / "repair_list.csv"),
        "alerts_json": _write(out / "alerts_immediate.json", json.dumps(alerts_json(snapshot), indent=1)),
        "ontology_json": _write(out / "ontology.json",
                                json.dumps(ontology_objects(classifier, snapshot), indent=1)),
        "snapshot_json": _write(out / "snapshot.json", json.dumps(snapshot, indent=1)),
    }
    return paths
