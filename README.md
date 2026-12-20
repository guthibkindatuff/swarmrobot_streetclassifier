# roadclass: turning robot readings into a road condition record

Standalone classification module for the road-survey swarm. It takes what each robot
senses on a stretch of road (camera detections + accelerometer) and produces, per road
segment: a dated condition rating for each road-user group, the hazards found, ambulance
access, a confidence score, a repair alert level, and hints for which segments to
re-survey. It does not decide where robots go; that is the routing teammate's part.

Python 3.10+, standard library only. Nothing here talks to the network.

> **Honest labelling.** This is a surface-condition and hazard rating from robot sensors.
> It is "iRAP-style" (1 to 5 stars, 5 best, one rating per road-user group, attribute
> based), **not** an iRAP star rating and not a certified road-safety rating. Every number
> marked ASSUMPTION in `roadclass/config.py` is a starting guess to calibrate, not a
> published value.

## Quick start

```bash
python -m roadclass.run_demo out 7        # simulated two-survey demo, writes out/
python -m unittest discover -s tests -t . # 47 tests
```

```python
from roadclass import RoadClassifier, SegmentMeta, diff_snapshots
from roadclass.segments import segments_from_osmnx
from roadclass.export import write_all

segments = segments_from_osmnx(G)             # G = osmnx graph (or build SegmentMeta yourself)
clf = RoadClassifier(segments)
clf.add_from_dicts(list_of_traversal_dicts)   # robot JSON, see below
snap = clf.snapshot("2026-12-20T18:00:00+05:30")   # dict: segment_id -> assessment
write_all(clf, snap, "out")                   # GeoJSON, CSV, JSON
events = diff_snapshots(snap_last_week, snap) # what changed between surveys
```

Snapshots are recomputed from the raw passes for the `as_of` time you give, so
"survey 1 vs survey 2" is just two snapshots of the same data.

## What a robot sends (one record per pass over one segment)

See `examples/traversal_example.json`.

```json
{
  "traversal_id": "S1-H00-1", "unit_id": "R2", "segment_id": "H00",
  "start_time": "2026-12-12T10:21:00+05:30",
  "duration_s": 51.0, "speed_mps": 1.77,
  "conditions": {"daylight": true, "dry": true},
  "video": {"frames_analyzed": 255, "coverage_frac": 0.95, "quality": 0.92},
  "detections": [
    {"type": "D40", "t": 26.19, "confidence": 0.89, "est_diameter_cm": 52,
     "image_ref": "crops/S1-H00-1_1.jpg"}
  ],
  "accel": {"rms": 1.719, "impacts": [{"t": 24.82, "peak": 13.6}]}
}
```

| Field | Meaning |
|---|---|
| `segment_id` | The map-matched road segment (between two junctions). Must exist in the segment list. |
| `t` (detections, impacts) | Seconds from the start of the pass. Position along the segment is `t / duration_s * length` (steady speed assumed). |
| `type` | RDD2022 labels work as-is: `D00`/`D10` linear crack, `D20` alligator crack, `D40` pothole. Also `speed_breaker`, `open_manhole`, `waterlogging`, `obstruction` (give `blocked_frac`), `debris`, `footpath_missing`, `footpath_blocked`. New types go in `config.TYPE_ALIASES`. |
| `est_diameter_cm` / `area_frac` / `severity` | Pothole size. Severity 1 to 3 is taken from `severity`, else diameter, else frame-area share, else 2. |
| `extent_m` | Cracks: length of road the crack run covers (default 2 m if missing). |
| `accel.rms` | Vertical acceleration rms in m/s^2 with gravity removed. Units should leave out windows around detected speed breakers (`summarize_accel(..., exclude=[(t0, t1)])` does this from raw samples). Raw samples can be sent instead: `{"az": [...], "sample_hz": 100}`. |
| `accel.impacts` | Peaks above `IMPACT_THRESHOLD` with time. |
| `conditions`, `video.quality`, `video.coverage_frac` | Used to accept or reject the pass. Passes at night, in rain, with blurry video (<0.4) or <50% coverage are logged as rejected and not rated. |

Per-segment map data (`SegmentMeta`): length, road class, width (or default for the class,
flagged `width_source: "default"`), surface, name, geometry. `segments_from_osmnx` builds
these from an OSMnx graph and handles reverse-direction duplicates and messy width tags.

## What comes out

One record per segment (`examples/assessment_example_V11.json`):

- `status`: `current`, `not_recently_audited` (>30 days) or `unsurveyed`; plus `last_survey`, `days_since_survey`, `rejected` passes with reasons.
- `ratings[group]`: `stars` (5 best), `damage_index` (0 to 100), plain-language `reasons`, for pedestrian, cyclist, two_wheeler, car.
- `condition` / `general_stars`: surface only (potholes, roughness, cracks), worst of car and two-wheeler, mapped to Good / Medium / Poor like an iRAP road-condition attribute.
- `hazards[]`: each with type, position, severity, status (`unconfirmed`, `active`, `likely_repaired`, `resolved`), confidence, number of passes that saw it, whether the accelerometer corroborated it, and image crops.
- `ambulance`: `accessible` / `restricted` / `blocked` / `unknown`, clear width, certainty, reasons.
- `confidence` (0 to 1) with the factors behind it, `alert.level` (`immediate` / `weekly` / `none`), `priority_score`.
- `reaudit`: score 0 to 1 and reasons (see "For the routing teammate").

Exports (`export.write_all`): `segments.geojson` (coloured by stars, one property per group),
`hazards.geojson` (points placed along the segment), `repair_list.csv` (ranked, immediate first),
`alerts_immediate.json`, `ontology.json` (objects below), `snapshot.json` (everything).

### Ontology objects (`ontology.json`)

Segment, Hazard, Traversal, Unit, Alert, linked by IDs: `Hazard.segment_id`,
`Traversal.segment_id` and `.unit_id`, `Alert.segment_id`. This is the "Palantir for roads"
layer: one object per real-world thing, with history and links, and every rating carrying
its date, confidence and reasons.

## How classification works

1. **Accept or reject each pass** (daylight, dry, video quality and coverage).
2. **Fuse detections into physical hazards.** Same-type detections within 5 m across passes become one hazard. It is `active` once seen on 2 passes, or once with confidence >= 0.85, or once with an accelerometer impact at the same spot (open manholes need only 0.7). Otherwise it is `unconfirmed`, which does not affect the rating but raises the re-audit score.
3. **Explain bumps with the camera.** Impacts near a detected speed breaker are ignored. Impacts with no camera explanation are counted as `unexplained_impacts` and flagged for re-audit; they do not change the rating.
4. **Track repairs.** A later pass that looked properly (coverage >= 0.8, quality >= 0.6) and saw nothing is a miss. For potholes, if the road still bumps at that spot the camera miss is ignored; if camera and accelerometer are both quiet on a hazard that earlier bumped, it counts double. One miss: `likely_repaired` (counts at half weight, "pending repair check"). Two: `resolved`. Open manholes need 2 and 3 misses.
5. **Measure the surface.** Roughness = accelerometer rms normalised to a reference speed (1.5 m/s), compared against paved or unpaved bands. Cracks = share of segment length cracked (alligator 1.0, linear 0.4). Passes are weighted by recency (half-life 3 days, measured back from the newest pass), video quality and coverage.
6. **Score per group.** Components (roughness, pothole load, cracking) each score 0 to 1 and combine as compounding risks: `damage = 1 - prod(1 - max_impact_i * score_i)`. `max_impact` per group is in `GROUP_MAX_IMPACT`: potholes and roughness hurt cyclists and two-wheelers most, cars least, pedestrians mainly potholes and broken surface. A severe pothole sets a minimum damage level so it is not averaged away. Open manholes, standing water, debris, footpath problems (only where a footpath is expected) and obstructions add penalty points.
7. **Stars**: damage < 15 -> 5, < 30 -> 4, < 50 -> 3, < 70 -> 2, else 1.
8. **Ambulance**: clear width = width x (1 - blocked share). Blocked below 2.4 m, restricted below 3.0 m or with a poor surface, open manhole or standing water. Default (unmeasured) widths lower the certainty.
9. **Alerts**: `immediate` for 1 star for a vulnerable group confirmed by 2 passes (or with a critical hazard), or ambulance access blocked. `weekly` for 3 stars or worse, or any active hazard. Immediate is deliberately rare. Stale segments never alert; they go to re-audit.
10. **Confidence** = passes (1 - 0.5^n) x coverage x video quality x camera/accelerometer agreement x sensor availability x freshness.

What 'roughness' means in stars today (local paved road, no potholes): normalised rms 0.8 -> 5 stars everywhere;
1.6 -> 4 for cyclists/cars; 2.0 -> 3; 2.5 -> 2; 3.0 -> 1 (pedestrians barely notice roughness).
One 35 cm pothole on a smooth 100 m road: pedestrian 3, cyclist 3, two-wheeler 2, car 4.

## For the routing teammate

Everything the routing rule might want is on each assessment, so you can use it or ignore it:

- `reaudit.score` (0 to 1) and `reaudit.reasons`: 1.0 never surveyed, 0.9 unconfirmed safety-critical hazard, 0.8 stale, 0.75 repair awaiting verification, 0.7 unconfirmed hazard, 0.6 unexplained bump, 0.5 low confidence, else a small value that grows with age.
- `ratings[g].damage_index` and `priority_score`: feed a pheromone-style value `S` (for example `S += damage_index/100` after each pass and decay per day).
- `days_since_survey`, `status`, `confidence`.
- To tell the classifier what happened, call `clf.add_traversal(...)` with the record above. Nothing else is stateful.

## Before this is more than a demo (calibration checklist, about an hour)

1. **Roughness bands**: drive the real robot over 3 known stretches (smooth, average, bad) and set `ROUGHNESS_BANDS` and `REFERENCE_SPEED_MPS`. Check that rms really scales with speed (`SPEED_EXPONENT`); per-unit offsets go in `UNIT_CALIBRATION`.
2. **Pothole size**: `POTHOLE_SEVERITY_BY_DIAMETER` is a guess. Get a road engineer to confirm sensible bands.
3. **Weights and thresholds**: `GROUP_MAX_IMPACT`, `STAR_BANDS`, ambulance widths. Check against the official iRAP coding manual before claiming any alignment on a slide. I could not verify the manual's attribute definitions in this session, so treat the "iRAP-style" wording as the scale and grouping only.
4. **Validation** (planned, not done): compare ratings with local crash or complaint records on a pilot stretch and report where they disagree.

## Limits

- Rain, darkness and camera angle reduce accuracy; passes in those conditions are rejected, not corrected.
- Position along a segment assumes steady speed.
- No footpath, crossing, traffic or speed data, so pedestrian ratings are about surface hazards, not walkability.
- Robot detectors are not included. The demo's detection and miss rates are simulated assumptions, so the demo's reported accuracy says nothing about real performance.

## Demo data (all simulated)

`demo_data.py` builds a 4x4 street grid near central Kolkata and simulates robots sensing a hidden ground truth with noise (missed detections, false positives, position error, jittery accelerometer), a week apart. The story: a severe pothole is repaired (H00), a new pothole (H20), an alley blocked by a parked vehicle so ambulance access flips to blocked (V11), an arterial resurfaced (V03), a street deteriorating (H10), an open manhole (H31), a speed breaker that must not be flagged (H01), a hidden dip only the accelerometer feels (V10), a segment gone stale (V22), one never visited (H32), a dusk pass and a wet pass rejected (V02, H11).
Across 100 random seeds each planned event appeared in 97 to 100 runs; an average of 2.4 of 24 segments got an immediate alert; 3 repairs were wrongly declared across the 100 runs. Those figures describe the simulation, not the real world.

## Files

```
roadclass/config.py      all thresholds and weights, with ASSUMPTION notes
roadclass/schema.py      input contract (Traversal, Detection, SegmentMeta), summarize_accel
roadclass/classify.py    fusion, scoring, ambulance, alerts, diff
roadclass/segments.py    OSMnx graph -> SegmentMeta
roadclass/export.py      GeoJSON, CSV, alerts, ontology
roadclass/demo_data.py   simulated two-survey dataset
roadclass/run_demo.py    prints the changes and writes out/
tests/test_classify.py   47 tests
examples/                one robot record, one segment, one assessment
out/                     demo outputs (seed 7)
```
