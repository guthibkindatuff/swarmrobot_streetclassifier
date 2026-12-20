"""
All tunable numbers live here. Nothing in the rest of the code hard-codes a threshold.

Every value marked ASSUMPTION is a starting guess, not a calibrated or published number.
Before any real use, calibrate the roughness bands on your own robot platform and
check the star conventions against the official iRAP coding manual.
"""

# ---------------------------------------------------------------------------
# Road-user groups we rate. "ambulance" is handled separately (see ambulance.*).
# ---------------------------------------------------------------------------
GROUPS = ["pedestrian", "cyclist", "two_wheeler", "car"]

# ---------------------------------------------------------------------------
# Detector class names -> our internal hazard types.
# D00/D10/D20/D40 are the RDD2022 labels (longitudinal crack, transverse crack,
# alligator crack, pothole). Native names are accepted too.
# ---------------------------------------------------------------------------
TYPE_ALIASES = {
    "D00": "crack_linear",
    "D10": "crack_linear",
    "D20": "crack_alligator",
    "D40": "pothole",
    "pothole": "pothole",
    "crack_linear": "crack_linear",
    "crack_alligator": "crack_alligator",
    "speed_breaker": "speed_breaker",   # benign: used to explain away accelerometer spikes
    "open_manhole": "open_manhole",
    "waterlogging": "waterlogging",
    "obstruction": "obstruction",       # carries blocked_frac (share of road width blocked)
    "debris": "debris",
    "footpath_missing": "footpath_missing",
    "footpath_blocked": "footpath_blocked",
}

CRACK_TYPES = {"crack_linear", "crack_alligator"}
POINT_HAZARD_TYPES = {"pothole", "open_manhole", "waterlogging", "obstruction",
                      "debris", "footpath_missing", "footpath_blocked"}

# ---------------------------------------------------------------------------
# Traversal acceptance (units only survey in daylight and dry weather)
# ---------------------------------------------------------------------------
REJECT_IF_NOT_DAYLIGHT = True
REJECT_IF_NOT_DRY = True
MIN_VIDEO_QUALITY = 0.4          # 0..1 from the unit's blur/exposure check
MIN_COVERAGE_FRAC = 0.5          # share of the segment with usable video

# ---------------------------------------------------------------------------
# Accelerometer
# ---------------------------------------------------------------------------
REFERENCE_SPEED_MPS = 1.5        # ASSUMPTION: typical robot speed; roughness is normalised to this
SPEED_EXPONENT = 1.0             # ASSUMPTION: rms scales ~linearly with speed at low speeds
UNIT_CALIBRATION = {}            # {"R3": 1.1} multiply a unit's roughness if its sensor reads high
IMPACT_THRESHOLD = 6.0           # m/s^2 peak (dynamic) counted as an impact event
SPEED_BREAKER_WINDOW_M = 4.0     # impacts this close to a detected speed breaker are ignored
CORROBORATION_WINDOW_M = 3.0     # accel impact this close to a camera hazard corroborates it
ACCEL_SIGNATURE_TYPES = {"pothole"}   # hazard types that should also show up as an impact
CORROBORATED_MIN_CONF = 0.5      # a corroborated single detection needs at least this confidence

# Roughness bands, in normalised m/s^2 rms. ASSUMPTION: calibrate on 3 known roads
# (smooth / average / bad) with your own robot. Paved vs unpaved use different bands.
ROUGHNESS_BANDS = {
    "paved":   {"good_max": 0.8, "poor_min": 3.0},
    "unpaved": {"good_max": 2.0, "poor_min": 5.0},
}
UNPAVED_SURFACES = {"unpaved", "gravel", "dirt", "ground", "sand", "mud", "grass",
                    "compacted", "fine_gravel", "earth"}

# ---------------------------------------------------------------------------
# Hazard severity and lifecycle
# ---------------------------------------------------------------------------
# Pothole severity by estimated diameter (cm). ASSUMPTION: tune with local engineers.
POTHOLE_SEVERITY_BY_DIAMETER = [(20, 1), (50, 2), (float("inf"), 3)]
# Fallback when only the bounding-box share of the frame is known.
POTHOLE_SEVERITY_BY_AREA_FRAC = [(0.01, 1), (0.04, 2), (float("inf"), 3)]
SEVERITY_WEIGHT = {1: 1.0, 2: 2.5, 3: 5.0}

HAZARD_CLUSTER_RADIUS_M = 5.0    # same-type detections this close are the same physical hazard
HIGH_CONFIDENCE = 0.85           # a single detection this confident is enough to confirm
CONFIRM_PASSES = 2               # otherwise need this many independent traversals
MIN_COVERAGE_FOR_MISS = 0.8      # a pass only counts as "looked and saw nothing" above this
MIN_QUALITY_FOR_MISS = 0.6
LIKELY_REPAIRED_WEIGHT = 0.5     # score weight of a hazard missed once ("repair pending verification")
RESOLVED_MISSES = 2              # misses (accel-quiet misses count double) before it is resolved
DISMISS_MISSES = 2               # an unconfirmed hazard is dropped after this many clean misses
# Safety-critical types: easier to confirm, harder to clear.
CONFIRM_CONFIDENCE_BY_TYPE = {"open_manhole": 0.7}      # single-detection confirmation bar
DOWNGRADE_MISSES_BY_TYPE = {"open_manhole": 2}          # misses before weight drops (default 1)
RESOLVED_MISSES_BY_TYPE = {"open_manhole": 3}           # misses before cleared (default RESOLVED_MISSES)
CRITICAL_TYPES = {"open_manhole"}
MIN_DAMAGE_CHANGE_FOR_EVENT = 8.0   # ignore star flips smaller than this (noise near band edges)

# ---------------------------------------------------------------------------
# Component scores (each 0 = good, 1 = worst)
# ---------------------------------------------------------------------------
POTHOLE_MIN_LENGTH_M = 50.0      # normalise load to at least this length so short alleys don't explode
CRACK_COVER_MAX = 0.30           # weighted share of segment length cracked at which crack score hits 1
CRACK_DEFAULT_EXTENT_M = 2.0     # extent assumed for a crack event if the unit does not report one
MIN_DET_CONF = 0.5               # crack detections below this are ignored
CRACK_TYPE_WEIGHT = {"crack_linear": 0.4, "crack_alligator": 1.0}

# Recency weighting for roughness and crack cover (older passes count less).
HALF_LIFE_DAYS = 3.0             # measured back from the NEWEST valid pass, so a fresh pass dominates

# Max damage (0..1) each component can cause ON ITS OWN for a group when its score is 1.
# Components combine like independent risks: damage = 1 - prod(1 - impact_i * score_i),
# so a very rough road with no potholes is still poor, and problems compound without
# ever exceeding 100. ASSUMPTION: two-wheelers and cyclists feel potholes and roughness
# most; pedestrians mostly trip on potholes and broken surfaces; cars tolerate more.
GROUP_MAX_IMPACT = {
    "pedestrian":  {"roughness": 0.15, "pothole": 0.80, "crack": 0.30},
    "cyclist":     {"roughness": 0.75, "pothole": 0.85, "crack": 0.35},
    "two_wheeler": {"roughness": 0.70, "pothole": 0.90, "crack": 0.30},
    "car":         {"roughness": 0.70, "pothole": 0.65, "crack": 0.30},
}
# Pothole tolerance k in score = 1 - exp(-weighted_load / k); smaller k = more sensitive.
POTHOLE_TOLERANCE = {"pedestrian": 5.0, "cyclist": 3.0, "two_wheeler": 3.0, "car": 6.0, "ambulance": 5.0}

# One severe hazard must not be averaged away by smooth surroundings.
SEVERE_POTHOLE_FLOOR = {"pedestrian": 45, "cyclist": 60, "two_wheeler": 60, "car": 35, "ambulance": 40}

# Extra damage points per hazard type per group (before clipping to 100).
HAZARD_PENALTY = {
    "open_manhole":     {"pedestrian": 60, "cyclist": 75, "two_wheeler": 75, "car": 40, "ambulance": 40},
    "waterlogging":     {"pedestrian": 20, "cyclist": 25, "two_wheeler": 25, "car": 10, "ambulance": 10},
    "debris":           {"pedestrian": 10, "cyclist": 20, "two_wheeler": 20, "car": 5,  "ambulance": 5},
    "obstruction":      {"pedestrian": 10, "cyclist": 15, "two_wheeler": 20, "car": 40, "ambulance": 40},  # x blocked_frac
    "footpath_missing": {"pedestrian": 25},
    "footpath_blocked": {"pedestrian": 25},
}
# Footpath hazards only matter where a footpath is expected.
FOOTPATH_EXPECTED_CLASSES = {"arterial", "collector"}

# ---------------------------------------------------------------------------
# Stars (iRAP convention: 5 = best, 1 = worst) from damage index 0..100
# ---------------------------------------------------------------------------
STAR_BANDS = [(15, 5), (30, 4), (50, 3), (70, 2), (float("inf"), 1)]
# Simplified iRAP-style "road condition" attribute from stars
CONDITION_FROM_STARS = {5: "Good", 4: "Good", 3: "Medium", 2: "Poor", 1: "Poor"}

# ---------------------------------------------------------------------------
# Freshness and confidence
# ---------------------------------------------------------------------------
STALE_DAYS = 30                  # older than this -> "not recently audited"

# ---------------------------------------------------------------------------
# Ambulance access
# ---------------------------------------------------------------------------
AMBULANCE_BLOCKED_BELOW_M = 2.4      # ASSUMPTION: vehicle ~2.1 m wide incl. mirrors + margin
AMBULANCE_RESTRICTED_BELOW_M = 3.0   # ASSUMPTION: needs slow, careful passage
AMBULANCE_POOR_STARS = 2             # surface this bad forces RESTRICTED

# ---------------------------------------------------------------------------
# Default widths when OSM has no width tag (metres). Flagged as "default" in output.
# ---------------------------------------------------------------------------
DEFAULT_WIDTH_M = {"arterial": 10.0, "collector": 7.0, "local": 5.0, "lane": 3.0, "path": 1.5}

HIGHWAY_TO_CLASS = {
    "motorway": "arterial", "trunk": "arterial", "primary": "arterial",
    "motorway_link": "arterial", "trunk_link": "arterial", "primary_link": "arterial",
    "secondary": "collector", "tertiary": "collector",
    "secondary_link": "collector", "tertiary_link": "collector",
    "residential": "local", "unclassified": "local", "living_street": "local",
    "service": "lane", "track": "lane", "alley": "lane",
    "footway": "path", "path": "path", "pedestrian": "path", "steps": "path", "cycleway": "path",
}

# ---------------------------------------------------------------------------
# Alerts and repair ranking
# ---------------------------------------------------------------------------
ALERT_MAX_STARS = 1                  # immediate alert only at this many stars or fewer (rare on purpose)
ALERT_MIN_PASSES = 2                 # ...if seen on this many passes
ALERT_GROUPS = ["cyclist", "two_wheeler", "pedestrian"]   # most vulnerable groups drive alerts
ROAD_CLASS_EXPOSURE = {"arterial": 1.5, "collector": 1.25, "local": 1.0, "lane": 0.8, "path": 0.6}
