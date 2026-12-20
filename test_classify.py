import csv
import json
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

from roadclass import (RoadClassifier, SegmentMeta, Traversal, diff_snapshots,
                       summarize_accel)
from roadclass import config as C
from roadclass.demo_data import build_demo
from roadclass.export import (alerts_json, ontology_objects, point_along, repair_rows,
                              segments_geojson, hazards_geojson, write_all)
from roadclass.segments import parse_width_m, segments_from_osmnx

IST = timezone(timedelta(hours=5, minutes=30))
T0 = datetime(2026, 12, 12, 10, 0, tzinfo=IST)


def seg(sid="S1", length=100.0, road_class="local", width=6.0, surface="paved"):
    geom = [(88.36, 22.57), (88.36, 22.57 + length / 111320.0)]
    return SegmentMeta(sid, length, road_class, width, "measured" if width else "unknown",
                       surface, f"Test {sid}", "", geom)


def tr(tid, when=T0, sid="S1", rms=0.5, speed=1.5, dets=(), impacts=(), daylight=True, dry=True,
       quality=0.95, coverage=1.0, unit="R1", duration=None, accel=True):
    d = {"traversal_id": tid, "unit_id": unit, "segment_id": sid, "start_time": when.isoformat(),
         "duration_s": duration or 100.0 / speed, "speed_mps": speed,
         "conditions": {"daylight": daylight, "dry": dry},
         "video": {"frames_analyzed": 100, "coverage_frac": coverage, "quality": quality},
         "detections": list(dets)}
    if accel:
        d["accel"] = {"rms": rms, "impacts": [{"t": t, "peak": p} for t, p in impacts]}
    return Traversal.from_dict(d)


def pothole(pos_m, conf=0.9, diam=30, speed=1.5):
    return {"type": "D40", "t": pos_m / speed, "confidence": conf, "est_diameter_cm": diam,
            "image_ref": f"crop_{pos_m}.jpg"}


def impact(pos_m, speed=1.5, peak=10.0):
    return (pos_m / speed, peak)


def classifier(*segs):
    return RoadClassifier(segs or [seg()])


class AccelTests(unittest.TestCase):
    def test_summary_rms_and_impacts(self):
        az = [9.81] * 200
        az[100] = 9.81 + 12
        s = summarize_accel(az, 100.0)
        self.assertEqual(len(s.impacts), 1)
        self.assertAlmostEqual(s.impacts[0][0], 1.0, places=2)
        self.assertGreater(s.rms, 0)

    def test_gravity_removed(self):
        s = summarize_accel([9.81] * 100, 100.0)
        self.assertAlmostEqual(s.rms, 0.0, places=6)

    def test_exclude_window_reduces_rms(self):
        az = [9.81] * 300
        for i in range(100, 110):
            az[i] += 5
        full = summarize_accel(az, 100.0).rms
        cut = summarize_accel(az, 100.0, exclude=[(0.9, 1.2)]).rms
        self.assertLess(cut, full)


class RatingTests(unittest.TestCase):
    def test_smooth_clean_road_five_stars(self):
        c = classifier()
        c.add_traversal(tr("a", rms=0.4))
        a = c.assess("S1", T0 + timedelta(hours=1))
        self.assertEqual(a["status"], "current")
        for g in C.GROUPS:
            self.assertEqual(a["ratings"][g]["stars"], 5)
        self.assertEqual(a["condition"], "Good")
        self.assertEqual(a["alert"]["level"], "none")

    def test_rougher_is_never_better(self):
        last = 6
        for rms in (0.4, 1.2, 2.0, 3.0, 4.0):
            c = classifier()
            c.add_traversal(tr("a", rms=rms))
            stars = c.assess("S1", T0 + timedelta(hours=1))["ratings"]["cyclist"]["stars"]
            self.assertLessEqual(stars, last)
            last = stars
        self.assertLessEqual(last, 2)

    def test_speed_normalisation(self):
        slow, fast = classifier(), classifier()
        slow.add_traversal(tr("a", rms=1.0, speed=1.0))
        fast.add_traversal(tr("a", rms=3.0, speed=3.0))
        a = slow.assess("S1", T0 + timedelta(hours=1))["components"]["roughness_index"]
        b = fast.assess("S1", T0 + timedelta(hours=1))["components"]["roughness_index"]
        self.assertAlmostEqual(a, b, places=1)

    def test_severe_pothole_not_averaged_away(self):
        c = classifier()
        c.add_traversal(tr("a", rms=0.4, dets=[pothole(50, conf=0.95, diam=70)], impacts=[impact(50)]))
        a = c.assess("S1", T0 + timedelta(hours=1))
        self.assertLessEqual(a["ratings"]["cyclist"]["stars"], 2)
        self.assertLessEqual(a["ratings"]["two_wheeler"]["stars"], 2)
        self.assertGreaterEqual(a["ratings"]["car"]["stars"], 3)   # cars tolerate more
        self.assertIn("severe", " ".join(a["ratings"]["cyclist"]["reasons"]))

    def test_groups_differ_for_roughness(self):
        c = classifier()
        c.add_traversal(tr("a", rms=2.2))
        r = c.assess("S1", T0 + timedelta(hours=1))["ratings"]
        self.assertLess(r["cyclist"]["damage_index"], 100)
        self.assertGreater(r["cyclist"]["damage_index"], r["pedestrian"]["damage_index"])

    def test_unpaved_tolerates_more_roughness(self):
        paved, unpaved = classifier(seg()), classifier(seg(surface="gravel"))
        paved.add_traversal(tr("a", rms=2.5))
        unpaved.add_traversal(tr("a", rms=2.5))
        p = paved.assess("S1", T0 + timedelta(hours=1))["ratings"]["car"]["damage_index"]
        u = unpaved.assess("S1", T0 + timedelta(hours=1))["ratings"]["car"]["damage_index"]
        self.assertLess(u, p)

    def test_cracks_raise_damage(self):
        clean, cracked = classifier(), classifier()
        clean.add_traversal(tr("a"))
        cracked.add_traversal(tr("a", dets=[{"type": "D20", "t": 10, "confidence": 0.9, "extent_m": 40}]))
        a = clean.assess("S1", T0 + timedelta(hours=1))["ratings"]["car"]["damage_index"]
        b = cracked.assess("S1", T0 + timedelta(hours=1))["ratings"]["car"]["damage_index"]
        self.assertGreater(b, a)

    def test_no_accelerometer_still_rates_but_lower_confidence(self):
        with_acc, without = classifier(), classifier()
        with_acc.add_traversal(tr("a"))
        without.add_traversal(tr("a", accel=False))
        a = with_acc.assess("S1", T0 + timedelta(hours=1))
        b = without.assess("S1", T0 + timedelta(hours=1))
        self.assertIsNone(b["components"]["roughness_index"])
        self.assertIsNotNone(b["ratings"]["car"]["stars"])
        self.assertLess(b["confidence"], a["confidence"])


class AcceptanceTests(unittest.TestCase):
    def test_dark_and_wet_rejected(self):
        c = classifier()
        c.add_traversal(tr("dark", daylight=False))
        c.add_traversal(tr("wet", dry=False))
        a = c.assess("S1", T0 + timedelta(hours=1))
        self.assertEqual(a["status"], "unsurveyed")
        self.assertEqual({r["reason"] for r in a["rejected"]}, {"not daylight", "not dry"})
        self.assertIsNone(a["ratings"])
        self.assertEqual(a["reaudit"]["score"], 1.0)

    def test_rejected_pass_keeps_earlier_rating(self):
        c = classifier()
        c.add_traversal(tr("ok", rms=0.5))
        c.add_traversal(tr("dark", when=T0 + timedelta(days=7), rms=4.0, daylight=False))
        a = c.assess("S1", T0 + timedelta(days=7, hours=2))
        self.assertEqual(a["status"], "current")
        self.assertEqual(a["ratings"]["car"]["stars"], 5)
        self.assertEqual(len(a["rejected"]), 1)

    def test_poor_video_rejected(self):
        c = classifier()
        c.add_traversal(tr("blurry", quality=0.2))
        self.assertEqual(c.assess("S1", T0 + timedelta(hours=1))["status"], "unsurveyed")

    def test_future_passes_ignored_in_snapshot(self):
        c = classifier()
        c.add_traversal(tr("later", when=T0 + timedelta(days=3)))
        self.assertEqual(c.assess("S1", T0 + timedelta(days=1))["status"], "unsurveyed")

    def test_stale_after_30_days(self):
        c = classifier()
        c.add_traversal(tr("a"))
        fresh = c.assess("S1", T0 + timedelta(days=10))
        stale = c.assess("S1", T0 + timedelta(days=31))
        self.assertEqual(fresh["status"], "current")
        self.assertEqual(stale["status"], "not_recently_audited")
        self.assertLess(stale["confidence"], fresh["confidence"])
        self.assertEqual(stale["alert"]["level"], "none")
        self.assertGreaterEqual(stale["reaudit"]["score"], 0.8)

    def test_bad_inputs_raise(self):
        c = classifier()
        with self.assertRaises(ValueError):
            c.add_traversal(tr("a", sid="NOPE"))
        with self.assertRaises(ValueError):
            tr("a", dets=[{"type": "alien", "t": 1, "confidence": 0.9}])


class HazardTests(unittest.TestCase):
    def hz(self, a, typ="pothole"):
        return [h for h in a["hazards"] if h["type"] == typ]

    def test_single_low_confidence_unconfirmed(self):
        c = classifier()
        c.add_traversal(tr("a", dets=[pothole(40, conf=0.6)]))
        a = c.assess("S1", T0 + timedelta(hours=1))
        self.assertEqual(self.hz(a)[0]["status"], "unconfirmed")
        self.assertEqual(a["components"]["pothole_load"], 0.0)
        self.assertGreaterEqual(a["reaudit"]["score"], 0.7)

    def test_two_passes_confirm(self):
        c = classifier()
        c.add_traversal(tr("a", dets=[pothole(40, conf=0.6)]))
        c.add_traversal(tr("b", when=T0 + timedelta(hours=1), dets=[pothole(41.5, conf=0.65)]))
        a = c.assess("S1", T0 + timedelta(hours=2))
        h = self.hz(a)
        self.assertEqual(len(h), 1)
        self.assertEqual(h[0]["status"], "active")
        self.assertEqual(h[0]["n_observations"], 2)

    def test_accelerometer_corroboration_confirms(self):
        c = classifier()
        c.add_traversal(tr("a", dets=[pothole(40, conf=0.6)], impacts=[impact(40.5)]))
        a = c.assess("S1", T0 + timedelta(hours=1))
        h = self.hz(a)[0]
        self.assertEqual(h["status"], "active")
        self.assertTrue(h["accel_corroborated"])

    def test_distinct_potholes_not_merged(self):
        c = classifier()
        c.add_traversal(tr("a", dets=[pothole(20, conf=0.95), pothole(70, conf=0.95)]))
        self.assertEqual(len(self.hz(c.assess("S1", T0 + timedelta(hours=1)))), 2)

    def test_speed_breaker_does_not_make_a_pothole(self):
        c = classifier()
        sb = {"type": "speed_breaker", "t": 20 / 1.5, "confidence": 0.9}
        c.add_traversal(tr("a", dets=[sb], impacts=[impact(20)]))
        a = c.assess("S1", T0 + timedelta(hours=1))
        self.assertEqual(a["hazards"], [])
        self.assertEqual(a["reaudit"]["unexplained_impacts"], 0)
        self.assertEqual(a["ratings"]["cyclist"]["stars"], 5)

    def test_unexplained_impact_flags_reaudit_but_not_rating(self):
        c = classifier()
        c.add_traversal(tr("a", impacts=[impact(60)]))
        a = c.assess("S1", T0 + timedelta(hours=1))
        self.assertEqual(a["reaudit"]["unexplained_impacts"], 1)
        self.assertGreaterEqual(a["reaudit"]["score"], 0.6)
        self.assertEqual(a["ratings"]["cyclist"]["stars"], 5)

    def test_repair_detected_when_camera_and_accel_quiet(self):
        c = classifier()
        c.add_traversal(tr("a", dets=[pothole(50, diam=70)], impacts=[impact(50)]))
        c.add_traversal(tr("b", when=T0 + timedelta(days=7)))
        before = c.assess("S1", T0 + timedelta(hours=1))
        after = c.assess("S1", T0 + timedelta(days=7, hours=1))
        self.assertEqual(self.hz(after)[0]["status"], "resolved")
        self.assertLessEqual(before["ratings"]["cyclist"]["stars"], 2)
        self.assertEqual(after["ratings"]["cyclist"]["stars"], 5)
        events = diff_snapshots(c.snapshot(T0 + timedelta(hours=1)), c.snapshot(T0 + timedelta(days=7, hours=1)))
        self.assertIn("repaired", [e["event"] for e in events])

    def test_camera_miss_with_bump_still_present_is_not_a_repair(self):
        c = classifier()
        c.add_traversal(tr("a", dets=[pothole(50)], impacts=[impact(50)]))
        c.add_traversal(tr("b", when=T0 + timedelta(days=7), impacts=[impact(50.5)]))
        a = c.assess("S1", T0 + timedelta(days=7, hours=1))
        self.assertEqual(self.hz(a)[0]["status"], "active")

    def test_uncorroborated_hazard_clean_miss_is_pending_repair(self):
        c = classifier()
        c.add_traversal(tr("a", dets=[pothole(50, conf=0.95)]))          # no accel impact earlier
        c.add_traversal(tr("b", when=T0 + timedelta(days=7)))
        a = c.assess("S1", T0 + timedelta(days=7, hours=1))
        self.assertEqual(self.hz(a)[0]["status"], "likely_repaired")
        self.assertGreater(a["reaudit"]["pending_repair_checks"], 0)

    def test_poor_pass_does_not_count_as_miss(self):
        c = classifier()
        c.add_traversal(tr("a", dets=[pothole(50)], impacts=[impact(50)]))
        c.add_traversal(tr("b", when=T0 + timedelta(days=7), coverage=0.6))   # valid but partial
        a = c.assess("S1", T0 + timedelta(days=7, hours=1))
        self.assertEqual(self.hz(a)[0]["status"], "active")

    def test_open_manhole_single_detection_confirms_and_alerts(self):
        c = classifier()
        c.add_traversal(tr("a", dets=[{"type": "open_manhole", "t": 20, "confidence": 0.75}]))
        a = c.assess("S1", T0 + timedelta(hours=1))
        self.assertEqual(self.hz(a, "open_manhole")[0]["status"], "active")
        self.assertEqual(a["alert"]["level"], "immediate")
        self.assertEqual(a["ratings"]["cyclist"]["stars"], 1)

    def test_manhole_survives_one_miss(self):
        c = classifier()
        c.add_traversal(tr("a", dets=[{"type": "open_manhole", "t": 20, "confidence": 0.9}]))
        c.add_traversal(tr("b", when=T0 + timedelta(hours=2)))
        a = c.assess("S1", T0 + timedelta(hours=3))
        self.assertEqual(self.hz(a, "open_manhole")[0]["status"], "active")


class AmbulanceTests(unittest.TestCase):
    def test_wide_road_accessible(self):
        c = classifier(seg(width=8.0))
        c.add_traversal(tr("a"))
        self.assertEqual(c.assess("S1", T0 + timedelta(hours=1))["ambulance"]["access"], "accessible")

    def test_obstruction_blocks_narrow_alley(self):
        c = classifier(seg(road_class="lane", width=3.0))
        ob = {"type": "obstruction", "t": 30, "confidence": 0.9, "blocked_frac": 0.7}
        c.add_traversal(tr("a", dets=[ob]))
        a = c.assess("S1", T0 + timedelta(hours=1))
        self.assertEqual(a["ambulance"]["access"], "blocked")
        self.assertAlmostEqual(a["ambulance"]["clear_width_m"], 0.9, places=1)
        self.assertEqual(a["alert"]["level"], "immediate")

    def test_narrow_lane_restricted_even_if_clear(self):
        c = classifier(seg(road_class="lane", width=2.7))
        c.add_traversal(tr("a"))
        self.assertEqual(c.assess("S1", T0 + timedelta(hours=1))["ambulance"]["access"], "restricted")

    def test_default_width_lowers_certainty(self):
        c = classifier(seg(width=None, road_class="collector"))
        c.add_traversal(tr("a"))
        a = c.assess("S1", T0 + timedelta(hours=1))
        self.assertEqual(a["width_source"], "default")
        self.assertEqual(a["ambulance"]["certainty"], "low")

    def test_unsurveyed_unknown(self):
        self.assertEqual(classifier().assess("S1", T0)["ambulance"]["access"], "unknown")

    def test_poor_surface_restricts(self):
        c = classifier(seg(width=8.0))
        c.add_traversal(tr("a", rms=4.5, dets=[pothole(30, diam=70, conf=0.95)], impacts=[impact(30)]))
        a = c.assess("S1", T0 + timedelta(hours=1))
        self.assertEqual(a["ambulance"]["access"], "restricted")


class AlertTests(unittest.TestCase):
    def bad(self, passes):
        c = classifier()
        for i in range(passes):
            c.add_traversal(tr(f"p{i}", when=T0 + timedelta(hours=i), rms=3.8, unit=f"R{i}"))
        return c.assess("S1", T0 + timedelta(hours=passes + 1))

    def test_bad_surface_one_pass_is_weekly_not_immediate(self):
        self.assertEqual(self.bad(1)["alert"]["level"], "weekly")

    def test_bad_surface_two_passes_is_immediate(self):
        self.assertEqual(self.bad(2)["alert"]["level"], "immediate")

    def test_priority_rises_with_road_class(self):
        a, b = classifier(seg(road_class="lane")), classifier(seg(road_class="arterial"))
        for c in (a, b):
            c.add_traversal(tr("a", rms=3.8))
        pa = a.assess("S1", T0 + timedelta(hours=1))["priority_score"]
        pb = b.assess("S1", T0 + timedelta(hours=1))["priority_score"]
        self.assertGreater(pb, pa)

    def test_confidence_grows_with_passes(self):
        confs = []
        for n in (1, 2, 3):
            c = classifier()
            for i in range(n):
                c.add_traversal(tr(f"p{i}", when=T0 + timedelta(hours=i)))
            confs.append(c.assess("S1", T0 + timedelta(hours=5))["confidence"])
        self.assertLess(confs[0], confs[1])
        self.assertLess(confs[1], confs[2])


class OsmnxAdapterTests(unittest.TestCase):
    class FakeGeom:
        def __init__(self, coords):
            self.coords = coords

    class FakeGraph:
        def __init__(self):
            self.nodes = {1: {"x": 88.36, "y": 22.57}, 2: {"x": 88.361, "y": 22.57},
                          3: {"x": 88.36, "y": 22.571}}
            self._edges = [
                (1, 2, 0, {"length": 108.0, "highway": "residential", "width": "6 m", "name": "A Rd"}),
                (2, 1, 0, {"length": 108.0, "highway": "residential", "width": "6 m", "name": "A Rd"}),
                (1, 3, 0, {"length": 111.0, "highway": ["service", "residential"], "surface": "dirt"}),
                (3, 2, 0, {"length": 0, "highway": "primary"}),
            ]

        def edges(self, keys=False, data=False):
            return iter(self._edges)

    def test_adapter(self):
        segs = segments_from_osmnx(self.FakeGraph())
        self.assertEqual(len(segs), 2)           # reverse twin dropped, zero-length skipped
        a = next(s for s in segs if s.name == "A Rd")
        self.assertEqual((a.road_class, a.width_m, a.width_source), ("local", 6.0, "osm"))
        b = next(s for s in segs if s.name != "A Rd")
        self.assertEqual((b.road_class, b.width_source, b.surface_class), ("lane", "default", "unpaved"))

    def test_width_parsing(self):
        self.assertEqual(parse_width_m("6.5"), 6.5)
        self.assertEqual(parse_width_m(["4 m", "5"]), 4.0)
        self.assertIsNone(parse_width_m("20'"))
        self.assertIsNone(parse_width_m(None))


class ExportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.demo = build_demo(7)
        cls.clf = RoadClassifier(cls.demo["segments"])
        cls.clf.add_from_dicts(cls.demo["traversals"])
        cls.s2 = cls.clf.snapshot(cls.demo["as_of_2"])

    def test_geojson_valid(self):
        g = segments_geojson(self.s2, self.clf.segments)
        self.assertEqual(len(g["features"]), len(self.clf.segments))
        for f in g["features"]:
            self.assertEqual(f["geometry"]["type"], "LineString")
        json.dumps(g)
        h = hazards_geojson(self.s2, self.clf.segments)
        self.assertGreater(len(h["features"]), 0)
        for f in h["features"]:
            lon, lat = f["geometry"]["coordinates"]
            self.assertTrue(88.0 < lon < 89.0 and 22.0 < lat < 23.0)

    def test_point_along_endpoints_and_midpoint(self):
        coords = [(88.0, 22.0), (88.0, 22.01)]
        self.assertEqual(point_along(coords, 0, 100), (88.0, 22.0))
        self.assertAlmostEqual(point_along(coords, 50, 100)[1], 22.005, places=5)
        self.assertEqual(point_along(coords, 100, 100), (88.0, 22.01))

    def test_repair_list_order(self):
        rows = repair_rows(self.s2)
        self.assertEqual([r["rank"] for r in rows], list(range(1, len(rows) + 1)))
        levels = [r["alert_level"] for r in rows]
        self.assertEqual(levels, sorted(levels, key=lambda l: 0 if l == "immediate" else 1))
        imm = [r for r in rows if r["alert_level"] == "immediate"]
        self.assertEqual([r["priority_score"] for r in imm], sorted((r["priority_score"] for r in imm), reverse=True))
        self.assertEqual(len(alerts_json(self.s2)), len(imm))

    def test_ontology_links_resolve(self):
        o = ontology_objects(self.clf, self.s2)
        seg_ids = {s["segment_id"] for s in o["segments"]}
        self.assertTrue({h["segment_id"] for h in o["hazards"]} <= seg_ids)
        self.assertTrue({t["segment_id"] for t in o["traversals"]} <= seg_ids)
        self.assertTrue({a["segment_id"] for a in o["alerts"]} <= seg_ids)
        unit_ids = {u["unit_id"] for u in o["units"]}
        self.assertTrue({t["unit_id"] for t in o["traversals"]} <= unit_ids)
        self.assertEqual(len(o["traversals"]), len(self.demo["traversals"]))

    def test_write_all(self):
        with tempfile.TemporaryDirectory() as d:
            paths = write_all(self.clf, self.s2, d)
            for p in paths.values():
                self.assertTrue(Path(p).stat().st_size > 0)
            with open(paths["repair_list_csv"], newline="") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(rows[0]["rank"], "1")
            with open(paths["ontology_json"]) as f:
                json.load(f)


class DemoStoryTests(unittest.TestCase):
    """The simulated story must show up (seed 7). Other seeds are checked by a sweep in README."""

    @classmethod
    def setUpClass(cls):
        d = build_demo(7)
        c = RoadClassifier(d["segments"])
        c.add_from_dicts(d["traversals"])
        cls.s1, cls.s2 = c.snapshot(d["as_of_1"]), c.snapshot(d["as_of_2"])
        cls.events = diff_snapshots(cls.s1, cls.s2)

    def has(self, event, sid):
        return any(e["event"] == event and e["segment_id"] == sid for e in self.events)

    def test_story(self):
        self.assertTrue(self.has("repaired", "H00"))
        self.assertTrue(self.has("new_hazard", "H20"))
        self.assertTrue(self.has("new_hazard", "V11"))
        self.assertTrue(self.has("new_hazard", "H31"))
        self.assertTrue(self.has("stars_improved", "V03"))
        self.assertTrue(self.has("stars_dropped", "H10"))
        self.assertTrue(self.has("ambulance_access_changed", "V11"))
        self.assertEqual(self.s2["V11"]["ambulance"]["access"], "blocked")
        self.assertEqual(self.s2["V22"]["status"], "not_recently_audited")
        self.assertEqual(self.s2["H32"]["status"], "unsurveyed")
        self.assertEqual(len(self.s2["V02"]["rejected"]), 1)
        self.assertEqual(self.s2["V02"]["status"], "current")
        self.assertFalse(any(h["type"] == "pothole" and h["status"] == "active" for h in self.s2["H01"]["hazards"]))
        self.assertEqual(self.s2["H31"]["alert"]["level"], "immediate")


if __name__ == "__main__":
    unittest.main()
