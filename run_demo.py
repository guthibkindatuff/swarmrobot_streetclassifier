"""
Run the two-survey demo:   python -m roadclass.run_demo [outdir] [seed]

Simulated robots survey a toy grid twice, a week apart. Prints what changed between
surveys and writes GeoJSON / CSV / JSON outputs.
"""
from __future__ import annotations

import sys

from . import config as C
from .classify import RoadClassifier, diff_snapshots
from .demo_data import build_demo
from .export import write_all, repair_rows


def main(outdir="out", seed=7):
    demo = build_demo(seed)
    clf = RoadClassifier(demo["segments"])
    clf.add_from_dicts(demo["traversals"])

    snap1 = clf.snapshot(demo["as_of_1"])
    snap2 = clf.snapshot(demo["as_of_2"])

    print(f"SIMULATED DATA | seed {seed} | {len(demo['segments'])} segments | "
          f"{len(demo['traversals'])} robot passes\n")

    print("=== Changes between survey 1 (2026-12-12) and survey 2 (2026-12-19) ===")
    for e in diff_snapshots(snap1, snap2):
        if e["event"] in ("first_survey",):
            continue
        print(f"  [{e['event']}] {e['detail']}")

    print("\n=== Ambulance access, survey 2 ===")
    for sid, a in snap2.items():
        if a["ambulance"]["access"] in ("blocked", "restricted"):
            print(f"  {sid} {a['ambulance']['access']}: {'; '.join(a['ambulance']['reasons'])}")

    print("\n=== Repair list (survey 2) ===")
    for r in repair_rows(snap2)[:10]:
        print(f"  #{r['rank']} [{r['alert_level']}] {r['segment_id']} {r['worst_group']} "
              f"{r['worst_group_stars']}* priority {r['priority_score']} :: {r['hazards'] or r['why'][:60]}")

    print("\n=== Coverage and data quality ===")
    status = {}
    for a in snap2.values():
        status[a["status"]] = status.get(a["status"], 0) + 1
    print("  status counts:", status)
    for sid, a in snap2.items():
        for rj in a["rejected"]:
            print(f"  rejected pass {rj['traversal_id']}: {rj['reason']}")
        if a["reaudit"]["score"] >= 0.6:
            print(f"  re-audit suggested {sid} (score {a['reaudit']['score']}): {'; '.join(a['reaudit']['reasons'])}")

    paths = write_all(clf, snap2, outdir)
    write_all(clf, snap1, f"{outdir}/survey1")
    print("\nWrote:", ", ".join(p.split("/")[-1] for p in paths.values()), f"-> {outdir}/")
    return clf, snap1, snap2


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "out"
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 7
    main(out, seed)
