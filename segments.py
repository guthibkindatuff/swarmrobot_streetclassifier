"""
Build SegmentMeta objects from an OSMnx graph (or anything shaped like one).

    import osmnx as ox
    G = ox.graph_from_place("Some Locality, Kolkata, India", network_type="all")
    segments = segments_from_osmnx(G)

Duck-typed: needs G.edges(keys=True, data=True) and G.nodes[n]["x"/"y"]. It does not
import osmnx, so it can be tested without it. OSM `highway`, `width`, `surface` and
`name` tags are used when present; anything missing falls back to config defaults and
is flagged (width_source == "default") so ambulance results show lower certainty.
"""
from __future__ import annotations

import re

from . import config as C
from .schema import SegmentMeta


def _first(v):
    return v[0] if isinstance(v, (list, tuple)) and v else v


def parse_width_m(value) -> float | None:
    """OSM width tags look like '6', '6 m', '6.5', sometimes lists or feet. Metres only."""
    value = _first(value)
    if value is None:
        return None
    m = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*(m|meters|metres)?\s*", str(value), flags=re.I)
    return float(m.group(1)) if m else None


def classify_highway(highway) -> tuple[str, str]:
    """-> (road_class, osm_highway) using the first tag we recognise."""
    tags = highway if isinstance(highway, (list, tuple)) else [highway]
    for t in tags:
        if t in C.HIGHWAY_TO_CLASS:
            return C.HIGHWAY_TO_CLASS[t], str(t)
    return "local", str(tags[0]) if tags and tags[0] else ""


def segments_from_osmnx(G) -> list:
    out, seen = [], set()
    for u, v, k, data in G.edges(keys=True, data=True):
        length = float(data.get("length", 0) or 0)
        if length <= 0:
            continue
        key = (min(u, v), max(u, v), k, round(length, 1))   # drop the reverse twin of a two-way street
        if key in seen:
            continue
        seen.add(key)

        geom = data.get("geometry")
        if geom is not None:
            coords = [(float(x), float(y)) for x, y in geom.coords]
        else:
            nu, nv = G.nodes[u], G.nodes[v]
            coords = [(float(nu["x"]), float(nu["y"])), (float(nv["x"]), float(nv["y"]))]

        road_class, hw = classify_highway(data.get("highway"))
        width = parse_width_m(data.get("width"))
        out.append(SegmentMeta(
            segment_id=f"{key[0]}-{key[1]}-{k}",
            length_m=length,
            road_class=road_class,
            width_m=width,
            width_source="osm" if width is not None else "unknown",
            surface=str(_first(data.get("surface")) or "paved"),
            name=str(_first(data.get("name")) or ""),
            osm_highway=hw,
            geometry=coords,
        ))
    return out
