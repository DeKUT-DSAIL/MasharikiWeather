"""Lightweight unit tests for notebooks/coverage_utils.py."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pyproj import Transformer

NB_DIR = Path(__file__).resolve().parent.parent / "notebooks"
if str(NB_DIR) not in sys.path:
    sys.path.insert(0, str(NB_DIR))

import coverage_utils as cu  # noqa: E402


def _square_feature(name: str, lon0: float, lat0: float, size: float = 1.0, hole: bool = False) -> dict:
    ext = [
        [lon0, lat0],
        [lon0 + size, lat0],
        [lon0 + size, lat0 + size],
        [lon0, lat0 + size],
        [lon0, lat0],
    ]
    coords = [ext]
    if hole:
        pad = 0.25 * size
        coords.append([
            [lon0 + pad, lat0 + pad],
            [lon0 + size - pad, lat0 + pad],
            [lon0 + size - pad, lat0 + size - pad],
            [lon0 + pad, lat0 + size - pad],
            [lon0 + pad, lat0 + pad],
        ])
    return {"type": "Feature", "properties": {"NAME": name}, "geometry": {"type": "Polygon", "coordinates": coords}}


def test_nn_dist_km_equator_one_degree():
    st = pd.DataFrame({"lon": [0.0], "lat": [0.0]})
    d = cu.nn_dist_km(np.array([1.0, 0.0]), np.array([0.0, 0.0]), st)
    assert d[1] == pytest.approx(0.0, abs=1e-6)
    assert 111.0 < d[0] < 111.5


def test_nn_dist_km_empty_stations_returns_nan():
    empty = pd.DataFrame(columns=["lon", "lat"])
    d = cu.nn_dist_km(np.array([36.8, 37.0]), np.array([-1.3, 0.0]), empty)
    assert np.all(np.isnan(d))


def test_match_regions_interior_hole_and_snap():
    tf = Transformer.from_crs("EPSG:4326", "+proj=laea +lat_0=0 +lon_0=0 +datum=WGS84 +units=km", always_xy=True)
    regions = cu.parse_geojson_regions([_square_feature("Alpha", 0.0, 0.0, size=2.0, hole=True)], tf)
    # Inside ring (0.2, 0.2), inside hole (1.0, 1.0), just outside vertex (2.05, 0.02), far outside (5.0, 5.0)
    xs, ys = tf.transform([0.2, 1.0, 2.05, 5.0], [0.2, 1.0, 0.02, 5.0])
    no_snap = cu.match_regions(xs, ys, regions, snap_km=0.0)
    assert list(no_snap) == ["Alpha", None, None, None]

    with_snap = cu.match_regions(xs, ys, regions, snap_km=15.0)
    assert with_snap[0] == "Alpha"
    assert with_snap[2] == "Alpha"
    assert with_snap[3] is None


def test_compute_radial_detachment_moves_outward():
    tf = Transformer.from_crs("EPSG:4326", "+proj=laea +lat_0=0 +lon_0=0 +datum=WGS84 +units=km", always_xy=True)
    feats = [
        _square_feature("Core", 0.0, 0.0, size=2.0),
        _square_feature("EastVoid", 2.0, 0.0, size=1.0),
        _square_feature("WestVoid", -1.0, 0.0, size=1.0),
    ]
    regions = cu.parse_geojson_regions(feats, tf)
    shifts = cu.compute_radial_detachment(["EastVoid", "WestVoid"], regions, push_frac=0.03)
    assert set(shifts.keys()) == {"EastVoid", "WestVoid"}
    assert shifts["EastVoid"][0] > 0
    assert shifts["WestVoid"][0] < 0
    assert all(np.isfinite(v) for pair in shifts.values() for v in pair)


def test_count_stations_in_grid():
    lon_edges = np.array([36.0, 36.25, 36.5])
    lat_edges = np.array([-1.5, -1.25, -1.0])
    st = pd.DataFrame({"lon": [36.1, 36.15, 36.4], "lat": [-1.4, -1.3, -1.1]})
    counts = cu.count_stations_in_grid(st, lon_edges, lat_edges)
    assert counts.shape == (2, 2)
    assert counts[0, 0] == 2
    assert counts[1, 1] == 1
    assert counts.sum() == 3


def test_environment_watermark_shape():
    wm = cu.environment_watermark()
    assert list(wm.columns) == ["Component", "Version / Value"]
    assert "masharikiweather" in set(wm["Component"])


def test_auto_label_distance_hotspots_unique_regions():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    gxx, gyy = np.meshgrid(np.linspace(0, 600, 7), np.linspace(0, 600, 7))
    dist = np.full_like(gxx, 50.0)
    regions = np.full(gxx.shape, "RegionB", dtype=object)
    # Two far-apart peaks in the same region ("RegionA") plus a lower peak in "RegionB"
    regions[:, :4] = "RegionA"
    dist[0, 0] = 250.0
    dist[6, 0] = 220.0
    dist[3, 6] = 150.0

    fig, ax = plt.subplots()
    peaks = cu.auto_label_distance_hotspots(ax, gxx, gyy, dist, regions, n_peaks=3, min_sep_km=100.0)
    plt.close(fig)

    names = [p[0] for p in peaks]
    assert len(names) == len(set(names)), f"Duplicate region labels found: {names}"
    assert names[:2] == ["RegionA", "RegionB"]
