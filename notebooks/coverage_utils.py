"""
Reusable, 100% data-driven geospatial and cartographic utilities for
MasharikiWeather station coverage and ERA5/IMERG grid-gap notebooks.

Supports both continental Africa analysis and any single-country
Administrative Level 1 (first-level sub-national) deep-dive (e.g., Kenya
'KEN', Ghana 'GHA', Tanzania 'TZA', Nigeria 'NGA') using pinned external
boundary releases and automatic equal-area projections.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import xarray as xr
from matplotlib.collections import PolyCollection
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, PathPatch
from matplotlib.path import Path as MplPath
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
from pyproj import Geod, Transformer
from scipy.spatial import cKDTree

import masharikiweather as mw
from masharikiweather import SpatialBoundingBox
from masharikiweather.extract.apis.credentials import CredentialsError
from masharikiweather.extract.apis.era5 import DEFAULT_GOOGLE_ARCO_URL
from masharikiweather.extract.apis.ghcnd import GHCNDaily
from masharikiweather.extract.apis.tahmo import TAHMOExtractor

# ---------------------------------------------------------------------
# Pinned Immutable External Boundary Releases (Reproducibility)
# ---------------------------------------------------------------------
NE_50M_PINNED_URL = (
    "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/"
    "v5.1.2/geojson/ne_50m_admin_0_countries.geojson"
)
GB_SNAPSHOT_BASE = (
    "https://www.geoboundaries.org/data/snapshots/"
    "1c423398df24ddf6e730b116567d2181c9782778d0459c3f3b76ca2f9f12b6bc/gbOpen"
)
AFRICA_ISLAND_ISO2 = {"MU", "SC"}  # Mauritius & Seychelles
AFRICA_FULL_BBOX = SpatialBoundingBox(lat_min=-36.0, lat_max=38.0, lon_min=-26.0, lon_max=64.0)

GEOD = Geod(ellps="WGS84")

# Colorblind-safe cartographic palette
PALETTE: Dict[str, str] = {
    "ghcn": "#1B6CA8",
    "ghcn_bright": "#38A3E8",
    "tahmo": "#E85D04",
    "tahmo_bright": "#FF7B1C",
    "void": "#5A5260",
    "void_hatch": "#D8CFD8",
    "void_border": "#2F2933",
    "sparse": "#C9CCD6",
    "land": "#F5F2EB",
    "land_muted": "#EDEAE2",
    "border": "#8C8A84",
    "ocean": "#F7FAFC",
    "grid": "#D9E1E8",
    "alert": "#9B2C3E",
    "ink": "#1E2229",
    "muted": "#5C6370",
}

DESERT_CMAP = LinearSegmentedColormap.from_list(
    "desert", ["#F8F6F0", "#E2E6EC", "#A9B2C3", "#6E6F89", "#40374F", "#1C1524"]
)
PRCP_CMAP = LinearSegmentedColormap.from_list(
    "era5_prcp", ["#F7F6F1", "#DCEEE8", "#8ED0C9", "#3D98B4", "#1E5F8F", "#0E2D54"]
)
OCC_CMAP = ListedColormap(["#E9ECEF", "#F28C38", PALETTE["ghcn"]])


# ---------------------------------------------------------------------
# 1. Environment Watermark & Provenance Tracking
# ---------------------------------------------------------------------
def configure_matplotlib() -> None:
    """Apply consistent journal-grade Matplotlib styling."""
    plt.rcParams.update({
        "figure.facecolor": "white",
        "font.sans-serif": ["DejaVu Sans", "Arial"],
        "savefig.bbox": "tight",
        "pdf.fonttype": 42,
    })


def environment_watermark() -> pd.DataFrame:
    """Return a concise software-environment watermark table for reproducibility."""
    pkgs = ["masharikiweather", "numpy", "pandas", "scipy", "pyproj", "xarray", "matplotlib"]
    versions = {}
    for p in pkgs:
        try:
            versions[p] = importlib.metadata.version(p)
        except importlib.metadata.PackageNotFoundError:
            versions[p] = "not installed"
    rows = [
        {"Component": "Run UTC Timestamp", "Version / Value": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")},
        {"Component": "Python / Platform", "Version / Value": f"{platform.python_version()} ({platform.system()} {platform.machine()})"},
        *[{"Component": k, "Version / Value": v} for k, v in versions.items()],
    ]
    return pd.DataFrame(rows)


def _file_sha256_short(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fp:
        for chunk in iter(lambda: fp.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()[:12]


def fetch_station_catalog(
    *,
    bbox: SpatialBoundingBox = AFRICA_FULL_BBOX,
    ghcn_cache: Path,
    env_file: Path,
    active_year: int = 2024,
    extra_tahmo_paths: Sequence[Path] = (),
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Pull GHCN-Daily and TAHMO station metadata via MasharikiWeather with graceful
    credential handling and an explicit Data Provenance Manifest.
    """
    prov_rows: List[Dict[str, Any]] = []

    # 1. NOAA GHCN-Daily (public S3 Open Data, no API key required)
    ghcn_raw = GHCNDaily.get_stations(bounds=bbox, cache_dir=str(ghcn_cache), include_inventory=True)
    ghcn_df = pd.DataFrame({
        "station_id": ghcn_raw["ID"].astype(str),
        "network": "GHCN-Daily",
        "lat": pd.to_numeric(ghcn_raw["LAT"], errors="coerce"),
        "lon": pd.to_numeric(ghcn_raw["LON"], errors="coerce"),
        "is_active": pd.to_numeric(ghcn_raw["data_end_year"], errors="coerce").fillna(0) >= active_year,
    })
    prov_rows.append({
        "Source": "NOAA GHCN-Daily (MasharikiWeather)",
        "Status": "Loaded (public S3)",
        "Stations": len(ghcn_df),
        "Notes": f"Active defined as data_end_year >= {active_year}",
    })

    # 2. Live TAHMO API (gracefully degrades if .env credentials are absent)
    tahmo_parts: List[pd.DataFrame] = []
    try:
        tahmo_raw = TAHMOExtractor(env_file=env_file).get_stations(bbox=bbox)
        t_live = pd.DataFrame({
            "station_id": tahmo_raw["station_code"].astype(str),
            "network": "TAHMO",
            "lat": pd.to_numeric(tahmo_raw["lat"], errors="coerce"),
            "lon": pd.to_numeric(tahmo_raw["lon"], errors="coerce"),
            "is_active": pd.to_numeric(tahmo_raw["status"], errors="coerce").fillna(0) == 1,
        })
        tahmo_parts.append(t_live)
        prov_rows.append({
            "Source": "TAHMO DataHub API (MasharikiWeather)",
            "Status": "Loaded (.env credentials)",
            "Stations": len(t_live),
            "Notes": "Scoped to countries authorized on active API key",
        })
    except (CredentialsError, ValueError, RuntimeError) as exc:
        prov_rows.append({
            "Source": "TAHMO DataHub API (MasharikiWeather)",
            "Status": "Skipped (no credentials / offline)",
            "Stations": 0,
            "Notes": f"Configure TAHMO_API_KEY in .env (see docs/credentials.md): {type(exc).__name__}",
        })

    # 3. Optional local supplementary TAHMO registries (explicitly logged in provenance)
    for extra_path in extra_tahmo_paths:
        if not extra_path.exists():
            prov_rows.append({
                "Source": f"Local supplement: {extra_path.name}",
                "Status": "Not present (skipped)",
                "Stations": 0,
                "Notes": "Optional local file (gitignored); live API data used instead",
            })
            continue
        ext = (pd.read_parquet(extra_path) if extra_path.suffix == ".parquet" else pd.read_csv(extra_path)).reset_index()
        cols = {c.lower(): c for c in ext.columns}
        if "network" in cols:
            ext = ext[ext[cols["network"]].astype(str).str.lower().str.contains("tahmo")]
        id_col = next((cols[k] for k in ("station_id", "station_code", "station", "code", "id") if k in cols), None)
        lat_col = next((cols[k] for k in ("latitude", "lat") if k in cols), None)
        lon_col = next((cols[k] for k in ("longitude", "lon", "lng") if k in cols), None)
        if id_col and lat_col and lon_col and len(ext):
            act_col = next((cols[k] for k in ("is_active", "status") if k in cols), None)
            is_act = (pd.to_numeric(ext[act_col], errors="coerce").fillna(1) == 1) if act_col else True
            t_ext = pd.DataFrame({
                "station_id": ext[id_col].astype(str),
                "network": "TAHMO",
                "lat": pd.to_numeric(ext[lat_col], errors="coerce"),
                "lon": pd.to_numeric(ext[lon_col], errors="coerce"),
                "is_active": is_act,
            })
            tahmo_parts.append(t_ext)
            prov_rows.append({
                "Source": f"Local supplement: {extra_path.name}",
                "Status": f"Loaded (sha256:{_file_sha256_short(extra_path)})",
                "Stations": len(t_ext),
                "Notes": "Merged & deduplicated with live TAHMO API",
            })

    if tahmo_parts:
        tahmo_df = pd.concat(tahmo_parts, ignore_index=True).drop_duplicates(subset="station_id", keep="first")
    else:
        tahmo_df = pd.DataFrame(columns=["station_id", "network", "lat", "lon", "is_active"])

    combined = pd.concat([ghcn_df, tahmo_df], ignore_index=True).dropna(subset=["lat", "lon"]).reset_index(drop=True)
    return combined, pd.DataFrame(prov_rows)


# ---------------------------------------------------------------------
# 2. Equal-Area Geometry, Spatial Matching & Distance Grids
# ---------------------------------------------------------------------
def _compound_path(polys_xy: Sequence[Tuple[np.ndarray, List[np.ndarray]]]) -> MplPath:
    verts, codes = [], []
    for ext, holes in polys_xy:
        for ring, cw in [(ext, False), *[(h, True) for h in holes]]:
            pts = ring if np.allclose(ring[0], ring[-1]) else np.vstack([ring, ring[0]])
            if (0.5 * np.sum(pts[:-1, 0] * pts[1:, 1] - pts[1:, 0] * pts[:-1, 1]) < 0) != cw:
                pts = pts[::-1]
            c = np.full(len(pts), MplPath.LINETO, dtype=np.uint8)
            c[0], c[-1] = MplPath.MOVETO, MplPath.CLOSEPOLY
            verts.append(pts)
            codes.append(c)
    return MplPath(np.vstack(verts), np.concatenate(codes))


def parse_geojson_regions(
    features: Sequence[dict],
    transformer: Transformer,
    name_keys: Tuple[str, ...] = ("NAME", "ADMIN", "shapeName"),
) -> List[dict]:
    """Project GeoJSON Polygon/MultiPolygon features to equal-area km with exact WGS-84 areas."""
    regions = []
    for f in features:
        props, g = f["properties"], f["geometry"]
        name = next((props[k] for k in name_keys if props.get(k)), "Unknown")
        raw_p = [g["coordinates"]] if g["type"] == "Polygon" else g["coordinates"]
        polys_ll = [(np.asarray(poly[0], float), [np.asarray(h, float) for h in poly[1:]]) for poly in raw_p]
        polys_xy = [
            (
                np.column_stack(transformer.transform(e[:, 0], e[:, 1])),
                [np.column_stack(transformer.transform(h[:, 0], h[:, 1])) for h in hs],
            )
            for e, hs in polys_ll
        ]
        area_km2 = sum(
            max(
                abs(GEOD.polygon_area_perimeter(e[:, 0], e[:, 1])[0])
                - sum(abs(GEOD.polygon_area_perimeter(h[:, 0], h[:, 1])[0]) for h in hs),
                0.0,
            )
            for e, hs in polys_ll
        ) / 1e6
        main_ext = max(
            (e for e, _ in polys_xy),
            key=lambda a: abs(0.5 * np.sum(a[:-1, 0] * a[1:, 1] - a[1:, 0] * a[:-1, 1])),
        )
        all_xy = np.vstack([e for e, _ in polys_xy])
        all_ll = np.vstack([e for e, _ in polys_ll])
        regions.append({
            "name": name,
            "area_km2": area_km2,
            "cx": float(main_ext[:, 0].mean()),
            "cy": float(main_ext[:, 1].mean()),
            "bbox": (float(all_xy[:, 0].min()), float(all_xy[:, 1].min()), float(all_xy[:, 0].max()), float(all_xy[:, 1].max())),
            "bbox_ll": (float(all_ll[:, 0].min()), float(all_ll[:, 1].min()), float(all_ll[:, 0].max()), float(all_ll[:, 1].max())),
            "path": _compound_path(polys_xy),
            "polys": polys_xy,
            "ext_paths": [MplPath(e) for e, _ in polys_xy],
            "hole_paths": [MplPath(h) for _, hs in polys_xy for h in hs],
        })
    return regions


def load_africa_context(cache_dir: Path) -> Dict[str, Any]:
    """Load & cache pinned Natural Earth v5.1.2 50m Africa boundaries projected to Africa LAEA."""
    laea = "+proj=laea +lat_0=2 +lon_0=18 +datum=WGS84 +units=km"
    to_xy = Transformer.from_crs("EPSG:4326", laea, always_xy=True)
    from_xy = Transformer.from_crs(laea, "EPSG:4326", always_xy=True)

    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / "africa_countries_50m.geojson"
    if not path.exists() or not AFRICA_ISLAND_ISO2.issubset(
        {f["properties"].get("ISO_A2") for f in json.loads(path.read_text("utf-8"))["features"]}
    ):
        feats = [
            f
            for f in requests.get(NE_50M_PINNED_URL, timeout=45).json()["features"]
            if f["properties"].get("CONTINENT") == "Africa" or f["properties"].get("ISO_A2") in AFRICA_ISLAND_ISO2
        ]
        path.write_text(json.dumps({"type": "FeatureCollection", "features": feats}), encoding="utf-8")
    else:
        feats = json.loads(path.read_text("utf-8"))["features"]

    regions = parse_geojson_regions(feats, to_xy, name_keys=("NAME", "ADMIN"))
    boxes = np.array([r["bbox"] for r in regions])
    return {
        "label": "Africa",
        "unit": "territories",
        "unit_singular": "territory",
        "regions": regions,
        "by_name": {r["name"]: r for r in regions},
        "boxes": boxes,
        "to_xy": to_xy,
        "from_xy": from_xy,
        "lon_step": 15,
        "lat_step": 15,
        "scale_km": 1000,
        "density_area": 100_000.0,
        "density_label": "100k km²",
        "boundary_source": "Natural Earth 50m (v5.1.2)",
    }


def load_country_context(country_name: str, iso3: str, cache_dir: Path) -> Dict[str, Any]:
    """
    Load & cache pinned geoBoundaries Administrative Level 1 polygons for any
    country (e.g. 'KEN', 'GHA', 'TZA') and automatically center a local Lambert
    Azimuthal Equal-Area projection on it.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    iso3_u = iso3.strip().upper()
    # Reuse kenya_counties.geojson when KEN so existing cache works seamlessly
    cache_name = "kenya_counties.geojson" if iso3_u == "KEN" else f"{iso3_u.lower()}_adm1.geojson"
    path = cache_dir / cache_name
    pinned_url = f"{GB_SNAPSHOT_BASE}/{iso3_u}/ADM1/geoBoundaries-{iso3_u}-ADM1_simplified.geojson"

    if not path.exists():
        resp = requests.get(pinned_url, timeout=30)
        if resp.status_code != 200:
            meta = requests.get(f"https://www.geoboundaries.org/api/current/gbOpen/{iso3_u}/ADM1/", timeout=20).json()
            resp = requests.get(meta["simplifiedGeometryGeoJSON"], timeout=30)
        resp.raise_for_status()
        path.write_bytes(resp.content)

    feats = json.loads(path.read_text("utf-8"))["features"]
    # Compute country geographic center from raw lon/lat coordinates
    all_lons, all_lats = [], []
    for f in feats:
        g = f["geometry"]
        polys = [g["coordinates"]] if g["type"] == "Polygon" else g["coordinates"]
        for poly in polys:
            arr = np.asarray(poly[0], float)
            all_lons.append(arr[:, 0])
            all_lats.append(arr[:, 1])
    lon_min, lon_max = float(np.concatenate(all_lons).min()), float(np.concatenate(all_lons).max())
    lat_min, lat_max = float(np.concatenate(all_lats).min()), float(np.concatenate(all_lats).max())
    lat0, lon0 = round(0.5 * (lat_min + lat_max), 2), round(0.5 * (lon_min + lon_max), 2)

    laea = f"+proj=laea +lat_0={lat0} +lon_0={lon0} +datum=WGS84 +units=km"
    to_xy = Transformer.from_crs("EPSG:4326", laea, always_xy=True)
    from_xy = Transformer.from_crs(laea, "EPSG:4326", always_xy=True)

    regions = parse_geojson_regions(feats, to_xy, name_keys=("shapeName", "NAME", "ADMIN"))
    boxes = np.array([r["bbox"] for r in regions])
    span_km = max(boxes[:, 2].max() - boxes[:, 0].min(), boxes[:, 3].max() - boxes[:, 1].min())
    scale_km = 200 if span_km >= 750 else (100 if span_km >= 350 else 50)
    unit = "counties" if iso3_u == "KEN" else "regions"
    return {
        "label": country_name,
        "iso3": iso3_u,
        "unit": unit,
        "unit_singular": "county" if iso3_u == "KEN" else "region",
        "regions": regions,
        "by_name": {r["name"]: r for r in regions},
        "boxes": boxes,
        "bbox_ll": (lon_min, lat_min, lon_max, lat_max),
        "to_xy": to_xy,
        "from_xy": from_xy,
        "lon_step": 2 if (lon_max - lon_min) >= 4 else 1,
        "lat_step": 2 if (lat_max - lat_min) >= 4 else 1,
        "scale_km": scale_km,
        "density_area": 10_000.0,
        "density_label": "10k km²",
        "boundary_source": f"geoBoundaries Administrative Level 1 ({iso3_u})",
    }


def match_regions(x_km: np.ndarray, y_km: np.ndarray, regions: Sequence[dict], snap_km: float = 0.0) -> np.ndarray:
    """Assign projected (x, y) coordinates to enclosing polygons with optional coastal/border snapping."""
    x_km = np.asarray(x_km, dtype=float)
    y_km = np.asarray(y_km, dtype=float)
    pts = np.column_stack([x_km, y_km])
    out = np.full(len(pts), None, dtype=object)
    for r in regions:
        x0, y0, x1, y1 = r["bbox"]
        cand = np.where((out == None) & (x_km >= x0) & (x_km <= x1) & (y_km >= y0) & (y_km <= y1))[0]  # noqa: E711
        if not len(cand):
            continue
        inside = np.logical_or.reduce([ep.contains_points(pts[cand]) for ep in r["ext_paths"]])
        if inside.any() and r["hole_paths"]:
            inside &= ~np.logical_or.reduce([hp.contains_points(pts[cand]) for hp in r["hole_paths"]])
        out[cand[inside]] = r["name"]
    if snap_km > 0 and (out == None).any():  # noqa: E711
        miss = np.where(out == None)[0]  # noqa: E711
        b_pts = np.vstack([e for r in regions for e, _ in r["polys"]])
        b_names = [r["name"] for r in regions for e, _ in r["polys"] for _ in range(len(e))]
        d, idx = cKDTree(b_pts).query(pts[miss], k=1)
        for m_i, dist, b_i in zip(miss, d, idx):
            if dist <= snap_km:
                out[m_i] = b_names[b_i]
    return out


def nn_dist_km(glons: np.ndarray, glats: np.ndarray, st_df: pd.DataFrame) -> np.ndarray:
    """Exact great-circle distance (km) from each grid cell to the nearest station."""
    if len(st_df) == 0:
        return np.full(len(glons), np.nan)

    def _xyz(lo, la):
        lo, la = np.deg2rad(lo), np.deg2rad(la)
        return np.column_stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)])

    chord, _ = cKDTree(_xyz(st_df["lon"].to_numpy(), st_df["lat"].to_numpy())).query(_xyz(glons, glats), k=1)
    return 6371.0088 * 2.0 * np.arcsin(np.clip(chord / 2.0, 0.0, 1.0))


def run_spatial_audit(
    ctx: Dict[str, Any],
    raw_stations: pd.DataFrame,
    *,
    grid_step_km: float,
    snap_km: float,
    audit_csv: Optional[Path] = None,
) -> Dict[str, Any]:
    """Clip stations to context polygons, compute nearest-station distance grids, and build audit DataFrame."""
    cand = raw_stations
    if "bbox_ll" in ctx:
        lo0, la0, lo1, la1 = ctx["bbox_ll"]
        cand = raw_stations[raw_stations["lat"].between(la0 - 0.5, la1 + 0.5) & raw_stations["lon"].between(lo0 - 0.5, lo1 + 0.5)].copy()

    sx, sy = ctx["to_xy"].transform(cand["lon"].to_numpy(), cand["lat"].to_numpy())
    matched = cand.assign(x_km=sx, y_km=sy, region=match_regions(sx, sy, ctx["regions"], snap_km=snap_km))
    matched = matched[matched["region"].notna()].reset_index(drop=True)

    g_all = matched[matched["network"] == "GHCN-Daily"]
    t_all = matched[matched["network"] == "TAHMO"]
    active = matched[matched["is_active"]]
    g_act, t_act = g_all[g_all["is_active"]], t_all[t_all["is_active"]]

    boxes = ctx["boxes"]
    margin = grid_step_km * 2.0
    gxx, gyy = np.meshgrid(
        np.arange(boxes[:, 0].min() - margin, boxes[:, 2].max() + margin, grid_step_km),
        np.arange(boxes[:, 1].min() - margin, boxes[:, 3].max() + margin, grid_step_km),
    )
    grid_reg = match_regions(gxx.ravel(), gyy.ravel(), ctx["regions"], snap_km=0.0)
    land_idx = np.where(grid_reg != None)[0]  # noqa: E711
    land_lons, land_lats = ctx["from_xy"].transform(gxx.ravel()[land_idx], gyy.ravel()[land_idx])

    d_ghcn_all = nn_dist_km(land_lons, land_lats, g_all)
    d_ghcn_act = nn_dist_km(land_lons, land_lats, g_act)
    d_tahmo_act = nn_dist_km(land_lons, land_lats, t_act)
    d_comb_act = nn_dist_km(land_lons, land_lats, active)

    dist_grid = np.full(gxx.shape, np.nan)
    dist_grid.ravel()[land_idx] = d_comb_act

    dens_unit = ctx["density_area"]
    audit = pd.DataFrame([
        {
            "region": r["name"],
            "area_km2": round(r["area_km2"]),
            "ghcnd_active": (ga := int((g_act["region"] == r["name"]).sum())),
            "tahmo_active": (ta := int((t_act["region"] == r["name"]).sum())),
            "total_active": (tot := ga + ta),
            "density": round(tot / r["area_km2"] * dens_unit, 2),
            "tier": "Zero Active" if tot == 0 else ("Critically Sparse" if (tot / r["area_km2"] * dens_unit) < 1.0 else "Monitored"),
        }
        for r in ctx["regions"]
    ]).sort_values(["total_active", "area_km2"], ascending=[True, False]).reset_index(drop=True)

    if audit_csv is not None:
        audit.to_csv(audit_csv, index=False)

    return {
        "stations": matched, "active": active,
        "g_all": g_all, "t_all": t_all, "g_act": g_act, "t_act": t_act,
        "gxx": gxx, "gyy": gyy, "dist_grid": dist_grid, "region_grid": grid_reg.reshape(gxx.shape),
        "d_ghcn_all": d_ghcn_all, "d_ghcn_act": d_ghcn_act, "d_tahmo_act": d_tahmo_act, "d_comb_act": d_comb_act,
        "audit": audit,
        "tier_of": dict(zip(audit["region"], audit["tier"])),
        "counts_of": dict(zip(audit["region"], audit["total_active"])),
        "zero_regions": audit.loc[audit["total_active"] == 0, "region"].tolist(),
        "sparse_regions": audit.loc[audit["tier"] == "Critically Sparse", "region"].tolist(),
    }


# ---------------------------------------------------------------------
# 3. Data-Driven Cartographic Layout Helpers (Zero Hand-Coding)
# ---------------------------------------------------------------------
def frame_context(ax, ctx: Dict[str, Any], pad_km: float) -> None:
    ax.set_facecolor(PALETTE["ocean"])
    lo0, la0, lo1, la1 = ctx.get("bbox_ll", (-25.0, -38.0, 60.0, 40.0))
    for lon in range(int(np.floor(lo0)) - 2, int(np.ceil(lo1)) + 3, ctx["lon_step"]):
        la = np.linspace(la0 - 2, la1 + 2, 120)
        ax.plot(*ctx["to_xy"].transform(np.full_like(la, lon), la), color=PALETTE["grid"], lw=0.5, ls="--", zorder=0)
    for lat in range(int(np.floor(la0)) - 2, int(np.ceil(la1)) + 3, ctx["lat_step"]):
        lo = np.linspace(lo0 - 2, lo1 + 2, 120)
        ax.plot(*ctx["to_xy"].transform(lo, np.full_like(lo, lat)), color=PALETTE["grid"], lw=0.5, ls="--", zorder=0)
    boxes = ctx["boxes"]
    ax.set(
        xlim=(boxes[:, 0].min() - pad_km, boxes[:, 2].max() + pad_km),
        ylim=(boxes[:, 1].min() - pad_km, boxes[:, 3].max() + pad_km),
        aspect="equal", xticks=[], yticks=[],
    )
    for sp in ax.spines.values():
        sp.set_edgecolor("#D5DCE4")


def add_scale_bar(ax, length_km: int, x_frac: float = 0.045, y_frac: float = 0.045) -> None:
    xlim, ylim = ax.get_xlim(), ax.get_ylim()
    x0 = xlim[0] + x_frac * (xlim[1] - xlim[0])
    y0 = ylim[0] + y_frac * (ylim[1] - ylim[0])
    ax.plot([x0, x0 + length_km], [y0, y0], color=PALETTE["ink"], lw=2.2, zorder=20)
    ax.text(x0 + 0.5 * length_km, y0 + 0.012 * (ylim[1] - ylim[0]), f"{length_km:,} km", ha="center", fontsize=8.5, fontweight="bold", zorder=20)


def plot_dots(ax, g_df: pd.DataFrame, t_df: pd.DataFrame, sg: float = 11, st: float = 12, dark: bool = False) -> None:
    if len(g_df):
        ax.scatter(g_df["x_km"], g_df["y_km"], s=sg, c=PALETTE["ghcn_bright"] if dark else PALETTE["ghcn"],
                   edgecolors="#0B253A" if dark else "white", lw=0.3, alpha=0.92, zorder=7)
    if len(t_df):
        ax.scatter(t_df["x_km"], t_df["y_km"], s=st, c=PALETTE["tahmo_bright"] if dark else PALETTE["tahmo"],
                   edgecolors="#4A1A00" if dark else "white", lw=0.3, alpha=0.94, zorder=8)


def auto_annotate_regions(
    ax,
    names: Sequence[str],
    counts_map: Dict[str, int],
    by_name: Dict[str, dict],
    all_regions: Sequence[dict],
    *,
    max_labels: int = 8,
    min_area_km2: float = 0.0,
) -> None:
    """Place non-overlapping side-margin callouts purely from region geometry and active counts."""
    selected = [by_name[n] for n in names if n in by_name and by_name[n]["area_km2"] >= min_area_km2]
    selected = sorted(selected, key=lambda r: (counts_map.get(r["name"], 0), -r["area_km2"]))[:max_labels]
    if not selected:
        return

    xlim, ylim = ax.get_xlim(), ax.get_ylim()
    xr_span, yr_span = xlim[1] - xlim[0], ylim[1] - ylim[0]
    boxes = np.array([r["bbox"] for r in all_regions])
    land_cx = float(np.mean([boxes[:, 0].min(), boxes[:, 2].max()]))

    left_grp = sorted([r for r in selected if r["cx"] < land_cx], key=lambda r: r["cy"], reverse=True)
    right_grp = sorted([r for r in selected if r["cx"] >= land_cx], key=lambda r: r["cy"], reverse=True)
    min_dy, y_top, y_bot = 0.095 * yr_span, ylim[1] - 0.16 * yr_span, ylim[0] + 0.14 * yr_span

    for side, grp in (("left", left_grp), ("right", right_grp)):
        if not grp:
            continue
        tx = (xlim[0] + 0.11 * xr_span) if side == "left" else (xlim[1] - 0.11 * xr_span)
        ys = [float(np.clip(r["cy"], y_bot, y_top)) for r in grp]
        for _ in range(12):
            for i in range(1, len(ys)):
                if ys[i - 1] - ys[i] < min_dy:
                    mid = 0.5 * (ys[i - 1] + ys[i])
                    ys[i - 1], ys[i] = min(y_top, mid + 0.52 * min_dy), max(y_bot, mid - 0.52 * min_dy)
            for i in range(1, len(ys)):
                if ys[i - 1] - ys[i] < min_dy:
                    ys[i] = ys[i - 1] - min_dy
        for r, ty in zip(grp, ys):
            n_act = int(counts_map.get(r["name"], 0))
            is_zero = n_act == 0
            ax.annotate(
                f"{r['name']}\n({n_act} active)", xy=(r["cx"], r["cy"]), xytext=(tx, ty),
                ha="center", va="center", fontsize=7.9, fontweight="bold" if is_zero else "normal",
                color=PALETTE["void_border"] if is_zero else PALETTE["ink"],
                bbox=dict(boxstyle="round,pad=0.22", fc="#FAF8FB" if is_zero else "#F4F5F8",
                          ec=PALETTE["void"] if is_zero else "#8C92A4", lw=0.85, alpha=0.96),
                arrowprops=dict(arrowstyle="-|>", color=PALETTE["void"] if is_zero else "#7C8294", lw=0.85, shrinkB=4),
                zorder=15,
            )


def auto_label_distance_hotspots(
    ax, gxx: np.ndarray, gyy: np.ndarray, dist_grid: np.ndarray, region_grid: np.ndarray, *, n_peaks: int = 5, min_sep_km: float = 1200.0
) -> List[Tuple[str, float, float, float]]:
    """Discover deepest distinct-region coverage gaps via non-maximum suppression on the distance grid."""
    work = np.where(np.isfinite(dist_grid), dist_grid, -1.0).copy()
    peaks: List[Tuple[str, float, float, float]] = []
    for _ in range(n_peaks):
        idx = int(np.argmax(work))
        val = float(work.ravel()[idx])
        if val <= 0:
            break
        r_i, c_i = np.unravel_index(idx, work.shape)
        px, py = float(gxx[r_i, c_i]), float(gyy[r_i, c_i])
        reg_name = str(region_grid[r_i, c_i] or "")
        peaks.append((reg_name, px, py, val))
        work[np.hypot(gxx - px, gyy - py) < min_sep_km] = -1.0
        if reg_name:
            work[region_grid == reg_name] = -1.0
    for reg_name, px, py, val in peaks:
        ax.text(
            px, py, f"{reg_name}\n({val:.0f} km)", ha="center", va="center", fontsize=7.8, fontweight="bold",
            color="#F8F3F5", bbox=dict(boxstyle="round,pad=0.22", fc="#1C1524", ec="#D8C2CA", lw=0.6, alpha=0.80), zorder=14,
        )
    return peaks


def compute_radial_detachment(
    target_names: Sequence[str], all_regions: Sequence[dict], *, push_frac: float = 0.03
) -> Dict[str, Tuple[float, float]]:
    """Subtle uniform outward 3D lift (~3% of map span) keeping every piece inside the map silhouette."""
    target_set = set(target_names)
    core = [r for r in all_regions if r["name"] not in target_set]
    targets = [r for r in all_regions if r["name"] in target_set]
    if not targets:
        return {}
    boxes = np.array([r["bbox"] for r in all_regions])
    span = max(boxes[:, 2].max() - boxes[:, 0].min(), boxes[:, 3].max() - boxes[:, 1].min())
    base_push = push_frac * span
    ref = core if core else all_regions
    cx0 = float(np.average([r["cx"] for r in ref], weights=[r["area_km2"] for r in ref]))
    cy0 = float(np.average([r["cy"] for r in ref], weights=[r["area_km2"] for r in ref]))
    shifts = {}
    for r in targets:
        vx, vy = r["cx"] - cx0, r["cy"] - cy0
        u = np.array([vx, vy]) / max(np.hypot(vx, vy), 1.0)
        rx, ry = 0.5 * (r["bbox"][2] - r["bbox"][0]), 0.5 * (r["bbox"][3] - r["bbox"][1])
        boost = 1.25 if max(rx, ry) < 0.25 * base_push else 1.0
        shifts[r["name"]] = (float(u[0] * base_push * boost), float(u[1] * base_push * boost))
    return shifts


def save_fig(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"{stem}.{ext}", dpi=300)


# ---------------------------------------------------------------------
# 4. High-Level Publication Map Builders (Continent or Any Country)
# ---------------------------------------------------------------------
def plot_void_map(
    ctx: Dict[str, Any],
    res: Dict[str, Any],
    *,
    title: str,
    subtitle: str,
    threshold_km: float,
    out_dir: Path,
    stem: str,
    include_sparse_labels: bool = False,
    min_label_area_km2: float = 0.0,
    sg: float = 12,
    st: float = 13,
    kpi_loc: str = "top_right",
) -> plt.Figure:
    """Plot Map 1: Two-color active stations + somber hatched zero/sparse regions."""
    span = max(ctx["boxes"][:, 2].max() - ctx["boxes"][:, 0].min(), ctx["boxes"][:, 3].max() - ctx["boxes"][:, 1].min())
    fig, ax = plt.subplots(figsize=(11.4, 11.8))
    frame_context(ax, ctx, pad_km=0.14 * span)

    for r in ctx["regions"]:
        tier = res["tier_of"][r["name"]]
        if tier == "Zero Active":
            ax.add_patch(PathPatch(r["path"], fc=PALETTE["void"], ec=PALETTE["void_hatch"], lw=0.42, hatch="////", zorder=2))
            ax.add_patch(PathPatch(r["path"], fc="none", ec=PALETTE["void_border"], lw=0.95, zorder=3))
        elif tier == "Critically Sparse":
            ax.add_patch(PathPatch(r["path"], fc=PALETTE["sparse"], ec="#A2A7B5", lw=0.35, hatch="..", zorder=2))
            ax.add_patch(PathPatch(r["path"], fc="none", ec=PALETTE["border"], lw=0.6, zorder=3))
        else:
            ax.add_patch(PathPatch(r["path"], fc=PALETTE["land"], ec=PALETTE["border"], lw=0.6, zorder=2))

    plot_dots(ax, res["g_act"], res["t_act"], sg=sg, st=st)

    label_names = list(res["zero_regions"])
    if include_sparse_labels:
        top_sp = res["audit"].loc[res["audit"]["tier"] == "Critically Sparse"].sort_values("area_km2", ascending=False)["region"].head(5).tolist()
        label_names += top_sp
    auto_annotate_regions(ax, label_names, res["counts_of"], ctx["by_name"], ctx["regions"], max_labels=8, min_area_km2=min_label_area_km2)
    add_scale_bar(ax, ctx["scale_km"])

    ax.legend(
        handles=[
            Line2D([0], [0], marker="o", color="w", markerfacecolor=PALETTE["ghcn"], markersize=6.6, label=f"GHCN-Daily Active (n={len(res['g_act']):,})"),
            Line2D([0], [0], marker="o", color="w", markerfacecolor=PALETTE["tahmo"], markersize=6.4, label=f"TAHMO Active (n={len(res['t_act']):,})"),
            Patch(fc=PALETTE["void"], ec=PALETTE["void_hatch"], hatch="////", label=f"No Active Stations ({len(res['zero_regions'])} {ctx['unit']})"),
            Patch(fc=PALETTE["sparse"], ec="#A2A7B5", hatch="..", label=f"Sparsely Covered (<1 / {ctx['density_label']}; {len(res['sparse_regions'])} {ctx['unit']})"),
            Patch(fc=PALETTE["land"], ec=PALETTE["border"], label="Moderately / Well Covered"),
        ],
        loc="lower left", bbox_to_anchor=(0.025, 0.095), facecolor="white", edgecolor="#CBD5E1", fontsize=8.4, framealpha=0.96,
    )
    ky, kva = (0.975, "top") if kpi_loc == "top_right" else (0.03, "bottom")
    ax.text(
        0.975, ky,
        f"Active Stations: {len(res['active']):,}\nZero-Station {ctx['unit'].title()}: {len(res['zero_regions'])} / {len(ctx['regions'])}\n"
        f"Land > {int(threshold_km)} km to Stn: {100 * (res['d_comb_act'] > threshold_km).mean():.1f}%",
        transform=ax.transAxes, ha="right", va=kva, fontsize=8.5, linespacing=1.45,
        bbox=dict(boxstyle="round,pad=0.5", fc="white", ec="#CBD5E1", alpha=0.96), zorder=18,
    )
    ax.text(0.0, 1.045, title, transform=ax.transAxes, fontsize=14.0, fontweight="bold")
    ax.text(0.0, 1.015, subtitle, transform=ax.transAxes, fontsize=9.1, color=PALETTE["muted"])
    save_fig(fig, out_dir, stem)
    return fig


def plot_distance_map(
    ctx: Dict[str, Any],
    res: Dict[str, Any],
    *,
    title: str,
    threshold_km: float,
    vmax_km: float,
    band_edges: Sequence[float],
    band_labels: Sequence[str],
    n_peaks: int,
    min_sep_km: float,
    out_dir: Path,
    stem: str,
    sg: float = 10,
    st: float = 11,
) -> Tuple[plt.Figure, List[Tuple[str, float, float, float]]]:
    """Plot Map 2: Continuous geodesic distance-to-nearest-station surface + auto hotspots + inset."""
    span = max(ctx["boxes"][:, 2].max() - ctx["boxes"][:, 0].min(), ctx["boxes"][:, 3].max() - ctx["boxes"][:, 1].min())
    fig, ax = plt.subplots(figsize=(11.6, 11.8))
    frame_context(ax, ctx, pad_km=0.06 * span)

    pcm = ax.pcolormesh(res["gxx"], res["gyy"], np.clip(res["dist_grid"], 0, vmax_km), cmap=DESERT_CMAP, vmin=0, vmax=vmax_km, shading="auto", zorder=2)
    ax.contour(res["gxx"], res["gyy"], np.where(np.isnan(res["dist_grid"]), 0.0, res["dist_grid"]), levels=[threshold_km], colors=["#F4C4C4"], linewidths=1.0, linestyles="--", zorder=4)
    for r in ctx["regions"]:
        ax.add_patch(PathPatch(r["path"], fc="none", ec="#FFFFFF", lw=0.5, alpha=0.5, zorder=5))
        ax.add_patch(PathPatch(r["path"], fc="none", ec="#3A3F4B", lw=0.45, alpha=0.75, zorder=5))

    plot_dots(ax, res["g_act"], res["t_act"], sg=sg, st=st, dark=True)
    peaks = auto_label_distance_hotspots(ax, res["gxx"], res["gyy"], res["dist_grid"], res["region_grid"], n_peaks=n_peaks, min_sep_km=min_sep_km)

    cbar = fig.colorbar(pcm, ax=ax, fraction=0.032, pad=0.02, shrink=0.72, extend="max")
    cbar.set_label("Distance to Nearest Active Station (km)", fontsize=9.6, fontweight="bold")
    cbar.ax.axhline(threshold_km, color="#F4C4C4", lw=1.6, ls="--")

    ax.legend(
        handles=[
            Line2D([0], [0], marker="o", color="w", markerfacecolor=PALETTE["ghcn_bright"], markeredgecolor="#0B253A", markersize=6.4, label=f"GHCN-Daily Active (n={len(res['g_act']):,})"),
            Line2D([0], [0], marker="o", color="w", markerfacecolor=PALETTE["tahmo_bright"], markeredgecolor="#4A1A00", markersize=6.2, label=f"TAHMO Active (n={len(res['t_act']):,})"),
            Line2D([0], [0], color="#C87E86", lw=1.4, ls="--", label=f"{int(threshold_km)} km coverage gap"),
        ],
        loc="upper right", facecolor="white", edgecolor="#CBD5E1", fontsize=8.4, framealpha=0.95,
    )

    ax_in = inset_axes(ax, width="32%", height="17.5%", loc="lower left", bbox_to_anchor=(0.025, 0.12, 1, 1), bbox_transform=ax.transAxes)
    ax_in.set_facecolor("white")
    d = res["d_comb_act"]
    pcts = [100 * float(((d >= band_edges[i]) & (d < band_edges[i + 1])).mean()) for i in range(len(band_labels))]
    bars = ax_in.bar(range(len(band_labels)), pcts, color=[DESERT_CMAP(v) for v in (0.08, 0.25, 0.45, 0.68, 0.95)], edgecolor="#4A4E57", lw=0.6)
    for b, pct in zip(bars, pcts):
        ax_in.text(b.get_x() + b.get_width() / 2, pct + 1.2, f"{pct:.0f}%", ha="center", fontsize=7.2, fontweight="bold")
    ax_in.set(xticks=range(len(band_labels)), ylim=(0, max(pcts) + 11), yticks=[])
    ax_in.set_xticklabels(band_labels, fontsize=7, rotation=18)
    ax_in.set_title(f"Share of {ctx['label']} by Distance", fontsize=8.2, fontweight="bold", pad=4)
    for sp in ("top", "right", "left"):
        ax_in.spines[sp].set_visible(False)

    add_scale_bar(ax, ctx["scale_km"])
    has_dist = bool(np.isfinite(d).any())
    med_str = f"{np.nanmedian(d):.0f} km" if has_dist else "N/A"
    over_str = f"{100 * np.nanmean(d > threshold_km):.1f}%" if has_dist else "100.0%"
    ax.text(0.0, 1.045, title, transform=ax.transAxes, fontsize=14.0, fontweight="bold")
    ax.text(0.0, 1.015, f"Median distance: {med_str}  |  {over_str} of {ctx['label']} is over {int(threshold_km)} km from an active station", transform=ax.transAxes, fontsize=9.1, color=PALETTE["muted"])
    save_fig(fig, out_dir, stem)
    return fig, peaks


def plot_pulled_apart_map(
    ctx: Dict[str, Any],
    res: Dict[str, Any],
    *,
    title: str,
    subtitle: str,
    include_sparse: bool,
    min_label_area_km2: float,
    out_dir: Path,
    stem: str,
    sg: float = 10,
    st: float = 10,
) -> plt.Figure:
    """Plot Map 3: Side-by-side Cut-Out (Panel A) and Subtle In-Map 3D Lift (Panel B)."""
    zero_set = set(res["zero_regions"])
    sparse_set = set(res["sparse_regions"]) if include_sparse else set()
    detach_set = zero_set | sparse_set
    shifts = compute_radial_detachment(list(detach_set), ctx["regions"], push_frac=0.03)

    span = max(ctx["boxes"][:, 2].max() - ctx["boxes"][:, 0].min(), ctx["boxes"][:, 3].max() - ctx["boxes"][:, 1].min())
    sh_off = 0.008 * span
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.2, 9.2))
    frame_context(ax1, ctx, pad_km=0.065 * span)
    frame_context(ax2, ctx, pad_km=0.085 * span)

    for r in ctx["regions"]:
        name = r["name"]
        is_zero, is_sparse = name in zero_set, name in sparse_set
        if not (is_zero or is_sparse):
            ax1.add_patch(PathPatch(r["path"], fc=PALETTE["land_muted"], ec="#7E7C75", lw=0.6, zorder=2))
            ax2.add_patch(PathPatch(r["path"], fc=PALETTE["land_muted"], ec="#7E7C75", lw=0.6, zorder=3))
            continue

        if is_zero:
            ax1.add_patch(PathPatch(r["path"], fc="white", ec=PALETTE["alert"], lw=1.2, ls="--", zorder=5))
            ax1.add_patch(PathPatch(r["path"], fc="none", ec="#D9B8BE", lw=0.45, hatch="xxx", zorder=4))
        else:
            ax1.add_patch(PathPatch(r["path"], fc="#F7F8FA", ec="#7D8394", lw=0.95, ls="--", zorder=3))
            ax1.add_patch(PathPatch(r["path"], fc="none", ec="#C8CDD8", lw=0.45, hatch="///", zorder=2))

        dx, dy = shifts[name]
        shifted = MplPath(r["path"].vertices + [dx, dy], r["path"].codes)
        shadow = MplPath(r["path"].vertices + [dx + sh_off, dy - sh_off], r["path"].codes)
        ax2.add_patch(PathPatch(r["path"], fc="#E6E8EE", ec="#A4AAB8", lw=0.7, ls=":", zorder=2))
        ax2.plot([r["cx"], r["cx"] + dx], [r["cy"], r["cy"] + dy], color=PALETTE["alert"] if is_zero else "#7C8294", lw=0.9, ls=":", zorder=8)
        ax2.add_patch(PathPatch(shadow, fc="#2C2730", ec="none", alpha=0.22, zorder=9))
        ax2.add_patch(PathPatch(shifted, fc="#6E5560" if is_zero else "#8F94A6", ec="#2A1D24" if is_zero else "#4A4F5E", lw=0.95, zorder=10))
        if r["area_km2"] >= min_label_area_km2:
            ax2.text(
                r["cx"] + dx, r["cy"] + dy, name, ha="center", va="center", fontsize=7.4, fontweight="bold",
                color="white", bbox=dict(boxstyle="round,pad=0.18", fc="#2A1D24" if is_zero else "#4A4F5E", ec="none", alpha=0.88), zorder=12,
            )

    plot_dots(ax1, res["g_act"], res["t_act"], sg=sg, st=st)
    plot_dots(ax2, res["g_act"][~res["g_act"]["region"].isin(detach_set)], res["t_act"][~res["t_act"]["region"].isin(detach_set)], sg=sg, st=st)
    ax1.set_title("A. Cut Out & Marked on the Map", fontsize=12.0, fontweight="bold", loc="left", pad=10)
    ax2.set_title(f"B. Pulled Apart from Well-Covered {ctx['unit'].title()}", fontsize=12.0, fontweight="bold", loc="left", pad=10)

    handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=PALETTE["ghcn"], markersize=6.6, label=f"GHCN-Daily Active (n={len(res['g_act']):,})"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=PALETTE["tahmo"], markersize=6.3, label=f"TAHMO Active (n={len(res['t_act']):,})"),
        Patch(fc="#6E5560", ec="#2A1D24", label=f"No Active Stations ({len(zero_set)} {ctx['unit']})"),
    ]
    if include_sparse:
        handles.append(Patch(fc="#8F94A6", ec="#4A4F5E", label=f"Sparsely Covered ({len(sparse_set)} {ctx['unit']})"))
    else:
        handles.insert(2, Patch(fc="white", ec=PALETTE["alert"], ls="--", hatch="xxx", label="Cut-Out (No Active Stations)"))

    fig.legend(handles=handles, loc="lower center", ncol=len(handles), facecolor="white", edgecolor="#CBD5E1", fontsize=8.6, bbox_to_anchor=(0.5, 0.02))
    fig.suptitle(title, fontsize=14.6, fontweight="bold", y=0.97)
    fig.text(0.5, 0.935, subtitle, ha="center", fontsize=9.4, color=PALETTE["muted"])
    plt.tight_layout(rect=[0, 0.07, 1, 0.92])
    save_fig(fig, out_dir, stem)
    return fig


def plot_regime_comparison(
    ctx: Dict[str, Any],
    regimes: Sequence[Tuple[str, pd.DataFrame, pd.DataFrame, np.ndarray]],
    *,
    suptitle: str,
    threshold_km: float,
    out_dir: Path,
    stem: str,
    sg: float = 9.0,
    st: float = 9.5,
) -> plt.Figure:
    """Plot Map 4: 3-panel network regime comparison (Historical vs. Active or GHCN-Daily vs. TAHMO)."""
    span = max(ctx["boxes"][:, 2].max() - ctx["boxes"][:, 0].min(), ctx["boxes"][:, 3].max() - ctx["boxes"][:, 1].min())
    fig, axes = plt.subplots(1, 3, figsize=(18.0, 7.6))
    for ax, (title, g_sub, t_sub, dist_arr) in zip(axes, regimes):
        frame_context(ax, ctx, pad_km=0.05 * span)
        covered = set(g_sub["region"]) | set(t_sub["region"])
        for r in ctx["regions"]:
            if r["name"] not in covered:
                ax.add_patch(PathPatch(r["path"], fc=PALETTE["void"], ec=PALETTE["void_hatch"], lw=0.38, hatch="////", zorder=2))
                ax.add_patch(PathPatch(r["path"], fc="none", ec=PALETTE["void_border"], lw=0.85, zorder=3))
            else:
                ax.add_patch(PathPatch(r["path"], fc=PALETTE["land"], ec=PALETTE["border"], lw=0.55, zorder=2))
        plot_dots(ax, g_sub, t_sub, sg=5.5 if len(g_sub) > 1000 else sg, st=st)
        ax.set_title(title, fontsize=11.0, fontweight="bold", loc="left", pad=10)
        med = f"{np.nanmedian(dist_arr):.0f} km" if np.isfinite(dist_arr).any() else "N/A"
        over = f"{100 * np.nanmean(dist_arr > threshold_km):.1f}%" if np.isfinite(dist_arr).any() else "N/A"
        ax.text(
            0.5, 0.025,
            f"Zero-stn {ctx['unit']}: {len(ctx['regions']) - len(covered)} / {len(ctx['regions'])}\nMedian dist: {med}  |  >{int(threshold_km)} km: {over}",
            transform=ax.transAxes, ha="center", va="bottom", fontsize=8.3, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.38", fc="white", ec="#CBD5E1", alpha=0.95), zorder=15,
        )
    fig.legend(
        handles=[
            Line2D([0], [0], marker="o", color="w", markerfacecolor=PALETTE["ghcn"], markersize=6.6, label="GHCN-Daily"),
            Line2D([0], [0], marker="o", color="w", markerfacecolor=PALETTE["tahmo"], markersize=6.3, label="TAHMO"),
            Patch(fc=PALETTE["void"], ec=PALETTE["void_hatch"], hatch="////", label=f"No Stations in {ctx['unit_singular'].title()}"),
        ],
        loc="lower center", ncol=3, facecolor="white", edgecolor="#CBD5E1", fontsize=9.2, bbox_to_anchor=(0.5, 0.01),
    )
    fig.suptitle(suptitle, fontsize=14.4, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0.06, 1, 0.94])
    save_fig(fig, out_dir, stem)
    return fig


# ---------------------------------------------------------------------
# 5. ERA5 (0.25°) & IMERG (0.10°) Grid-vs-Station Analysis (Any Country)
# ---------------------------------------------------------------------
def count_stations_in_grid(st_df: pd.DataFrame, lon_edges: np.ndarray, lat_edges: np.ndarray) -> np.ndarray:
    if len(st_df) == 0:
        return np.zeros((len(lat_edges) - 1, len(lon_edges) - 1), dtype=int)
    h, _, _ = np.histogram2d(st_df["lat"].to_numpy(), st_df["lon"].to_numpy(), bins=[lat_edges, lon_edges])
    return h.astype(int)


def _cell_polys(x_edges: np.ndarray, y_edges: np.ndarray, mask: np.ndarray) -> np.ndarray:
    rows, cols = np.where(mask)
    return np.stack([
        np.column_stack([x_edges[rows, cols], y_edges[rows, cols]]),
        np.column_stack([x_edges[rows, cols + 1], y_edges[rows, cols + 1]]),
        np.column_stack([x_edges[rows + 1, cols + 1], y_edges[rows + 1, cols + 1]]),
        np.column_stack([x_edges[rows + 1, cols], y_edges[rows + 1, cols]]),
    ], axis=1)


def load_era5_and_imerg_grids(
    ctx: Dict[str, Any], res: Dict[str, Any], *, era5_date: str, cache_dir: Path
) -> Dict[str, Any]:
    """Load/cache ERA5 0.25° precipitation via MasharikiWeather ARCO Zarr & compute IMERG 0.10° cell occupancy."""
    iso3 = ctx["iso3"]
    lo0, la0, lo1, la1 = ctx["bbox_ll"]
    cache_name = "kenya_era5_snapshot.nc" if (iso3 == "KEN" and era5_date == "2024-04-20") else f"{iso3.lower()}_era5_{era5_date}.nc"
    era5_cache = cache_dir / cache_name

    cache_dir.mkdir(parents=True, exist_ok=True)
    if not era5_cache.exists():
        ds_arco = xr.open_zarr(DEFAULT_GOOGLE_ARCO_URL, chunks=None, storage_options={"token": "anon"})
        ds_sub = ds_arco[["2m_temperature", "total_precipitation"]].sel(
            time=[f"{era5_date}T00:00", f"{era5_date}T06:00", f"{era5_date}T12:00", f"{era5_date}T18:00"],
            latitude=slice(la1 + 0.5, la0 - 0.5),
        )
        # ARCO-ERA5 uses 0..360°E; normalize to -180..180° before slicing so West African countries (e.g. Ghana) work
        if float(ds_sub["longitude"].max()) > 180.0:
            lon_w = ((ds_sub["longitude"] + 180.0) % 360.0) - 180.0
            mask_lon = (lon_w >= lo0 - 0.5) & (lon_w <= lo1 + 0.5)
            ds_sub = ds_sub.isel(longitude=mask_lon).assign_coords(longitude=lon_w.isel(longitude=mask_lon)).sortby("longitude")
        else:
            ds_sub = ds_sub.sel(longitude=slice(lo0 - 0.5, lo1 + 0.5))
        era5_ds = ds_sub.load()
        era5_ds.to_netcdf(era5_cache)
    else:
        era5_ds = xr.open_dataset(era5_cache)

    e_lats, e_lons = era5_ds["latitude"].to_numpy(), era5_ds["longitude"].to_numpy()
    e_prcp = (era5_ds["total_precipitation"].sum("time") * 1000.0).to_numpy()
    if e_lats[0] > e_lats[-1]:
        e_lats, e_prcp = e_lats[::-1], e_prcp[::-1, :]

    E_LON_C, E_LAT_C = np.meshgrid(e_lons, e_lats)
    EX_C, EY_C = ctx["to_xy"].transform(E_LON_C, E_LAT_C)
    e_lon_edges = np.concatenate([e_lons - 0.125, [e_lons[-1] + 0.125]])
    e_lat_edges = np.concatenate([e_lats - 0.125, [e_lats[-1] + 0.125]])
    EX_E, EY_E = ctx["to_xy"].transform(*np.meshgrid(e_lon_edges, e_lat_edges))
    e_mask = match_regions(EX_C.ravel(), EY_C.ravel(), ctx["regions"], snap_km=0.0).reshape(EX_C.shape) != None  # noqa: E711

    e_g = count_stations_in_grid(res["g_act"], e_lon_edges, e_lat_edges)
    e_t = count_stations_in_grid(res["t_act"], e_lon_edges, e_lat_edges)
    e_any = e_g + e_t

    i_lons = np.round(np.arange(float(e_lons.min()) + 0.05, float(e_lons.max()), 0.10), 2)
    i_lats = np.round(np.arange(float(e_lats.min()) + 0.05, float(e_lats.max()), 0.10), 2)
    IX_C, IY_C = ctx["to_xy"].transform(*np.meshgrid(i_lons, i_lats))
    i_lon_edges = np.round(np.concatenate([i_lons - 0.05, [i_lons[-1] + 0.05]]), 2)
    i_lat_edges = np.round(np.concatenate([i_lats - 0.05, [i_lats[-1] + 0.05]]), 2)
    IX_E, IY_E = ctx["to_xy"].transform(*np.meshgrid(i_lon_edges, i_lat_edges))
    i_mask = match_regions(IX_C.ravel(), IY_C.ravel(), ctx["regions"], snap_km=0.0).reshape(IX_C.shape) != None  # noqa: E711

    i_g = count_stations_in_grid(res["g_act"], i_lon_edges, i_lat_edges)
    i_t = count_stations_in_grid(res["t_act"], i_lon_edges, i_lat_edges)
    i_any = i_g + i_t

    n_e, n_i = int(e_mask.sum()), int(i_mask.sum())
    summary = pd.DataFrame([
        {
            "Gridded Dataset": "ECMWF ERA5 (Reanalysis)", "Native Grid": "0.25° (~27.8 km)", "Cells Over Country": n_e,
            "Cells w/ GHCN-Daily": f"{int(((e_g > 0) & e_mask).sum())} ({100*((e_g > 0) & e_mask).sum()/n_e:.1f}%)",
            "Cells w/ Any Station": f"{int(((e_any > 0) & e_mask).sum())} ({100*((e_any > 0) & e_mask).sum()/n_e:.1f}%)",
            "Empty Cells (%)": f"{100*((e_any == 0) & e_mask).sum()/n_e:.1f}%",
        },
        {
            "Gridded Dataset": "NASA GPM IMERG (Satellite)", "Native Grid": "0.10° (~11.1 km)", "Cells Over Country": n_i,
            "Cells w/ GHCN-Daily": f"{int(((i_g > 0) & i_mask).sum())} ({100*((i_g > 0) & i_mask).sum()/n_i:.2f}%)",
            "Cells w/ Any Station": f"{int(((i_any > 0) & i_mask).sum())} ({100*((i_any > 0) & i_mask).sum()/n_i:.1f}%)",
            "Empty Cells (%)": f"{100*((i_any == 0) & i_mask).sum()/n_i:.1f}%",
        },
    ])
    return {
        "era5_date": era5_date, "e_lats": e_lats, "e_lons": e_lons, "e_prcp": e_prcp,
        "E_LON_C": E_LON_C, "E_LAT_C": E_LAT_C, "EX_E": EX_E, "EY_E": EY_E,
        "e_lon_edges": e_lon_edges, "e_lat_edges": e_lat_edges, "e_mask": e_mask,
        "e_g": e_g, "e_t": e_t, "e_any": e_any, "n_e": n_e,
        "IX_E": IX_E, "IY_E": IY_E, "i_lon_edges": i_lon_edges, "i_lat_edges": i_lat_edges,
        "i_mask": i_mask, "i_g": i_g, "i_t": i_t, "i_any": i_any, "n_i": n_i,
        "summary": summary,
    }


def plot_era5_grid_map(ctx: Dict[str, Any], res: Dict[str, Any], grd: Dict[str, Any], *, out_dir: Path, stem: str) -> plt.Figure:
    """Plot Figure 9: ERA5 0.25° precipitation + cell-by-cell ground-station occupancy."""
    span = max(ctx["boxes"][:, 2].max() - ctx["boxes"][:, 0].min(), ctx["boxes"][:, 3].max() - ctx["boxes"][:, 1].min())
    e_polys = _cell_polys(grd["EX_E"], grd["EY_E"], grd["e_mask"])
    vmax = max(float(np.nanpercentile(grd["e_prcp"][grd["e_mask"]], 97)), 5.0)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.5, 9.2))
    frame_context(ax1, ctx, pad_km=0.055 * span)
    frame_context(ax2, ctx, pad_km=0.055 * span)

    pc_p = PolyCollection(e_polys, array=np.clip(grd["e_prcp"][grd["e_mask"]], 0, vmax), cmap=PRCP_CMAP, edgecolors="#636B75", linewidths=0.35, zorder=2)
    pc_p.set_clim(0, vmax)
    ax1.add_collection(pc_p)
    for r in ctx["regions"]:
        ax1.add_patch(PathPatch(r["path"], fc="none", ec="#2B2F36", lw=0.75, zorder=4))
    plot_dots(ax1, res["g_act"], res["t_act"], sg=30, st=15)
    cbar = fig.colorbar(pc_p, ax=ax1, fraction=0.036, pad=0.02, shrink=0.72, extend="max")
    cbar.set_label(f"ERA5 Precipitation (mm, {grd['era5_date']} synoptic hrs)", fontsize=9.0, fontweight="bold")
    ax1.set_title("A. ERA5 Precipitation & Native 0.25° (~28 km) Grid", fontsize=11.8, fontweight="bold", loc="left", pad=10)

    occ = np.zeros(grd["n_e"], dtype=int)
    occ[grd["e_t"][grd["e_mask"]] > 0] = 1
    occ[grd["e_g"][grd["e_mask"]] > 0] = 2
    pc_o = PolyCollection(e_polys, array=occ, cmap=OCC_CMAP, edgecolors="#8E96A4", linewidths=0.38, zorder=2)
    pc_o.set_clim(-0.5, 2.5)
    ax2.add_collection(pc_o)
    for r in ctx["regions"]:
        ax2.add_patch(PathPatch(r["path"], fc="none", ec="#3A3F4B", lw=0.70, zorder=4))
    plot_dots(ax2, res["g_act"], res["t_act"], sg=18, st=9)
    ax2.set_title("B. Which ERA5 0.25° Cells Contain Ground Stations?", fontsize=11.8, fontweight="bold", loc="left", pad=10)

    n_e, n_g, n_a = grd["n_e"], int(((grd["e_g"] > 0) & grd["e_mask"]).sum()), int(((grd["e_any"] > 0) & grd["e_mask"]).sum())
    ax2.text(
        0.975, 0.03,
        f"ERA5 Cells Over {ctx['label']}: {n_e}\nWith GHCN-Daily: {n_g} ({100*n_g/n_e:.1f}%)\n"
        f"With Any Station: {n_a} ({100*n_a/n_e:.1f}%)\nEmpty Cells: {n_e - n_a} ({100*(1 - n_a/n_e):.1f}%)",
        transform=ax2.transAxes, ha="right", va="bottom", fontsize=8.4, linespacing=1.45,
        bbox=dict(boxstyle="round,pad=0.45", fc="white", ec="#CBD5E1", alpha=0.96), zorder=15,
    )
    for ax in (ax1, ax2):
        add_scale_bar(ax, ctx["scale_km"])

    fig.legend(
        handles=[
            Patch(fc=PALETTE["ghcn"], ec="#2B2F36", label="ERA5 Cell w/ GHCN-Daily Anchor"),
            Patch(fc="#F28C38", ec="#8E96A4", label="ERA5 Cell w/ TAHMO Station(s)"),
            Patch(fc="#E9ECEF", ec="#8E96A4", label="Empty ERA5 Cell (No Ground Station)"),
            Line2D([0], [0], marker="o", color="w", markerfacecolor=PALETTE["ghcn"], markersize=6.5, label="GHCN-Daily Station"),
            Line2D([0], [0], marker="o", color="w", markerfacecolor=PALETTE["tahmo"], markersize=6.0, label="TAHMO Station"),
        ],
        loc="lower center", ncol=5, facecolor="white", edgecolor="#CBD5E1", fontsize=8.4, bbox_to_anchor=(0.5, 0.015),
    )
    fig.suptitle(f"ERA5 0.25° Precipitation Grid Over {ctx['label']} and Ground Stations", fontsize=14.4, fontweight="bold", y=0.97)
    fig.text(0.5, 0.935, f"Real ECMWF ERA5 precipitation ({grd['era5_date']}, ARCO 0.25° via MasharikiWeather) with GHCN-Daily & TAHMO gauges", ha="center", fontsize=9.4, color=PALETTE["muted"])
    plt.tight_layout(rect=[0, 0.06, 1, 0.92])
    save_fig(fig, out_dir, stem)
    return fig


def plot_era5_vs_imerg_map(ctx: Dict[str, Any], res: Dict[str, Any], grd: Dict[str, Any], *, out_dir: Path, stem: str) -> plt.Figure:
    """Plot Figure 10: Native IMERG 0.10° occupancy + auto-selected high-activity ERA5 vs. IMERG zoom."""
    lo0, la0, lo1, la1 = ctx["bbox_ll"]
    win_deg = min(2.4, 0.45 * min(lo1 - lo0, la1 - la0))
    best_score, best_box = -1.0, (0.5 * (lo0 + lo1) - 0.5 * win_deg, 0.5 * (lo0 + lo1) + 0.5 * win_deg, 0.5 * (la0 + la1) - 0.5 * win_deg, 0.5 * (la0 + la1) + 0.5 * win_deg)
    lat_hi = la1 - win_deg
    lon_hi = lo1 - win_deg
    lat_grid = np.arange(la0 + 0.25, lat_hi + 1e-6, 0.25) if lat_hi >= la0 + 0.25 else np.array([0.5 * (la0 + la1) - 0.5 * win_deg])
    lon_grid = np.arange(lo0 + 0.25, lon_hi + 1e-6, 0.25) if lon_hi >= lo0 + 0.25 else np.array([0.5 * (lo0 + lo1) - 0.5 * win_deg])
    for lat_s in lat_grid:
        for lon_s in lon_grid:
            n_st = int(((res["active"]["lat"].between(lat_s, lat_s + win_deg)) & (res["active"]["lon"].between(lon_s, lon_s + win_deg))).sum())
            rm = grd["e_mask"] & (grd["E_LAT_C"] >= lat_s) & (grd["E_LAT_C"] <= lat_s + win_deg) & (grd["E_LON_C"] >= lon_s) & (grd["E_LON_C"] <= lon_s + win_deg)
            mean_r = float(np.nanmean(grd["e_prcp"][rm])) if rm.any() else 0.0
            if (sc := n_st + 4.0 * mean_r) > best_score:
                best_score, best_box = sc, (lon_s, lon_s + win_deg, lat_s, lat_s + win_deg)

    z_lo0, z_lo1, z_la0, z_la1 = best_box
    zx, zy = ctx["to_xy"].transform([z_lo0, z_lo1, z_lo1, z_lo0, z_lo0], [z_la0, z_la0, z_la1, z_la1, z_la0])
    span = max(ctx["boxes"][:, 2].max() - ctx["boxes"][:, 0].min(), ctx["boxes"][:, 3].max() - ctx["boxes"][:, 1].min())
    vmax = max(float(np.nanpercentile(grd["e_prcp"][grd["e_mask"]], 97)), 5.0)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.5, 9.0))
    frame_context(ax1, ctx, pad_km=0.055 * span)

    i_polys = _cell_polys(grd["IX_E"], grd["IY_E"], grd["i_mask"])
    i_occ = np.zeros(grd["n_i"], dtype=int)
    i_occ[grd["i_t"][grd["i_mask"]] > 0] = 1
    i_occ[grd["i_g"][grd["i_mask"]] > 0] = 2
    pc_i = PolyCollection(i_polys, array=i_occ, cmap=OCC_CMAP, edgecolors="#BCC3CF", linewidths=0.14, zorder=2)
    pc_i.set_clim(-0.5, 2.5)
    ax1.add_collection(pc_i)
    for r in ctx["regions"]:
        ax1.add_patch(PathPatch(r["path"], fc="none", ec="#3A3F4B", lw=0.65, zorder=4))
    ax1.plot(zx, zy, color=PALETTE["alert"], lw=1.8, zorder=12)
    ax1.text(
        zx[0], zy[2] + 0.022 * span, "Auto-Selected Zoom (Panel B)", color=PALETTE["alert"],
        fontsize=8.0, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=PALETTE["alert"], lw=0.75, alpha=0.92), zorder=13,
    )

    n_i, n_ia = grd["n_i"], int(((grd["i_any"] > 0) & grd["i_mask"]).sum())
    ax1.text(
        0.975, 0.03,
        f"IMERG 0.10° Cells Over {ctx['label']}: {n_i:,}\nCells w/ Any Station: {n_ia} ({100*n_ia/n_i:.1f}%)\nEmpty IMERG Cells: {100*(1 - n_ia/n_i):.1f}%",
        transform=ax1.transAxes, ha="right", va="bottom", fontsize=8.4, linespacing=1.45,
        bbox=dict(boxstyle="round,pad=0.45", fc="white", ec="#CBD5E1", alpha=0.96), zorder=15,
    )
    ax1.set_title(f"A. Native IMERG 0.10° (~11 km) Grid Across {ctx['label']}", fontsize=11.8, fontweight="bold", loc="left", pad=10)

    ax2.set_facecolor(PALETTE["ocean"])
    e_prcp_masked = np.where(grd["e_mask"], grd["e_prcp"], np.nan)
    ax2.pcolormesh(grd["EX_E"], grd["EY_E"], np.clip(e_prcp_masked, 0, vmax), cmap=PRCP_CMAP, vmin=0, vmax=vmax, alpha=0.72, shading="flat", zorder=1)
    for lon in grd["i_lon_edges"][(grd["i_lon_edges"] >= z_lo0 - 0.15) & (grd["i_lon_edges"] <= z_lo1 + 0.15)]:
        la = np.linspace(z_la0 - 0.2, z_la1 + 0.2, 40)
        ax2.plot(*ctx["to_xy"].transform(np.full_like(la, lon), la), color="#2A7B88", lw=0.6, ls="--", alpha=0.72, zorder=3)
    for lat in grd["i_lat_edges"][(grd["i_lat_edges"] >= z_la0 - 0.15) & (grd["i_lat_edges"] <= z_la1 + 0.15)]:
        lo = np.linspace(z_lo0 - 0.2, z_lo1 + 0.2, 40)
        ax2.plot(*ctx["to_xy"].transform(lo, np.full_like(lo, lat)), color="#2A7B88", lw=0.6, ls="--", alpha=0.72, zorder=3)
    for lon in grd["e_lon_edges"][(grd["e_lon_edges"] >= z_lo0 - 0.3) & (grd["e_lon_edges"] <= z_lo1 + 0.3)]:
        la = np.linspace(z_la0 - 0.3, z_la1 + 0.3, 40)
        ax2.plot(*ctx["to_xy"].transform(np.full_like(la, lon), la), color=PALETTE["ink"], lw=1.45, alpha=0.9, zorder=4)
    for lat in grd["e_lat_edges"][(grd["e_lat_edges"] >= z_la0 - 0.3) & (grd["e_lat_edges"] <= z_la1 + 0.3)]:
        lo = np.linspace(z_lo0 - 0.3, z_lo1 + 0.3, 40)
        ax2.plot(*ctx["to_xy"].transform(lo, np.full_like(lo, lat)), color=PALETTE["ink"], lw=1.45, alpha=0.9, zorder=4)
    for r in ctx["regions"]:
        ax2.add_patch(PathPatch(r["path"], fc="none", ec="#5C6370", lw=0.85, zorder=5))
    plot_dots(ax2, res["g_act"], res["t_act"], sg=55, st=26)

    z_x0, z_x1, z_y0, z_y1 = min(zx), max(zx), min(zy), max(zy)
    z_span = max(z_x1 - z_x0, z_y1 - z_y0)
    in_zoom = sorted(
        [r for r in ctx["regions"] if (z_x0 + 0.1 * z_span < r["cx"] < z_x1 - 0.1 * z_span) and (z_y0 + 0.14 * z_span < r["cy"] < z_y1 - 0.1 * z_span)],
        key=lambda r: (res["counts_of"].get(r["name"], 0), r["area_km2"]), reverse=True,
    )
    placed = []
    for r in in_zoom:
        if len(placed) >= 5:
            break
        if all(np.hypot(r["cx"] - px, r["cy"] - py) > 0.2 * z_span for px, py in placed):
            ax2.text(r["cx"], r["cy"], r["name"], ha="center", va="center", fontsize=8.2, fontweight="bold", color=PALETTE["ink"],
                     bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="#CBD5E1", alpha=0.88), zorder=14)
            placed.append((r["cx"], r["cy"]))

    ax2.set(xlim=(z_x0, z_x1), ylim=(z_y0, z_y1), aspect="equal", xticks=[], yticks=[])
    for sp in ax2.spines.values():
        sp.set_edgecolor(PALETTE["alert"]); sp.set_linewidth(1.4)
    sb_len = 50 if z_span >= 180 else 25
    ax2.plot([z_x0 + 0.06 * z_span, z_x0 + 0.06 * z_span + sb_len], [z_y0 + 0.07 * z_span, z_y0 + 0.07 * z_span], color=PALETTE["ink"], lw=2.2, zorder=20)
    ax2.text(z_x0 + 0.06 * z_span + 0.5 * sb_len, z_y0 + 0.095 * z_span, f"{sb_len} km", ha="center", fontsize=8.4, fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.82), zorder=20)
    ax2.set_title("B. Zoomed High-Activity Zone: ERA5 (0.25°) vs. IMERG (0.10°)", fontsize=11.8, fontweight="bold", loc="left", pad=10)

    fig.legend(
        handles=[
            Line2D([0], [0], color=PALETTE["ink"], lw=1.6, label="ERA5 Grid (0.25° ≈ 27.8 km)"),
            Line2D([0], [0], color="#2A7B88", lw=1.0, ls="--", label="IMERG Grid (0.10° ≈ 11.1 km)"),
            Line2D([0], [0], marker="o", color="w", markerfacecolor=PALETTE["ghcn"], markersize=6.8, label="GHCN-Daily Station"),
            Line2D([0], [0], marker="o", color="w", markerfacecolor=PALETTE["tahmo"], markersize=6.2, label="TAHMO Station"),
            Patch(fc="#F28C38", ec="#8E96A4", label="IMERG Cell w/ TAHMO"),
        ],
        loc="lower center", ncol=5, facecolor="white", edgecolor="#CBD5E1", fontsize=8.4, bbox_to_anchor=(0.5, 0.015),
    )
    fig.suptitle(f"Comparing ERA5 (0.25°) and IMERG (0.10°) Grid Resolutions Over {ctx['label']}", fontsize=14.6, fontweight="bold", y=0.97)
    fig.text(0.5, 0.935, "Roughly 6.25 IMERG satellite pixels fit inside one ERA5 reanalysis grid box—leaving most cells without a ground station", ha="center", fontsize=9.4, color=PALETTE["muted"])
    plt.tight_layout(rect=[0, 0.06, 1, 0.92])
    save_fig(fig, out_dir, stem)
    return fig
