"""
Base Extraction Interfaces, Spatial/Temporal Validators, and CRS Compliance Engines.

Defines standardized data classes, abstract extraction contracts, batch
vectorized validators, and CF-1.8+ / WGS 84 (EPSG:4326) CRS enforcement utilities
for MasharikiWeather.
"""

from __future__ import annotations

import calendar
import difflib
import functools
import hashlib
import json
import logging
import os
import re
import threading
import time
import uuid
import warnings
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Literal, Optional, Sequence, Set, Tuple, Union

import numpy as np
import pandas as pd
import xarray as xr

from .resilience import (
    GHCN_MAX_WORKERS_CAP,
    MAX_WORKERS_CAP,
    SOURCE_MAX_WORKERS_CAPS,
    SOURCE_PROGRESS_PROFILES,
    TAHMO_MAX_WORKERS_CAP,
    ExtractionCache,
    ExtractionEstimate,
    ExtractionManifestSummary,
    RateLimiter,
    allocate_worker_budget,
    append_to_zarr,
    clamp_max_workers,
    estimate_extraction,
    get_available_memory_mb,
    make_progress_bar,
    retry_with_backoff,
    stream_merge_parquet,
)

try:
    import pyproj
    HAS_PYPROJ = True
except ImportError:
    pyproj = None
    HAS_PYPROJ = False

try:
    import rioxarray
    HAS_RIOXARRAY = True
except ImportError:
    rioxarray = None
    HAS_RIOXARRAY = False

logger = logging.getLogger("MasharikiWeather.Extract.Base")


# =====================================================================
# 1. Validation Exception Hierarchy
# =====================================================================

class ExtractionValidationError(ValueError):
    """Base exception for all extraction and ingestion validation failures."""
    pass


class VariableNotAvailableError(ExtractionValidationError):
    """Raised when a requested meteorological variable is unavailable in the extractor."""
    pass


class StationNotFoundError(ExtractionValidationError):
    """Raised when requested station identifiers are invalid or cross-network mismatched."""
    pass


class TemporalCoverageError(ExtractionValidationError):
    """Raised when a requested temporal range falls outside operational or station bounds."""
    pass


class SpatialCoverageError(ExtractionValidationError):
    """Raised when requested spatial bounds fall outside dataset geographic domains."""
    pass


class CRSComplianceError(ExtractionValidationError):
    """Raised when a dataset violates CF grid_mapping conventions or EPSG:4326 standards."""
    pass


# =====================================================================
# 2. Validation Result Containers
# =====================================================================

@dataclass(frozen=True)
class VariableValidationResult:
    """
    Container capturing the outcome of variable availability validation.

    Mathematical docstring:
    Input variables: Sequence of length V_req.
    Output:
      valid_variables: List of length V_valid <= V_req.
      invalid_variables: List of length V_invalid = V_req - V_valid.
    """

    is_valid: bool
    requested_variables: List[str]
    valid_variables: List[str]
    invalid_variables: List[str]
    suggestions: Dict[str, List[str]] = field(default_factory=dict)
    cross_extractor_alternatives: Dict[str, List[str]] = field(default_factory=dict)
    diagnostics: List[str] = field(default_factory=list)


@dataclass(frozen=True)
class StationValidationResult:
    """
    Container capturing the outcome of station identifier validation.

    Mathematical docstring:
    Input stations: Sequence of length N_req.
    Output:
      valid_stations: List of length N_valid <= N_req.
      invalid_stations: List of length N_invalid = N_req - N_valid.
    """

    is_valid: bool
    requested_stations: List[str]
    valid_stations: List[str]
    invalid_stations: List[str]
    mismatched_network_stations: Dict[str, str] = field(default_factory=dict)
    suggestions: Dict[str, List[str]] = field(default_factory=dict)
    diagnostics: List[str] = field(default_factory=list)


@dataclass(frozen=True)
class TemporalValidationResult:
    """
    Container capturing the outcome of temporal coverage validation.

    Mathematical docstring:
    Input temporal range: [T_start, T_end].
    Station catalog: (N_stations, C_metadata).
    Output:
      coverage_fractions: Dict mapping station_id to float in [0.0, 1.0].
      overlap_seconds: Integer seconds of active temporal overlap.
    """

    is_valid: bool
    requested_range: TemporalRange
    active_stations: List[str]
    inactive_stations: List[str]
    pre_commission_stations: List[str] = field(default_factory=list)
    post_decommission_stations: List[str] = field(default_factory=list)
    coverage_fractions: Dict[str, float] = field(default_factory=dict)
    diagnostics: List[str] = field(default_factory=list)


@dataclass(frozen=True)
class CRSValidationResult:
    """
    Container capturing the outcome of CRS compliance validation.

    Attributes:
    is_compliant: True if CF grid_mapping and coordinate bounds obey target CRS.
    epsg_code: Detected or verified EPSG integer code (e.g. 4326).
    crs_name: Geographic CRS description string.
    spatial_dims: Tuple of (latitude_dim, longitude_dim).
    lat_bounds: Detected min/max latitude tuple.
    lon_bounds: Detected min/max longitude tuple.
    has_grid_mapping: True if CF grid_mapping variable and attributes are present.
    issues: List of non-compliance issues encountered.
    """

    is_compliant: bool
    epsg_code: Optional[int]
    crs_name: Optional[str]
    spatial_dims: Tuple[Optional[str], Optional[str]]
    lat_bounds: Optional[Tuple[float, float]] = None
    lon_bounds: Optional[Tuple[float, float]] = None
    has_grid_mapping: bool = False
    issues: List[str] = field(default_factory=list)

    def __bool__(self) -> bool:
        """Allow CRSValidationResult to be evaluated directly as a boolean in boolean contexts."""
        return self.is_compliant


# =====================================================================
# 3. Spatial and Temporal Containers
# =====================================================================

@dataclass(frozen=True)
class SpatialBoundingBox:
    """
    Standard spatial bounding box container with coordinate sanity enforcement.

    Parameters
    ----------
    lat_min : float
        Southernmost latitude in degrees north [-90.0, 90.0].
    lat_max : float
        Northernmost latitude in degrees north [-90.0, 90.0].
    lon_min : float
        Westernmost longitude in degrees east [-180.0, 180.0].
    lon_max : float
        Easternmost longitude in degrees east [-180.0, 180.0].
    """

    lat_min: float
    lat_max: float
    lon_min: float
    lon_max: float

    def __post_init__(self) -> None:
        if not (-90.0 <= self.lat_min <= 90.0):
            raise ValueError(f"lat_min out of bounds [-90, 90]: {self.lat_min}")
        if not (-90.0 <= self.lat_max <= 90.0):
            raise ValueError(f"lat_max out of bounds [-90, 90]: {self.lat_max}")
        if self.lat_min > self.lat_max:
            raise ValueError(f"lat_min ({self.lat_min}) cannot exceed lat_max ({self.lat_max})")

        if not (-180.0 <= self.lon_min <= 180.0):
            raise ValueError(f"lon_min out of bounds [-180, 180]: {self.lon_min}")
        if not (-180.0 <= self.lon_max <= 180.0):
            raise ValueError(f"lon_max out of bounds [-180, 180]: {self.lon_max}")
        if self.lon_min > self.lon_max:
            raise ValueError(f"lon_min ({self.lon_min}) cannot exceed lon_max ({self.lon_max})")

    @classmethod
    def from_tuple(cls, bounds: Sequence[float], format_order: str = "min_max") -> SpatialBoundingBox:
        """
        Construct bounding box from numeric sequence.

        Supported formats:
        - 'min_max': [lat_min, lat_max, lon_min, lon_max]
        - 'north_west_south_east': [lat_max, lon_min, lat_min, lon_max] (CDS/ARCO order)
        - 'west_south_east_north': [lon_min, lat_min, lon_max, lat_max] (GIS/Earthdata order)
        """
        if len(bounds) != 4:
            raise ValueError(f"Expected 4 coordinate values, received {len(bounds)}")

        if format_order == "min_max":
            return cls(lat_min=float(bounds[0]), lat_max=float(bounds[1]),
                       lon_min=float(bounds[2]), lon_max=float(bounds[3]))
        elif format_order == "north_west_south_east":
            return cls(lat_max=float(bounds[0]), lon_min=float(bounds[1]),
                       lat_min=float(bounds[2]), lon_max=float(bounds[3]))
        elif format_order == "west_south_east_north":
            return cls(lon_min=float(bounds[0]), lat_min=float(bounds[1]),
                       lon_max=float(bounds[2]), lat_max=float(bounds[3]))
        else:
            raise ValueError(f"Unknown format_order: {format_order}")

    def to_area_list(self) -> List[float]:
        """
        Return coordinates in CDS / ARCO format: [North, West, South, East].
        """
        return [self.lat_max, self.lon_min, self.lat_min, self.lon_max]

    def to_area_str_list(self) -> List[str]:
        """
        Return coordinates in CDS string format: ['North', 'West', 'South', 'East'].
        """
        return [str(self.lat_max), str(self.lon_min), str(self.lat_min), str(self.lon_max)]

    def to_bbox_tuple(self) -> Tuple[float, float, float, float]:
        """
        Return coordinates in GIS / Earthdata format: (West, South, East, North).
        """
        return (self.lon_min, self.lat_min, self.lon_max, self.lat_max)

    def to_dict(self) -> Dict[str, float]:
        """
        Return dictionary representation.
        """
        return {
            "lat_min": self.lat_min,
            "lat_max": self.lat_max,
            "lon_min": self.lon_min,
            "lon_max": self.lon_max,
        }

    def contains(self, lat: float, lon: float) -> bool:
        """
        Check whether given point resides within bounding box.
        """
        return (self.lat_min <= lat <= self.lat_max) and (self.lon_min <= lon <= self.lon_max)


def synthetic_fallback_allowed() -> bool:
    """
    Return True only when the environment variable MW_ALLOW_SYNTHETIC_FALLBACK is set
    to a truthy value. Climatological stand-in values are never produced otherwise.
    """
    return os.environ.get("MW_ALLOW_SYNTHETIC_FALLBACK", "").strip().lower() in ("1", "true", "yes")


def resolve_cache_dir(cache_dir: Optional[Union[str, Path]] = None) -> Path:
    """
    Resolve cache directory path using deterministic precedence without side effects.

    Precedence order:
    1. Explicit ``cache_dir`` argument (when non-empty).
    2. ``MASHARIKI_CACHE_DIR`` environment variable (when non-empty).
    3. ``Path.home() / ".cache" / "masharikiweather"``.

    Parameters
    ----------
    cache_dir : Optional[Union[str, Path]], default None
        Explicit directory override for local cache storage.

    Returns
    -------
    Path
        Expanded local filesystem path for cache storage.
    """
    if cache_dir is not None and str(cache_dir).strip():
        return Path(cache_dir).expanduser()
    env_dir = os.environ.get("MASHARIKI_CACHE_DIR", "").strip()
    if env_dir:
        return Path(env_dir).expanduser()
    return Path.home() / ".cache" / "masharikiweather"


DEFAULT_CACHE_DIR: Path = resolve_cache_dir()

# Regional centroids (Africa is first-class priority; global coverage supported)
REGIONAL_CENTROIDS: Dict[str, Tuple[float, float]] = {
    "kenya": (-1.286389, 36.817223),          # Nairobi
    "east_africa": (-0.5, 36.0),              # Great Rift region
    "west_africa": (9.0820, 8.6753),          # Nigeria / Sahel
    "southern_africa": (-22.5609, 17.0658),   # Southern Africa
    "north_africa": (26.8206, 30.8025),       # North Africa / Egypt
    "central_africa": (3.8480, 11.5021),      # Central Africa / Congo Basin
    "africa": (1.6508, 20.0),                 # Africa centroid
    "europe": (52.10, 5.18),                  # Central Europe (De Bilt, Netherlands)
    "netherlands": (52.1009, 5.1764),         # KNMI De Bilt
}


def normalize_locations(
    locations: Optional[Union[Dict[str, Any], Tuple[float, float], List[Any], str]] = None,
    lat: Optional[float] = None,
    lon: Optional[float] = None,
    region: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """
    Standardize heterogeneous point location inputs into a uniform list of target dicts.

    Mathematical docstring:
    Input: Arbitrary point specification (scalar lat/lon, named region preset,
           mapping, or sequence of N coordinates).
    Output: List of N dicts, each with keys {'name': str, 'lat': float, 'lon': float}.
            Defaults to the Kenya centroid when no location is provided.

    Parameters
    ----------
    locations : dict, tuple, list, or str, optional
        Coordinate container or named regional preset.
    lat, lon : float, optional
        Explicit scalar latitude and longitude in degrees.
    region : str, optional
        Named region key resolved against ``REGIONAL_CENTROIDS``.

    Returns
    -------
    List[Dict[str, Any]]
        Normalized list of point coordinate dictionaries.
    """
    targets: List[Dict[str, Any]] = []

    def _lookup_region(name: str) -> Optional[Tuple[str, float, float]]:
        clean = name.strip().lower().replace("-", "_").replace(" ", "_")
        if clean == "eastern_africa":
            clean = "east_africa"
        if clean in REGIONAL_CENTROIDS:
            c_lat, c_lon = REGIONAL_CENTROIDS[clean]
            return clean, c_lat, c_lon
        return None

    # Direct lat/lon pair
    if lat is not None and lon is not None:
        f_lat, f_lon = float(lat), float(lon)
        return [{"name": f"{f_lat:.3f}_{f_lon:.3f}", "lat": f_lat, "lon": f_lon}]

    # Named region preset
    if region is not None:
        found = _lookup_region(region)
        if found is not None:
            reg_key, c_lat, c_lon = found
            return [{"name": reg_key, "lat": c_lat, "lon": c_lon}]

    if locations is None:
        c_lat, c_lon = REGIONAL_CENTROIDS["kenya"]
        return [{"name": "kenya_centroid", "lat": c_lat, "lon": c_lon}]

    if isinstance(locations, str):
        found = _lookup_region(locations)
        if found is not None:
            loc_key, c_lat, c_lon = found
            return [{"name": loc_key, "lat": c_lat, "lon": c_lon}]
        if "," in locations:
            parts = [float(p.strip()) for p in locations.split(",")]
            if len(parts) >= 2:
                return [{"name": f"{parts[0]:.3f}_{parts[1]:.3f}", "lat": parts[0], "lon": parts[1]}]

    if isinstance(locations, tuple) and len(locations) == 2:
        f_lat, f_lon = float(locations[0]), float(locations[1])
        return [{"name": f"{f_lat:.3f}_{f_lon:.3f}", "lat": f_lat, "lon": f_lon}]

    if isinstance(locations, dict):
        if "lat" in locations and "lon" in locations:
            f_lat, f_lon = float(locations["lat"]), float(locations["lon"])
            name = str(locations.get("name", f"{f_lat:.3f}_{f_lon:.3f}"))
            return [{"name": name, "lat": f_lat, "lon": f_lon}]
        for k, v in locations.items():
            if isinstance(v, (tuple, list)) and len(v) >= 2:
                targets.append({"name": str(k), "lat": float(v[0]), "lon": float(v[1])})
        if targets:
            return targets

    if isinstance(locations, list):
        for idx, item in enumerate(locations):
            if isinstance(item, dict) and "lat" in item and "lon" in item:
                name = str(item.get("name", f"loc_{idx}"))
                targets.append({"name": name, "lat": float(item["lat"]), "lon": float(item["lon"])})
            elif isinstance(item, (tuple, list)) and len(item) >= 2:
                name = str(item[2]) if len(item) >= 3 else f"loc_{idx}"
                targets.append({"name": name, "lat": float(item[0]), "lon": float(item[1])})

    if not targets:
        c_lat, c_lon = REGIONAL_CENTROIDS["kenya"]
        targets = [{"name": "kenya_centroid", "lat": c_lat, "lon": c_lon}]

    return targets


# Canonical preset regions for Africa and continent
# Eastern Africa domain is defined as 17°E - 52°E, 18°S - 19°N (covering 12 countries)
AFRICA_BBOX = SpatialBoundingBox(lat_min=-35.0, lat_max=38.0, lon_min=-20.0, lon_max=55.0)
EAST_AFRICA_BBOX = SpatialBoundingBox(lat_min=-18.0, lat_max=19.0, lon_min=17.0, lon_max=52.0)
EASTERN_AFRICA_BBOX = EAST_AFRICA_BBOX
KENYA_BBOX = SpatialBoundingBox(lat_min=-4.7, lat_max=5.5, lon_min=33.8, lon_max=41.9)

# 12 Eastern Africa countries
EASTERN_AFRICA_COUNTRIES: Dict[str, str] = {
    "KE": "Kenya",
    "UG": "Uganda",
    "TZ": "Tanzania",
    "RW": "Rwanda",
    "BI": "Burundi",
    "ET": "Ethiopia",
    "SS": "South Sudan",
    "CD": "Democratic Republic of the Congo",
    "ER": "Eritrea",
    "DJ": "Djibouti",
    "MW": "Malawi",
    "SO": "Somalia",
}
EAST_AFRICA_COUNTRIES: Dict[str, str] = EASTERN_AFRICA_COUNTRIES

PRESET_BBOXES: Dict[str, SpatialBoundingBox] = {
    "africa": AFRICA_BBOX,
    "east_africa": EAST_AFRICA_BBOX,
    "east-africa": EAST_AFRICA_BBOX,
    "eastern_africa": EASTERN_AFRICA_BBOX,
    "eastern-africa": EASTERN_AFRICA_BBOX,
    "kenya": KENYA_BBOX,
}


def is_eastern_africa_country(country: Optional[str]) -> bool:
    """
    Check whether a country code or name belongs to the 12 Eastern Africa countries.
    """
    if not country:
        return False
    c = str(country).strip().upper()
    if c in EASTERN_AFRICA_COUNTRIES:
        return True
    for code, name in EASTERN_AFRICA_COUNTRIES.items():
        if c == name.upper():
            return True
        if code == "CD" and c in (
            "DR CONGO",
            "DRC",
            "DEMOCRATIC REPUBLIC OF CONGO",
            "CONGO, DEMOCRATIC REPUBLIC OF THE",
            "CONGO, THE DEMOCRATIC REPUBLIC OF THE",
        ):
            return True
    return False


def parse_spatial_bbox(
    bbox: Optional[Union[SpatialBoundingBox, Sequence[float], Dict[str, float], str]]
) -> Optional[SpatialBoundingBox]:
    """
    Parse a spatial boundary from SpatialBoundingBox, preset name string, dict, or sequence.

    Supported string presets: 'eastern_africa', 'east_africa', 'africa', 'kenya'.
    Canonical sequence format: [lat_min, lon_min, lat_max, lon_max].
    Passing a positional 4-tuple emits a DeprecationWarning recommending
    ``SpatialBoundingBox(lat_min=..., lat_max=..., lon_min=..., lon_max=...)``.
    """
    if bbox is None:
        return None
    if isinstance(bbox, SpatialBoundingBox):
        return bbox
    if isinstance(bbox, str):
        key = bbox.strip().lower().replace(" ", "_")
        if key in PRESET_BBOXES:
            return PRESET_BBOXES[key]
        raise ValueError(
            f"Unknown preset bounding box: '{bbox}'. Available presets: {sorted(list(PRESET_BBOXES.keys()))}"
        )
    if isinstance(bbox, dict) and all(k in bbox for k in ("lat_min", "lat_max", "lon_min", "lon_max")):
        return SpatialBoundingBox(
            lat_min=float(bbox["lat_min"]),
            lat_max=float(bbox["lat_max"]),
            lon_min=float(bbox["lon_min"]),
            lon_max=float(bbox["lon_max"]),
        )
    if isinstance(bbox, (list, tuple, np.ndarray)) and len(bbox) == 4:
        if isinstance(bbox, tuple):
            warnings.warn(
                "Passing a positional 4-tuple to parse_spatial_bbox() is deprecated due to "
                "cross-library coordinate order ambiguity (interpreted as [lat_min, lon_min, "
                "lat_max, lon_max]). Pass a SpatialBoundingBox(lat_min=..., lat_max=..., "
                "lon_min=..., lon_max=...) instead.",
                DeprecationWarning,
                stacklevel=2,
            )
        return SpatialBoundingBox(
            lat_min=float(bbox[0]),
            lon_min=float(bbox[1]),
            lat_max=float(bbox[2]),
            lon_max=float(bbox[3]),
        )
    raise ValueError(
        f"Invalid bbox format: {bbox}. Expected SpatialBoundingBox, preset name string, or [lat_min, lon_min, lat_max, lon_max]."
    )


_DATE_ONLY_RE: re.Pattern[str] = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def _is_date_only(val: Any) -> bool:
    """Return True if val represents a calendar date with no explicit time component."""
    if type(val) is date:
        return True
    if isinstance(val, str):
        return bool(_DATE_ONLY_RE.match(val.strip()))
    return False


def parse_utc_naive(val: Union[str, date, datetime, pd.Timestamp]) -> pd.Timestamp:
    """
    Parse any date, datetime, ISO string, or pandas Timestamp into a tz-naive UTC Timestamp.

    Timezone-aware inputs (including non-UTC offsets such as ``+03:00``) are converted
    to UTC via ``.tz_convert("UTC").tz_localize(None)`` rather than stripping the offset.

    Mathematical docstring:
    Input: Timestamp t in arbitrary timezone offset Delta_tz (or naive UTC).
    Output: t_utc = t - Delta_tz represented as tz-naive pd.Timestamp.

    Parameters
    ----------
    val : Union[str, date, datetime, pd.Timestamp]
        Input timestamp or date representation.

    Returns
    -------
    pd.Timestamp
        Timezone-naive UTC pandas Timestamp.

    Raises
    ------
    ValueError
        If ``val`` is None, NaT, or cannot be parsed as a timestamp.
    """
    if val is None:
        raise ValueError("Cannot parse None as a UTC timestamp.")
    if isinstance(val, pd.Timestamp):
        ts = val
    elif isinstance(val, str):
        cleaned = val.strip()
        if not cleaned:
            raise ValueError("Cannot parse empty string as a UTC timestamp.")
        ts = pd.Timestamp(cleaned)
    elif isinstance(val, (datetime, date, np.datetime64)):
        ts = pd.Timestamp(val)
    else:
        ts = pd.to_datetime(val)

    if pd.isna(ts):
        raise ValueError(f"Cannot parse NaT/null value as a UTC timestamp: {val!r}")

    if ts.tzinfo is not None:
        ts = ts.tz_convert("UTC").tz_localize(None)
    return ts


def parse_date_bounds(
    start: Union[str, date, datetime, pd.Timestamp],
    end: Union[str, date, datetime, pd.Timestamp],
    *,
    inclusive_date_only: bool = True,
    hourly_end: bool = False,
) -> Tuple[pd.Timestamp, pd.Timestamp]:
    """
    Parse and validate an inclusive UTC-naive temporal interval ``[start_ts, end_ts]``.

    When ``inclusive_date_only=True`` and ``end`` is a date-only input (``type(end) is date``
    or a ``YYYY-MM-DD`` string with no time component), ``end_ts`` is expanded to the end of
    that calendar day: ``23:59:59.999999`` by default, or ``23:00:00`` when ``hourly_end=True``.
    Explicit timestamp inputs preserve their exact precision.

    Mathematical docstring:
    Input: (start, end) temporal bounds.
    Output: (start_ts, end_ts) tz-naive UTC Timestamps satisfying start_ts <= end_ts.

    Parameters
    ----------
    start : Union[str, date, datetime, pd.Timestamp]
        Inclusive lower temporal bound.
    end : Union[str, date, datetime, pd.Timestamp]
        Inclusive upper temporal bound.
    inclusive_date_only : bool, default True
        Expand date-only ``end`` inputs to end-of-day.
    hourly_end : bool, default False
        When expanding date-only ``end`` inputs, expand to ``23:00:00`` instead of
        ``23:59:59.999999`` (suitable for hourly grids such as ERA5).

    Returns
    -------
    Tuple[pd.Timestamp, pd.Timestamp]
        Validated ``(start_ts, end_ts)`` pair as tz-naive UTC Timestamps.

    Raises
    ------
    ValueError
        If ``start_ts > end_ts``.
    """
    start_ts = parse_utc_naive(start)
    end_ts = parse_utc_naive(end)

    if inclusive_date_only and _is_date_only(end):
        if hourly_end:
            end_ts = end_ts + pd.Timedelta(hours=23)
        else:
            end_ts = end_ts + pd.Timedelta(days=1) - pd.Timedelta(microseconds=1)

    if start_ts > end_ts:
        raise ValueError(f"start date ({start_ts}) cannot exceed end date ({end_ts})")

    return start_ts, end_ts


@dataclass(frozen=True)
class TemporalRange:
    """
    Standard temporal range container with validation and chunking utilities.

    Parameters
    ----------
    start : pd.Timestamp
        Start timestamp (inclusive, UTC-naive).
    end : pd.Timestamp
        End timestamp (inclusive, UTC-naive).
    """

    start: pd.Timestamp
    end: pd.Timestamp

    def __post_init__(self) -> None:
        s = parse_utc_naive(self.start)
        e = parse_utc_naive(self.end)
        object.__setattr__(self, "start", s)
        object.__setattr__(self, "end", e)
        if self.start > self.end:
            raise ValueError(f"start date ({self.start}) cannot exceed end date ({self.end})")

    @classmethod
    def from_dates(
        cls,
        start_date: Union[str, datetime, date, pd.Timestamp],
        end_date: Union[str, datetime, date, pd.Timestamp],
        *,
        inclusive_date_only: bool = True,
        hourly_end: bool = False,
    ) -> TemporalRange:
        """
        Construct TemporalRange from strings or datetime objects using UTC-naive bounds.
        """
        s, e = parse_date_bounds(
            start_date,
            end_date,
            inclusive_date_only=inclusive_date_only,
            hourly_end=hourly_end,
        )
        return cls(start=s, end=e)

    def to_iso_tuple(self) -> Tuple[str, str]:
        """
        Return ISO format strings (YYYY-MM-DDTHH:MM:SS).
        """
        return (self.start.isoformat(), self.end.isoformat())

    def to_date_str_tuple(self) -> Tuple[str, str]:
        """
        Return date strings (YYYY-MM-DD).
        """
        return (self.start.strftime("%Y-%m-%d"), self.end.strftime("%Y-%m-%d"))

    def years(self) -> List[int]:
        """
        Return unique years covering range.
        """
        return list(range(self.start.year, self.end.year + 1))

    def split_by_month(self) -> List[Tuple[pd.Timestamp, pd.Timestamp]]:
        """
        Split temporal range into monthly sub-windows [month_start, month_end].
        Properly handles month boundaries, year boundaries, and leap years (Feb 28 vs Feb 29).
        """
        windows: List[Tuple[pd.Timestamp, pd.Timestamp]] = []
        cur = self.start
        while cur <= self.end:
            year = cur.year
            month = cur.month
            _, num_days = calendar.monthrange(year, month)
            month_end = min(pd.Timestamp(datetime(year, month, num_days, 23, 59, 59, 999999)), self.end)
            windows.append((cur, month_end))
            next_start = pd.Timestamp(datetime(year, month, num_days)) + timedelta(days=1)
            cur = next_start
        return windows

    def split_by_days(self, n_days: int) -> List[Tuple[pd.Timestamp, pd.Timestamp]]:
        """
        Split temporal range into discrete n-day blocks.
        """
        if n_days < 1:
            raise ValueError(f"n_days must be >= 1, received {n_days}")
        windows: List[Tuple[pd.Timestamp, pd.Timestamp]] = []
        cur = self.start
        delta = timedelta(days=n_days)
        while cur <= self.end:
            chunk_end = min(cur + delta - timedelta(microseconds=1), self.end)
            windows.append((cur, chunk_end))
            cur = chunk_end + timedelta(microseconds=1)
        return windows


# =====================================================================
# 4. Global Registries & Catalogs
# =====================================================================

WGS84_WKT: str = (
    'GEOGCS["WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563,'
    'AUTHORITY["EPSG","7030"]],AUTHORITY["EPSG","6326"]],'
    'PRIMEM["Greenwich",0,AUTHORITY["EPSG","8901"]],'
    'UNIT["degree",0.0174532925199433,AUTHORITY["EPSG","9122"]],'
    'AXIS["Latitude",NORTH],AXIS["Longitude",EAST],AUTHORITY["EPSG","4326"]]'
)

WGS84_CF_ATTRIBUTES: Dict[str, Any] = {
    "grid_mapping_name": "latitude_longitude",
    "epsg_code": "EPSG:4326",
    "semi_major_axis": 6378137.0,
    "semi_minor_axis": 6356752.314245179,
    "inverse_flattening": 298.257223563,
    "reference_ellipsoid_name": "WGS 84",
    "prime_meridian_name": "Greenwich",
    "longitude_of_prime_meridian": 0.0,
    "geographic_crs_name": "WGS 84",
    "horizontal_datum_name": "World Geodetic System 1984",
    "spatial_ref": WGS84_WKT,
    "crs_wkt": WGS84_WKT,
}

_CRS_LOCK: threading.Lock = threading.Lock()
_PYPROJ_CRS_FAILED: bool = False
_RIOXARRAY_CRS_FAILED: bool = False


@functools.lru_cache(maxsize=1)
def _get_wgs84_cf_attributes() -> Dict[str, Any]:
    """
    Return cached CF-1.8 WGS 84 (EPSG:4326) grid-mapping attributes.

    Queries ``pyproj.CRS.from_epsg(4326)`` at most once per process. If ``pyproj``
    is unavailable or fails (for example, due to a missing or incompatible
    ``proj.db``), emits a single ``WARNING`` log, trips the process-wide
    ``_PYPROJ_CRS_FAILED`` circuit breaker, and returns the static CF-1.8
    ``WGS84_CF_ATTRIBUTES`` dictionary. Callers must copy the returned dictionary
    before mutating it.

    Returns
    -------
    Dict[str, Any]
        CF-1.8 grid-mapping attribute dictionary for EPSG:4326.
    """
    global _PYPROJ_CRS_FAILED

    cf_attrs: Dict[str, Any] = dict(WGS84_CF_ATTRIBUTES)
    if not HAS_PYPROJ or pyproj is None:
        return cf_attrs

    with _CRS_LOCK:
        if _PYPROJ_CRS_FAILED:
            return cf_attrs

    try:
        proj_crs = pyproj.CRS.from_epsg(4326)
        cf_attrs.update(proj_crs.to_cf())
        wkt = proj_crs.to_wkt()
        cf_attrs["epsg_code"] = "EPSG:4326"
        cf_attrs["spatial_ref"] = wkt
        cf_attrs["crs_wkt"] = wkt
        return cf_attrs
    except Exception as exc:
        should_warn = False
        with _CRS_LOCK:
            if not _PYPROJ_CRS_FAILED:
                _PYPROJ_CRS_FAILED = True
                should_warn = True
        if should_warn:
            logger.warning(
                "pyproj EPSG:4326 CRS lookup failed (%s); falling back to static CF-1.8 "
                "WGS 84 attributes and disabling further pyproj CRS queries for this process.",
                exc,
            )
        return dict(WGS84_CF_ATTRIBUTES)


def _reset_crs_circuit_breakers() -> None:
    """
    Reset process-wide CRS failure circuit breakers and clear the WGS 84 CF attribute cache.

    Intended primarily for unit testing and diagnostics after environment reconfiguration.
    """
    global _PYPROJ_CRS_FAILED, _RIOXARRAY_CRS_FAILED
    with _CRS_LOCK:
        _PYPROJ_CRS_FAILED = False
        _RIOXARRAY_CRS_FAILED = False
    _get_wgs84_cf_attributes.cache_clear()

GLOBAL_EXTRACTOR_VARIABLE_REGISTRY: Dict[str, Dict[str, Any]] = {
    "imerg": {
        "description": "NASA GPM IMERG Half-Hourly & Daily Satellite Precipitation",
        "category": "satellite_precipitation",
        "canonical_variables": [
            "total_precipitation",
            "precipitation_rate",
            "uncalibrated_precipitation",
            "precipitation_error",
            "high_quality_precipitation",
            "probability_liquid_precipitation",
        ],
        "aliases": {
            "precipitationcal": "total_precipitation",
            "precipitationuncal": "uncalibrated_precipitation",
            "randomerror": "precipitation_error",
            "hqprecipitation": "high_quality_precipitation",
            "probabilityliquidprecipitation": "probability_liquid_precipitation",
            "precipitation": "total_precipitation",
            "precipitationqualityindex": "precipitation_error",
            "precip": "total_precipitation",
            "prcp": "total_precipitation",
            "pr": "total_precipitation",
            "tp": "total_precipitation",
        },
    },
    "era5": {
        "description": "ECMWF ERA5 Reanalysis (Single Levels, Pressure Levels, and Waves)",
        "category": "reanalysis",
        "canonical_variables": [
            # Single-level / Surface (sfc)
            "2m_temperature",
            "2m_dewpoint_temperature",
            "10m_u_component_of_wind",
            "10m_v_component_of_wind",
            "100m_u_component_of_wind",
            "100m_v_component_of_wind",
            "10m_wind_gust_since_previous_post_processing",
            "total_precipitation",
            "surface_pressure",
            "mean_sea_level_pressure",
            "boundary_layer_height",
            "cloud_base_height",
            "skin_temperature",
            "sea_surface_temperature",
            "total_cloud_cover",
            "high_cloud_cover",
            "medium_cloud_cover",
            "low_cloud_cover",
            "surface_solar_radiation_downwards",
            "total_sky_direct_solar_radiation_at_surface",
            "surface_thermal_radiation_downwards",
            "surface_sensible_heat_flux",
            "surface_latent_heat_flux",
            "toa_incident_solar_radiation",
            "convective_precipitation",
            "large_scale_precipitation",
            "convective_available_potential_energy",
            "convective_inhibition",
            "total_column_water_vapour",
            "volumetric_soil_water_layer_1",
            # Pressure-level (pl)
            "temperature",
            "specific_humidity",
            "relative_humidity",
            "u_component_of_wind",
            "v_component_of_wind",
            "vertical_velocity",
            "geopotential",
            "specific_cloud_liquid_water_content",
            "specific_cloud_ice_water_content",
            # Wave (wav)
            "significant_height_of_combined_wind_waves_and_swell",
            "mean_wave_direction",
            "mean_wave_period",
        ],
        "aliases": {
            "t2m": "2m_temperature",
            "2t": "2m_temperature",
            "temp": "2m_temperature",
            "d2m": "2m_dewpoint_temperature",
            "2d": "2m_dewpoint_temperature",
            "dewpoint": "2m_dewpoint_temperature",
            "u10": "10m_u_component_of_wind",
            "10u": "10m_u_component_of_wind",
            "v10": "10m_v_component_of_wind",
            "10v": "10m_v_component_of_wind",
            "u100": "100m_u_component_of_wind",
            "100u": "100m_u_component_of_wind",
            "v100": "100m_v_component_of_wind",
            "100v": "100m_v_component_of_wind",
            "fg10": "10m_wind_gust_since_previous_post_processing",
            "10fg": "10m_wind_gust_since_previous_post_processing",
            "tp": "total_precipitation",
            "precip": "total_precipitation",
            "precipitation": "total_precipitation",
            "prcp": "total_precipitation",
            "sp": "surface_pressure",
            "msl": "mean_sea_level_pressure",
            "mslp": "mean_sea_level_pressure",
            "blh": "boundary_layer_height",
            "cbh": "cloud_base_height",
            "skt": "skin_temperature",
            "sst": "sea_surface_temperature",
            "tcc": "total_cloud_cover",
            "ssrd": "surface_solar_radiation_downwards",
            "fdir": "total_sky_direct_solar_radiation_at_surface",
            "strd": "surface_thermal_radiation_downwards",
            "sshf": "surface_sensible_heat_flux",
            "slhf": "surface_latent_heat_flux",
            "cape": "convective_available_potential_energy",
            "cin": "convective_inhibition",
            "t": "temperature",
            "q": "specific_humidity",
            "r": "relative_humidity",
            "rh": "relative_humidity",
            "u": "u_component_of_wind",
            "v": "v_component_of_wind",
            "w": "vertical_velocity",
            "z": "geopotential",
            "swh": "significant_height_of_combined_wind_waves_and_swell",
            "mwd": "mean_wave_direction",
            "mwp": "mean_wave_period",
        },
    },
    "tahmo": {
        "description": "Trans-African Hydro-Meteorological Observatory (TAHMO) Ground Stations",
        "category": "in_situ",
        "canonical_variables": [
            "surface_pressure",
            "convective_precipitation",
            "water_depth",
            "electrical_conductivity",
            "pore_water_electrical_conductivity",
            "humidity_sensor_temperature",
            "logger_battery_voltage",
            "lightning_distance",
            "lightning_strike_count",
            "logger_pressure",
            "logger_temperature",
            "matric_potential",
            "precipitation_drop_count",
            "total_precipitation",
            "precipitation_tip_count",
            "permittivity_pore_water",
            "relative_humidity",
            "rain_rate",
            "sunshine_duration",
            "soil_moisture",
            "surface_solar_radiation_downwards",
            "surface_downwelling_shortwave_flux",
            "canopy_temperature",
            "2m_dewpoint_temperature",
            "2m_temperature",
            "precipitation_temperature",
            "uv_index",
            "vapor_pressure",
            "wind_from_direction",
            "wind_speed_of_gust",
            "water_level",
            "water_discharge",
            "wind_speed",
            "water_velocity",
        ],
        "aliases": {
            "ap": "surface_pressure",
            "pres": "surface_pressure",
            "pressure": "surface_pressure",
            "cp": "convective_precipitation",
            "cumulative_precip": "convective_precipitation",
            "cumulative_precipitation": "convective_precipitation",
            "dw": "water_depth",
            "ec": "electrical_conductivity",
            "soil_electrical_conductivity": "electrical_conductivity",
            "ew": "pore_water_electrical_conductivity",
            "ht": "humidity_sensor_temperature",
            "lb": "logger_battery_voltage",
            "logger_battery": "logger_battery_voltage",
            "ld": "lightning_distance",
            "le": "lightning_strike_count",
            "lightning_events": "lightning_strike_count",
            "lp": "logger_pressure",
            "lt": "logger_temperature",
            "mp": "matric_potential",
            "pd": "precipitation_drop_count",
            "pr": "total_precipitation",
            "precip": "total_precipitation",
            "precipitation": "total_precipitation",
            "pt": "precipitation_tip_count",
            "pw": "permittivity_pore_water",
            "rh": "relative_humidity",
            "rn": "rain_rate",
            "sd": "sunshine_duration",
            "sm": "soil_moisture",
            "volumetric_soil_moisture": "soil_moisture",
            "sr": "surface_downwelling_shortwave_flux",
            "rad": "surface_downwelling_shortwave_flux",
            "solar_radiation": "surface_downwelling_shortwave_flux",
            "ssrd": "surface_solar_radiation_downwards",
            "tc": "canopy_temperature",
            "td": "2m_dewpoint_temperature",
            "dewpoint": "2m_dewpoint_temperature",
            "dew_point_temperature": "2m_dewpoint_temperature",
            "te": "2m_temperature",
            "temp": "2m_temperature",
            "temperature": "2m_temperature",
            "tp": "precipitation_temperature",
            "uv": "uv_index",
            "vp": "vapor_pressure",
            "wd": "wind_from_direction",
            "wg": "wind_speed_of_gust",
            "wind_gust": "wind_speed_of_gust",
            "gust": "wind_speed_of_gust",
            "wl": "water_level",
            "wq": "water_discharge",
            "ws": "wind_speed",
            "wv": "water_velocity",
        },
    },
    "ghcnd": {
        "description": "NOAA Global Historical Climatology Network (GHCN-Daily & GHCN-Hourly)",
        "category": "in_situ",
        "canonical_variables": [
            "2m_temperature",
            "2m_temperature_max",
            "2m_temperature_min",
            "2m_temperature_maximum",
            "2m_temperature_minimum",
            "2m_dewpoint_temperature",
            "diurnal_temperature_range",
            "total_precipitation",
            "multiday_precipitation",
            "multiday_precipitation_days",
            "snowfall",
            "snow_depth",
            "wind_speed",
            "wind_from_direction",
            "wind_speed_of_gust",
            "relative_humidity",
            "surface_pressure",
            "mean_sea_level_pressure",
            "thunderstorm_indicator",
            "dust_haze_indicator",
            "evaporation",
        ],
        "aliases": {
            "t2m": "2m_temperature",
            "t2m_max": "2m_temperature_max",
            "t2m_min": "2m_temperature_min",
            "t2m_mean": "2m_temperature",
            "tmax": "2m_temperature_max",
            "tmin": "2m_temperature_min",
            "tavg": "2m_temperature",
            "dtr": "diurnal_temperature_range",
            "temperature": "2m_temperature",
            "dewpoint": "2m_dewpoint_temperature",
            "precipitation": "total_precipitation",
            "prcp": "total_precipitation",
            "pr": "total_precipitation",
            "mdpr": "multiday_precipitation",
            "dapr": "multiday_precipitation_days",
            "snow": "snowfall",
            "snwd": "snow_depth",
            "awnd": "wind_speed",
            "awdr": "wind_from_direction",
            "wsfg": "wind_speed_of_gust",
            "wind_gust": "wind_speed_of_gust",
            "rhav": "relative_humidity",
            "stp": "surface_pressure",
            "slp": "mean_sea_level_pressure",
            "wt03": "thunderstorm_indicator",
            "wt08": "dust_haze_indicator",
            "tobs": "2m_temperature",
            "observation_temperature": "2m_temperature",
            "evap": "evaporation",
        },
    },
    "cds_insitu": {
        "description": "Copernicus Climate Data Store In-Situ Surface Observations",
        "category": "in_situ",
        "canonical_variables": [
            "2m_temperature",
            "2m_dewpoint_temperature",
            "total_precipitation",
            "surface_pressure",
            "mean_sea_level_pressure",
            "relative_humidity",
            "wind_speed",
            "wind_from_direction",
            "snowfall",
            "snow_depth",
            "snow_water_equivalent",
        ],
        "aliases": {
            "air_temperature": "2m_temperature",
            "dew_point_temperature": "2m_dewpoint_temperature",
            "precipitation_amount": "total_precipitation",
            "accumulated_precipitation": "total_precipitation",
            "surface_air_pressure": "surface_pressure",
            "air_pressure": "surface_pressure",
            "air_pressure_at_mean_sea_level": "mean_sea_level_pressure",
            "air_pressure_at_sea_level": "mean_sea_level_pressure",
            "fresh_snow": "snowfall",
            "temperature": "2m_temperature",
            "dewpoint": "2m_dewpoint_temperature",
            "precipitation": "total_precipitation",
            "pressure": "surface_pressure",
        },
    },
}

# Construct inverted index mapping variable names/aliases to provider extractors
CANONICAL_VARIABLE_EXTRACTOR_MAP: Dict[str, List[str]] = {}
for _ext_name, _ext_info in GLOBAL_EXTRACTOR_VARIABLE_REGISTRY.items():
    for _can_var in _ext_info["canonical_variables"]:
        CANONICAL_VARIABLE_EXTRACTOR_MAP.setdefault(_can_var, []).append(_ext_name)
    for _alias, _can_var in _ext_info.get("aliases", {}).items():
        if _alias not in CANONICAL_VARIABLE_EXTRACTOR_MAP:
            CANONICAL_VARIABLE_EXTRACTOR_MAP[_alias] = []
        if _ext_name not in CANONICAL_VARIABLE_EXTRACTOR_MAP[_alias]:
            CANONICAL_VARIABLE_EXTRACTOR_MAP[_alias].append(_ext_name)

# Operational temporal bounds for known extractors
EXTRACTOR_OPERATIONAL_BOUNDS: Dict[str, Tuple[pd.Timestamp, pd.Timestamp]] = {
    "era5": (pd.Timestamp("1940-01-01"), pd.Timestamp.now() - pd.Timedelta(days=5)),
    "imerg": (pd.Timestamp("2000-06-01"), pd.Timestamp.now()),
    "tahmo": (pd.Timestamp("2014-01-01"), pd.Timestamp.now()),
    "ghcnd": (pd.Timestamp("1880-01-01"), pd.Timestamp.now()),
    "cds_insitu": (pd.Timestamp("1900-01-01"), pd.Timestamp.now()),
}

# Station network pattern heuristics
STATION_NETWORK_PATTERNS: Dict[str, Dict[str, Any]] = {
    "tahmo": {
        "regex": re.compile(r"^TA\d{4,6}$", re.IGNORECASE),
        "description": "TAHMO weather station (format: TA#####)",
        "extractor": "tahmo",
        "sample": "TA00185",
    },
    "ghcn": {
        "regex": re.compile(r"^[A-Z]{2}[A-Z0-9]{9}$"),
        "description": "NOAA GHCN 11-character station identifier",
        "extractor": "ghcnd",
        "sample": "KE000063740",
    },
    "cds_insitu": {
        "regex": re.compile(r"^(?:\d{5}|\d+-\d+-\d+-\w+)$"),
        "description": "WMO 5-digit index or WIGOS station identifier",
        "extractor": "cds_insitu",
        "sample": "63740",
    },
    "icao_kmd": {
        "regex": re.compile(r"^[A-Z]{4}$"),
        "description": "ICAO airport code / Kenya Meteorological Department synoptic station",
        "extractor": "ghcnd",
        "sample": "KEMU",
    },
}


# =====================================================================
# 5. CRS Compliance and Spatial Standardization
# =====================================================================

def find_spatial_dimensions(
    ds: Union[xr.Dataset, xr.DataArray]
) -> Tuple[Optional[str], Optional[str]]:
    """
    Identify latitude and longitude dimension or coordinate names in an xarray object.

    Prefers actual spatial dimension names (e.g., ('latitude', 'longitude'),
    ('lat', 'lon'), ('y', 'x')) before falling back to non-dimension coordinates.

    Mathematical docstring:
    Input ds: Dataset or DataArray with arbitrary coordinate labels.
    Output: (lat_name, lon_name) strings if identified, else (None, None).
    """
    lat_candidates = ("latitude", "lat", "y", "LAT", "LATITUDE", "Y")
    lon_candidates = ("longitude", "lon", "long", "x", "LON", "LONGITUDE", "X")

    lat_dim: Optional[str] = None
    lon_dim: Optional[str] = None

    for candidate in lat_candidates:
        if candidate in ds.dims:
            lat_dim = candidate
            break
    if lat_dim is None:
        for candidate in lat_candidates:
            if candidate in ds.coords:
                lat_dim = candidate
                break

    for candidate in lon_candidates:
        if candidate in ds.dims:
            lon_dim = candidate
            break
    if lon_dim is None:
        for candidate in lon_candidates:
            if candidate in ds.coords:
                lon_dim = candidate
                break

    return lat_dim, lon_dim


def _sort_coord_ascending(ds: xr.Dataset, dim: str) -> xr.Dataset:
    """Lazily sort a 1D coordinate dimension into monotonically ascending order."""
    if dim not in ds.coords or ds.sizes.get(dim, 0) <= 1:
        return ds
    vals = np.asarray(ds[dim].values)
    diffs = np.diff(vals)
    if bool(np.all(diffs >= 0)):
        return ds
    if bool(np.all(diffs <= 0)):
        return ds.isel({dim: slice(None, None, -1)})
    return ds.sortby(dim)


def slice_bbox_lon_aware(
    ds: xr.Dataset,
    bbox: SpatialBoundingBox,
    lat_dim: str = "latitude",
    lon_dim: str = "longitude",
) -> xr.Dataset:
    """
    Slice an xarray Dataset to ``bbox`` handling both ``[-180, 180]`` and ``[0, 360)``
    longitude conventions and ascending or descending latitude/longitude coordinates.

    When the dataset uses ``[0, 360)`` longitudes and ``bbox`` spans the prime meridian
    (``lon_min < 0 <= lon_max``), the query is split across ``[lon_min + 360, 360)`` and
    ``[0, lon_max]``, concatenated along ``lon_dim``, wrapped to ``[-180, 180]``, and
    sorted monotonically ascending along both ``lat_dim`` and ``lon_dim``.

    Mathematical docstring:
    Input ds: Gridded tensor of shape (..., N_lat, N_lon), lon in [0, 360) or [-180, 180].
    Input bbox: [lat_min, lat_max] x [lon_min, lon_max] subset of [-90, 90] x [-180, 180].
    Output ds_sub: Sliced tensor of shape (..., M_lat, M_lon) with ascending
                   lat in [lat_min, lat_max] and ascending lon in [lon_min, lon_max] subset [-180, 180].
    Complexity: O(N_lat + N_lon) index selection; Dask array laziness preserved.

    Parameters
    ----------
    ds : xr.Dataset
        Input gridded dataset.
    bbox : SpatialBoundingBox
        Target spatial bounding box in WGS 84 ``[-180, 180]`` degrees.
    lat_dim : str, default 'latitude'
        Name of the latitude dimension/coordinate. Falls back to auto-detection if absent.
    lon_dim : str, default 'longitude'
        Name of the longitude dimension/coordinate. Falls back to auto-detection if absent.

    Returns
    -------
    xr.Dataset
        Spatially clipped dataset with longitudes in ``[-180, 180]`` and both
        spatial coordinates sorted monotonically ascending.
    """
    parsed_bbox = bbox if isinstance(bbox, SpatialBoundingBox) else parse_spatial_bbox(bbox)
    if parsed_bbox is None:
        return ds

    if (lat_dim not in ds.dims and lat_dim not in ds.coords) or (
        lon_dim not in ds.dims and lon_dim not in ds.coords
    ):
        det_lat, det_lon = find_spatial_dimensions(ds)
        if det_lat is not None and (lat_dim not in ds.dims and lat_dim not in ds.coords):
            lat_dim = det_lat
        if det_lon is not None and (lon_dim not in ds.dims and lon_dim not in ds.coords):
            lon_dim = det_lon

    if lat_dim not in ds.coords or lon_dim not in ds.coords:
        raise SpatialCoverageError(
            f"Cannot slice bbox: missing spatial coordinates ({lat_dim!r}, {lon_dim!r}) in dataset."
        )

    # 1. Order-aware latitude slice (handles both ascending and descending latitude grids)
    lat_vals = np.asarray(ds[lat_dim].values)
    lat_desc = bool(lat_vals.size >= 2 and lat_vals[0] > lat_vals[-1])
    lat_slice = slice(parsed_bbox.lat_max, parsed_bbox.lat_min) if lat_desc else slice(parsed_bbox.lat_min, parsed_bbox.lat_max)
    ds_lat = ds.sel({lat_dim: lat_slice})

    # 2. Longitude convention detection & slicing
    lon_vals = np.asarray(ds_lat[lon_dim].values)
    if lon_vals.size == 0:
        return _sort_coord_ascending(ds_lat, lat_dim)

    lon_desc = bool(lon_vals.size >= 2 and lon_vals[0] > lon_vals[-1])
    uses_0_360 = bool(np.nanmax(lon_vals) > 180.0 and np.nanmin(lon_vals) >= -1e-6)
    orig_lon_attrs = dict(ds_lat[lon_dim].attrs)

    def _lon_slice(lo: float, hi: float) -> slice:
        return slice(hi, lo) if lon_desc else slice(lo, hi)

    if uses_0_360:
        if parsed_bbox.lon_min < 0.0 <= parsed_bbox.lon_max:
            # Split across prime meridian: [lon_min + 360, 360) U [0, lon_max]
            west_lo = parsed_bbox.lon_min + 360.0
            if parsed_bbox.lon_min <= -180.0 and parsed_bbox.lon_max >= 180.0:
                # Avoid duplicating the antimeridian point 180.0 present in [0, 180]
                west_lo = 180.0 + 1e-9
            west_hi = 360.0 - 1e-9

            ds_west = ds_lat.sel({lon_dim: _lon_slice(west_lo, west_hi)})
            ds_east = ds_lat.sel({lon_dim: _lon_slice(0.0, parsed_bbox.lon_max)})

            if ds_west.sizes.get(lon_dim, 0) > 0:
                west_lon = ds_west[lon_dim] - 360.0
                west_lon.attrs = orig_lon_attrs
                ds_west = ds_west.assign_coords({lon_dim: west_lon})

            if ds_west.sizes.get(lon_dim, 0) > 0 and ds_east.sizes.get(lon_dim, 0) > 0:
                ds_sub = xr.concat([ds_west, ds_east], dim=lon_dim)
            elif ds_west.sizes.get(lon_dim, 0) > 0:
                ds_sub = ds_west
            else:
                ds_sub = ds_east
        elif parsed_bbox.lon_max < 0.0:
            # Entirely in Western Hemisphere -> shift query to [180, 360)
            ds_sub = ds_lat.sel({lon_dim: _lon_slice(parsed_bbox.lon_min + 360.0, parsed_bbox.lon_max + 360.0)})
            if ds_sub.sizes.get(lon_dim, 0) > 0:
                wrapped = ds_sub[lon_dim] - 360.0
                wrapped.attrs = orig_lon_attrs
                ds_sub = ds_sub.assign_coords({lon_dim: wrapped})
        else:
            # Entirely in Eastern Hemisphere [0, 180]
            ds_sub = ds_lat.sel({lon_dim: _lon_slice(parsed_bbox.lon_min, parsed_bbox.lon_max)})
    else:
        ds_sub = ds_lat.sel({lon_dim: _lon_slice(parsed_bbox.lon_min, parsed_bbox.lon_max)})

    # Ensure any residual >180 longitudes are normalized to [-180, 180]
    if ds_sub.sizes.get(lon_dim, 0) > 0 and bool(np.nanmax(ds_sub[lon_dim].values) > 180.0):
        wrapped = xr.where(ds_sub[lon_dim] > 180.0, ds_sub[lon_dim] - 360.0, ds_sub[lon_dim])
        wrapped.attrs = orig_lon_attrs
        ds_sub = ds_sub.assign_coords({lon_dim: wrapped})

    # 3. Sort both latitude and longitude monotonically ascending
    ds_sub = _sort_coord_ascending(ds_sub, lat_dim)
    ds_sub = _sort_coord_ascending(ds_sub, lon_dim)
    return ds_sub


def enforce_wgs84_crs(
    ds: xr.Dataset,
    standardize_names: bool = True,
    wrap_lon_to_180: bool = True,
    grid_mapping_name: str = "spatial_ref",
    sort_coords: bool = True,
) -> xr.Dataset:
    """
    Enforce WGS 84 (EPSG:4326) CRS compliance in an xarray.Dataset for gridded products.

    Operations:
    1. Detects spatial dimensions and coordinates (``(y, x)``, ``(lat, lon)``,
       ``(latitude, longitude)``, and uppercase variants).
    2. Standardizes dimension names to ``('latitude', 'longitude')`` if ``standardize_names=True``.
    3. Normalizes longitude coordinates from ``[0, 360)`` to ``[-180, 180]`` degrees east if
       ``wrap_lon_to_180=True``, preserving Dask chunking lazily.
    4. Sorts both latitude and longitude coordinates monotonically ascending if ``sort_coords=True``.
    5. Enforces CF-compliant standard attributes (``standard_name``, ``units``, ``axis``) on coordinates.
    6. Injects CF grid_mapping container variable (``spatial_ref``) with complete OGC WKT parameters.
    7. Attaches ``grid_mapping`` attribute to all multi-dimensional spatial data variables.
    8. Employs rioxarray ``write_crs`` if rioxarray is installed; falls back to pyproj or native CF attributes.

    Mathematical docstring:
    Input ds: Dataset of shape (..., N_lat, N_lon) with coordinates in degrees.
    Output ds: Dataset of shape (..., N_lat, N_lon) with ascending WGS 84 coordinates and CF grid_mapping.
    Complexity: O(N_lat + N_lon) metadata and coordinate alignment; lazy dask evaluation preserved.

    Parameters
    ----------
    ds : xr.Dataset
        Input gridded weather dataset (ERA5, IMERG, topography, etc.).
    standardize_names : bool, default True
        Whether to rename spatial dimensions (``y/x``, ``lat/lon``) to ``latitude`` and ``longitude``.
    wrap_lon_to_180 : bool, default True
        Whether to wrap longitudes > 180 to ``[-180, 180]`` degrees east.
    grid_mapping_name : str, default 'spatial_ref'
        Name of the CF coordinate reference variable to inject.
    sort_coords : bool, default True
        Whether to ensure both latitude and longitude coordinates are sorted monotonically ascending.

    Returns
    -------
    xr.Dataset
        CRS-compliant, immutable xarray Dataset.
    """
    ds_out = ds.copy(deep=False)
    lat_dim, lon_dim = find_spatial_dimensions(ds_out)

    if lat_dim is None or lon_dim is None:
        logger.warning("Could not identify spatial dimensions for CRS enforcement; leaving dataset unchanged.")
        return ds_out

    # 1. Standardize coordinate/dimension names (y/x, lat/lon -> latitude/longitude)
    rename_dict: Dict[str, str] = {}
    if standardize_names:
        if lat_dim != "latitude":
            if "latitude" in ds_out.coords and "latitude" not in ds_out.dims:
                ds_out = ds_out.drop_vars("latitude")
            rename_dict[lat_dim] = "latitude"
        if lon_dim != "longitude":
            if "longitude" in ds_out.coords and "longitude" not in ds_out.dims:
                ds_out = ds_out.drop_vars("longitude")
            rename_dict[lon_dim] = "longitude"
        if rename_dict:
            ds_out = ds_out.rename(rename_dict)
            lat_dim = "latitude"
            lon_dim = "longitude"

    # 2. Normalize longitude from [0, 360) to [-180, 180]
    lon_vals = np.asarray(ds_out[lon_dim].values)
    if wrap_lon_to_180 and lon_vals.size > 0 and bool(np.nanmax(lon_vals) > 180.0):
        orig_attrs = dict(ds_out[lon_dim].attrs)
        wrapped = xr.where(ds_out[lon_dim] > 180.0, ds_out[lon_dim] - 360.0, ds_out[lon_dim])
        wrapped.attrs = orig_attrs
        ds_out = ds_out.assign_coords({lon_dim: wrapped})

    # 3. Sort latitude and longitude coordinates monotonically ascending (lazily)
    if sort_coords:
        ds_out = _sort_coord_ascending(ds_out, lat_dim)
        ds_out = _sort_coord_ascending(ds_out, lon_dim)
    elif wrap_lon_to_180 and ds_out.sizes.get(lon_dim, 0) > 1:
        if not bool(np.all(np.diff(ds_out[lon_dim].values) >= 0)):
            ds_out = ds_out.sortby(lon_dim)

    # 4. Coordinate sanity verification
    if ds_out.sizes.get(lat_dim, 0) > 0:
        min_lat = float(np.nanmin(ds_out[lat_dim].values))
        max_lat = float(np.nanmax(ds_out[lat_dim].values))
        if not (-90.001 <= min_lat <= 90.001 and -90.001 <= max_lat <= 90.001):
            raise CRSComplianceError(f"Latitude out of physical range [-90, 90]: [{min_lat}, {max_lat}]")
    if ds_out.sizes.get(lon_dim, 0) > 0:
        min_lon = float(np.nanmin(ds_out[lon_dim].values))
        max_lon = float(np.nanmax(ds_out[lon_dim].values))
        if not (-180.001 <= min_lon <= 180.001 and -180.001 <= max_lon <= 180.001):
            raise CRSComplianceError(f"Longitude out of standard range [-180, 180]: [{min_lon}, {max_lon}]")

    # 5. Enforce CF coordinate attributes
    ds_out[lat_dim].attrs.update({
        "standard_name": "latitude",
        "long_name": "latitude",
        "units": "degrees_north",
        "axis": "Y",
    })
    ds_out[lon_dim].attrs.update({
        "standard_name": "longitude",
        "long_name": "longitude",
        "units": "degrees_east",
        "axis": "X",
    })

    global _RIOXARRAY_CRS_FAILED

    # 6. Build CF grid_mapping attributes (cached once per process with static fallback)
    cf_attrs: Dict[str, Any] = _get_wgs84_cf_attributes().copy()

    # 7. Inject CF grid mapping scalar container
    if grid_mapping_name in ds_out.coords:
        ds_out = ds_out.drop_vars(grid_mapping_name)
    ds_out[grid_mapping_name] = xr.DataArray(np.int32(0), attrs=cf_attrs.copy())

    # 8. Tag all multi-dimensional spatial data variables with grid_mapping
    for var_name, da in ds_out.data_vars.items():
        if var_name != grid_mapping_name:
            if lat_dim in da.dims and lon_dim in da.dims:
                da.attrs["grid_mapping"] = grid_mapping_name

    # 9. rioxarray integration if available (bypassed after first failure via circuit breaker)
    if HAS_RIOXARRAY:
        with _CRS_LOCK:
            rio_disabled = _RIOXARRAY_CRS_FAILED
        if not rio_disabled:
            crs_input = str(cf_attrs.get("crs_wkt") or "").strip() or "EPSG:4326"
            try:
                ds_out = ds_out.rio.write_crs(crs_input, grid_mapping_name=grid_mapping_name, inplace=False)
                ds_out = ds_out.rio.set_spatial_dims(x_dim=lon_dim, y_dim=lat_dim, inplace=False)
            except Exception as exc:
                should_warn = False
                with _CRS_LOCK:
                    if not _RIOXARRAY_CRS_FAILED:
                        _RIOXARRAY_CRS_FAILED = True
                        should_warn = True
                if should_warn:
                    logger.warning(
                        "rioxarray write_crs failed for EPSG:4326 (%s); falling back to native "
                        "CF-1.8 spatial_ref metadata and disabling rioxarray CRS calls for this process.",
                        exc,
                    )

    if grid_mapping_name in ds_out.variables:
        for attr_k, attr_v in cf_attrs.items():
            ds_out[grid_mapping_name].attrs.setdefault(attr_k, attr_v)
        ds_out[grid_mapping_name].attrs["epsg_code"] = "EPSG:4326"

    for var_name, da in ds_out.data_vars.items():
        if var_name != grid_mapping_name:
            if lat_dim in da.dims and lon_dim in da.dims:
                da.encoding.pop("grid_mapping", None)
                da.attrs["grid_mapping"] = grid_mapping_name

    return ds_out


def validate_gridded_dataset(
    ds: xr.Dataset,
    bbox: Optional[Union[SpatialBoundingBox, Sequence[float], str]] = None,
    *,
    product_name: str = "gridded",
    require_crs: bool = False,
    strict: bool = True,
) -> CRSValidationResult:
    """
    Validate spatial coordinates, physical WGS 84 bounds, optional CRS metadata, and
    spatial coverage against a requested bounding box ``bbox``.

    Mathematical docstring:
    Input ds: Gridded Dataset with spatial domain [lat_ds_min, lat_ds_max] x [lon_ds_min, lon_ds_max].
    Input bbox (optional): Requested domain [lat_min, lat_max] x [lon_min, lon_max].
    Check: Verifies intersection is non-empty when bbox is supplied, raising SpatialCoverageError
           if disjoint (strict=True).

    Parameters
    ----------
    ds : xr.Dataset
        Gridded dataset to validate.
    bbox : Optional[Union[SpatialBoundingBox, Sequence[float], str]], default None
        Optional requested spatial bounding box to check coverage against.
    product_name : str, default 'gridded'
        Human-readable product identifier for diagnostic messages.
    require_crs : bool, default False
        If True, require CF grid_mapping metadata and coordinate units in addition to
        spatial coverage checks.
    strict : bool, default True
        If True, raise SpatialCoverageError / CRSComplianceError on validation failure.

    Returns
    -------
    CRSValidationResult
        Structured validation container including bounds and any issues.
    """
    crs_res = validate_crs_compliance(ds, strict=False)
    issues: List[str] = list(crs_res.issues) if require_crs else [
        msg for msg in crs_res.issues
        if "Missing recognized spatial dimensions" in msg
        or "Latitude bounds" in msg
        or "Longitude bounds" in msg
    ]

    lat_dim, lon_dim = crs_res.spatial_dims
    parsed_bbox = parse_spatial_bbox(bbox) if bbox is not None else None

    if parsed_bbox is not None:
        if lat_dim is None or lon_dim is None:
            msg = f"[{product_name}] Cannot verify bbox coverage: missing spatial dimensions."
            issues.append(msg)
            if strict:
                raise SpatialCoverageError(msg)
        else:
            lat_vals = np.asarray(ds[lat_dim].values)
            lon_vals = np.asarray(ds[lon_dim].values)
            if lat_vals.size == 0 or lon_vals.size == 0:
                msg = f"[{product_name}] Gridded dataset has empty spatial coordinates for bbox {parsed_bbox}."
                issues.append(msg)
                if strict:
                    raise SpatialCoverageError(msg)
            else:
                if bool(np.nanmax(lon_vals) > 180.0):
                    lon_vals = np.where(lon_vals > 180.0, lon_vals - 360.0, lon_vals)
                grid_lat_min, grid_lat_max = float(np.nanmin(lat_vals)), float(np.nanmax(lat_vals))
                grid_lon_min, grid_lon_max = float(np.nanmin(lon_vals)), float(np.nanmax(lon_vals))

                if (
                    parsed_bbox.lat_max < grid_lat_min
                    or parsed_bbox.lat_min > grid_lat_max
                    or parsed_bbox.lon_max < grid_lon_min
                    or parsed_bbox.lon_min > grid_lon_max
                ):
                    msg = (
                        f"[{product_name}] Requested bbox {parsed_bbox} is completely outside "
                        f"the dataset's native bounds: lat=[{grid_lat_min}, {grid_lat_max}], "
                        f"lon=[{grid_lon_min}, {grid_lon_max}]."
                    )
                    issues.append(msg)
                    if strict:
                        raise SpatialCoverageError(msg)

    is_compliant = len(issues) == 0
    result = CRSValidationResult(
        is_compliant=is_compliant,
        epsg_code=crs_res.epsg_code if is_compliant else None,
        crs_name=crs_res.crs_name,
        spatial_dims=crs_res.spatial_dims,
        lat_bounds=crs_res.lat_bounds,
        lon_bounds=crs_res.lon_bounds,
        has_grid_mapping=crs_res.has_grid_mapping,
        issues=issues,
    )

    if strict and not is_compliant:
        raise CRSComplianceError(f"[{product_name}] Gridded dataset validation failed: {'; '.join(issues)}")

    return result


def validate_crs_compliance(
    ds: Union[xr.Dataset, xr.DataArray],
    target_epsg: int = 4326,
    strict: bool = False,
) -> CRSValidationResult:
    """
    Validate that an xarray Dataset conforms to WGS 84 (EPSG:4326) CF conventions.

    Mathematical docstring:
    Input ds: Dataset or DataArray with spatial dimensions.
    Output: CRSValidationResult capturing compliance status, coordinate bounds, and diagnostic issues.

    Parameters
    ----------
    ds : Union[xr.Dataset, xr.DataArray]
        Dataset or DataArray to validate.
    target_epsg : int, default 4326
        Target EPSG coordinate reference code.
    fixed : bool, default False
        If True, raises CRSComplianceError on non-compliance.

    Returns
    -------
    CRSValidationResult
        Structured validation outcome.
    """
    issues: List[str] = []
    lat_dim, lon_dim = find_spatial_dimensions(ds)

    if lat_dim is None or lon_dim is None:
        issues.append("Missing recognized spatial dimensions (latitude/lat/y and longitude/lon/x).")
        result = CRSValidationResult(
            is_compliant=False,
            epsg_code=None,
            crs_name=None,
            spatial_dims=(lat_dim, lon_dim),
            issues=issues,
        )
        if strict:
            raise CRSComplianceError(f"CRS non-compliant: {issues}")
        return result

    lat_vals = ds[lat_dim].values
    lon_vals = ds[lon_dim].values
    lat_bounds = (float(np.min(lat_vals)), float(np.max(lat_vals)))
    lon_bounds = (float(np.min(lon_vals)), float(np.max(lon_vals)))

    if not (-90.001 <= lat_bounds[0] and lat_bounds[1] <= 90.001):
        issues.append(f"Latitude bounds [{lat_bounds[0]}, {lat_bounds[1]}] exceed physical range [-90, 90].")
    if not (-180.001 <= lon_bounds[0] and lon_bounds[1] <= 180.001):
        issues.append(f"Longitude bounds [{lon_bounds[0]}, {lon_bounds[1]}] unnormalized; exceeds [-180, 180].")

    # Check CF coordinate attributes
    lat_units = str(ds[lat_dim].attrs.get("units", "")).lower()
    lon_units = str(ds[lon_dim].attrs.get("units", "")).lower()
    if lat_units not in ("degrees_north", "degree_north", "degree_n", "degrees_n"):
        issues.append(f"Latitude units '{lat_units}' non-standard; expected 'degrees_north'.")
    if lon_units not in ("degrees_east", "degree_east", "degree_e", "degrees_e"):
        issues.append(f"Longitude units '{lon_units}' non-standard; expected 'degrees_east'.")

    # Check CF grid_mapping container
    has_grid_mapping = False
    epsg_detected: Optional[int] = None
    crs_name: Optional[str] = None

    if isinstance(ds, xr.Dataset):
        for candidate_var in ("spatial_ref", "crs", "grid_mapping"):
            if candidate_var in ds:
                gm_attrs = ds[candidate_var].attrs
                if gm_attrs.get("grid_mapping_name") == "latitude_longitude" or "EPSG:4326" in str(gm_attrs.get("epsg_code", "")):
                    has_grid_mapping = True
                    epsg_detected = 4326
                    crs_name = gm_attrs.get("geographic_crs_name", "WGS 84")
                    break

        if not has_grid_mapping:
            issues.append("Missing CF grid_mapping container variable ('spatial_ref' or 'crs').")

    is_compliant = len(issues) == 0
    result = CRSValidationResult(
        is_compliant=is_compliant,
        epsg_code=epsg_detected if is_compliant else None,
        crs_name=crs_name,
        spatial_dims=(lat_dim, lon_dim),
        lat_bounds=lat_bounds,
        lon_bounds=lon_bounds,
        has_grid_mapping=has_grid_mapping,
        issues=issues,
    )

    if strict and not is_compliant:
        raise CRSComplianceError(f"Dataset fails WGS 84 CRS compliance: {'; '.join(issues)}")

    return result


# =====================================================================
# 6. Centralized Safe Validation Interface
# =====================================================================

def detect_station_network_heuristic(station_id: str) -> Optional[str]:
    """
    Detect the likely observing network of a station identifier using pattern heuristics.

    Supported network patterns:
    - 'tahmo': TA##### (e.g., TA00185)
    - 'ghcn': 11 alphanumeric characters starting with 2-letter country code (e.g. KE000063740)
    - 'cds_insitu': 5-digit WMO index (e.g. 63740) or standard WIGOS string
    - 'icao_kmd': 4-letter alphabetic ICAO/KMD code (e.g., KEMU, HKMO, HKEL, HKJK)
    """
    clean_id = str(station_id).strip()
    for net_name, info in STATION_NETWORK_PATTERNS.items():
        if info["regex"].match(clean_id):
            return net_name
    return None


def _lookup_registry_variable_pool(extractor_name: str) -> Set[str]:
    """Resolve valid variable names and aliases from SourceRegistry without heavy imports."""
    if not extractor_name:
        return set()
    try:
        from .registry import SourceRegistry

        if not SourceRegistry.has(extractor_name):
            return set()
        spec = SourceRegistry.get(extractor_name)
    except Exception:
        return set()

    pool: Set[str] = set()
    for key, var_spec in spec.variables.items():
        pool.add(key)
        pool.add(key.lower())
        pool.add(var_spec.canonical_name)
        pool.add(var_spec.canonical_name.lower())
        for alias in var_spec.aliases:
            pool.add(alias)
            pool.add(alias.lower())
    return pool


def suggest_extractor_for_variable(variable_name: str) -> List[str]:
    """
    Identify which MasharikiWeather extractors support a given meteorological variable.

    Mathematical docstring:
    Input variable_name: String query.
    Output: List of extractor names supporting the variable or its aliases.
    """
    clean = str(variable_name).strip().lower().replace(" ", "_")
    found: List[str] = []
    if clean in CANONICAL_VARIABLE_EXTRACTOR_MAP:
        found.extend(CANONICAL_VARIABLE_EXTRACTOR_MAP[clean])

    # Augment with registered plugin sources from SourceRegistry
    try:
        from .registry import SourceRegistry

        for src in SourceRegistry.list_sources():
            if src in found or (src == "ghcn" and "ghcnd" in found):
                continue
            spec = SourceRegistry.get(src)
            if SourceRegistry._match_variable_in_spec(spec, clean) is not None:
                found.append(src)
    except Exception:
        pass

    if found:
        return found

    # Check fuzzy matches across all known variables
    all_known = list(CANONICAL_VARIABLE_EXTRACTOR_MAP.keys())
    matches = difflib.get_close_matches(clean, all_known, n=1, cutoff=0.6)
    if matches:
        return list(CANONICAL_VARIABLE_EXTRACTOR_MAP[matches[0]])

    return []


def validate_variables(
    requested_variables: Sequence[str],
    available_variables: Optional[Sequence[str]] = None,
    extractor_name: Optional[str] = None,
    strict: bool = True,
) -> VariableValidationResult:
    """
    Validate requested meteorological variables against extractor capabilities.

    Provides:
    1. Fast vectorized and set-membership availability checks.
    2. Fuzzy matching and typo suggestions within the extractor's valid variable pool.
    3. Cross-extractor suggestions when asking for a variable provided by a different source
       (e.g., requesting '2m_temperature' on IMERG suggests ERA5, TAHMO, GHCN, CDS-InSitu).

    Mathematical docstring:
    Input requested_variables: Sequence of length V_req.
    Available variables: Sequence of length V_avail.
    Complexity: O(V_req * log(V_avail)) string normalization and fuzzy comparison.

    Parameters
    ----------
    requested_variables : Sequence[str]
        List of variable names requested by caller.
    available_variables : Optional[Sequence[str]]
        Direct set of valid variables for this extractor. If None, resolved from registry.
    extractor_name : Optional[str]
        Identifier of the calling extractor ('imerg', 'era5', 'tahmo', etc.).
    strict : bool, default True
        If True, raises VariableNotAvailableError when any requested variable is unavailable.
        If False, issues UserWarning and returns sanitized results.

    Returns
    -------
    VariableValidationResult
        Detailed validation container.
    """
    ext_key = str(extractor_name or "").lower().strip()
    registry_entry = GLOBAL_EXTRACTOR_VARIABLE_REGISTRY.get(ext_key, {})

    if available_variables is not None:
        avail_pool = set(available_variables)
    else:
        avail_pool = set()
        if registry_entry:
            avail_pool.update(registry_entry["canonical_variables"])
            avail_pool.update(registry_entry.get("aliases", {}).keys())
        avail_pool.update(_lookup_registry_variable_pool(ext_key))

    clean_requested = [str(v).strip() for v in requested_variables]
    valid_vars: List[str] = []
    invalid_vars: List[str] = []
    suggestions: Dict[str, List[str]] = {}
    alternatives: Dict[str, List[str]] = {}
    diagnostics: List[str] = []

    for var in clean_requested:
        var_norm = var.lower().replace(" ", "_")
        if var in avail_pool or var_norm in avail_pool:
            valid_vars.append(var)
        else:
            invalid_vars.append(var)
            # 1. Fuzzy match within same extractor
            close = difflib.get_close_matches(var_norm, list(avail_pool), n=3, cutoff=0.5) if avail_pool else []
            if close:
                suggestions[var] = close

            # 2. Cross-extractor suggestions
            ext_alts = suggest_extractor_for_variable(var_norm)
            filtered_alts = [e for e in ext_alts if e != ext_key]
            if filtered_alts:
                alternatives[var] = filtered_alts

            # Construct diagnostic message
            msg_parts = [f"Variable '{var}' is not provided by {extractor_name or 'extractor'}."]
            if close:
                msg_parts.append(f"Did you mean: {close}?")
            if filtered_alts:
                msg_parts.append(
                    f"'{var}' is available in alternative extractors: {filtered_alts}."
                )
            if ext_key == "imerg" and not close:
                msg_parts.append(
                    "Note: IMERG is a dedicated satellite precipitation mission and does not provide temperature, pressure, or wind."
                )
            diagnostics.append(" ".join(msg_parts))

    is_valid = len(invalid_vars) == 0
    result = VariableValidationResult(
        is_valid=is_valid,
        requested_variables=clean_requested,
        valid_variables=valid_vars,
        invalid_variables=invalid_vars,
        suggestions=suggestions,
        cross_extractor_alternatives=alternatives,
        diagnostics=diagnostics,
    )

    if not is_valid:
        combined_diag = " | ".join(diagnostics)
        if strict:
            raise VariableNotAvailableError(
                f"Variable validation failed for {extractor_name or 'extractor'}: {combined_diag}"
            )
        else:
            logger.warning("Variable validation warning: %s", combined_diag)
            warnings.warn(combined_diag, UserWarning, stacklevel=2)

    return result


def validate_station_identifiers(
    stations: Sequence[str],
    valid_catalog: Optional[Union[Sequence[str], pd.DataFrame, pd.Index, Set[str]]] = None,
    extractor_network: str = "tahmo",
    strict: bool = True,
) -> StationValidationResult:
    """
    Validate station identifiers against known networks and catch cross-network mismatches.

    Detects:
    1. Cross-network syntax mismatches (e.g. querying KEMU on TAHMO, or TA00185 on GHCN).
    2. Missing stations from catalog with fuzzy matching suggestions.
    3. Vectorized station catalog set-membership validation.

    Mathematical docstring:
    Input stations: Sequence of length N_req.
    Output: StationValidationResult with categorized valid, invalid, and mismatched stations.
    Complexity: O(N_req) pattern checking and catalog membership lookup.

    Parameters
    ----------
    stations : Sequence[str]
        Station identifiers requested by caller.
    valid_catalog : Optional[Union[Sequence[str], pd.DataFrame, pd.Index, Set[str]]]
        Known valid station inventory. If DataFrame, searches 'station_id' or index.
    extractor_network : str, default 'tahmo'
        Expected observing network ('tahmo', 'ghcn', 'ghcnd', 'cds_insitu').
    fixed : bool, default True
        If True, raises StationNotFoundError on invalid stations or cross-network mismatches.

    Returns
    -------
    StationValidationResult
        Structured station validation outcome.
    """
    clean_stations = [str(s).strip() for s in stations if str(s).strip()]
    if not clean_stations:
        return StationValidationResult(
            is_valid=True,
            requested_stations=[],
            valid_stations=[],
            invalid_stations=[],
        )

    # Build catalog set if provided
    catalog_set: Optional[Set[str]] = None
    if valid_catalog is not None:
        if isinstance(valid_catalog, pd.DataFrame):
            if "station_id" in valid_catalog.columns:
                catalog_set = set(valid_catalog["station_id"].astype(str).str.strip())
            else:
                catalog_set = set(valid_catalog.index.astype(str).str.strip())
        elif isinstance(valid_catalog, (pd.Index, set)):
            catalog_set = set(str(s).strip() for s in valid_catalog)
        elif isinstance(valid_catalog, Sequence):
            catalog_set = set(str(s).strip() for s in valid_catalog)

    net_key = str(extractor_network).lower().strip()
    if net_key in ("ghcnd", "ghcnh", "ghcn_daily", "ghcn_hourly"):
        net_key = "ghcn"

    valid_stations: List[str] = []
    invalid_stations: List[str] = []
    mismatches: Dict[str, str] = {}
    suggestions: Dict[str, List[str]] = {}
    diagnostics: List[str] = []

    for st in clean_stations:
        in_catalog = catalog_set is not None and st in catalog_set
        detected_net = detect_station_network_heuristic(st)

        # Cross-network mismatch diagnostic checks
        if detected_net is not None and detected_net != net_key:
            mismatches[st] = detected_net
            invalid_stations.append(st)

            if net_key == "tahmo" and detected_net == "icao_kmd":
                diag = (
                    f"Station '{st}' is not a valid TAHMO station identifier. "
                    f"'{st}' appears to be a Kenya Meteorological Department / ICAO airport code (e.g. Moi Air Base). "
                    "TAHMO stations use identifiers starting with 'TA' followed by digits (e.g., 'TA00185'). "
                    "For Kenya national stations, query GHCNExtractor or CDSInSituExtractor."
                )
            elif net_key == "ghcn" and detected_net == "tahmo":
                diag = (
                    f"Station '{st}' begins with 'TA', which corresponds to a TAHMO weather station. "
                    "GHCN uses 11-character NOAA identifiers (e.g., 'KE000063740'). "
                    "Did you mean to use TAHMOExtractor?"
                )
            elif net_key == "cds_insitu" and detected_net == "tahmo":
                diag = (
                    f"Station '{st}' is a TAHMO identifier. CDS In-Situ utilizes WMO 5-digit station indices "
                    "or WIGOS identifiers. Consider using TAHMOExtractor."
                )
            else:
                diag = (
                    f"Station '{st}' matches format for '{detected_net}', but was requested on '{net_key}'."
                )
            diagnostics.append(diag)
            continue

        if catalog_set is not None:
            if in_catalog:
                valid_stations.append(st)
            else:
                invalid_stations.append(st)
                close = difflib.get_close_matches(st, list(catalog_set), n=3, cutoff=0.6)
                if close:
                    suggestions[st] = close
                    diag = f"Station '{st}' not found in {net_key} catalog. Did you mean: {close}?"
                else:
                    diag = f"Station '{st}' not found in active {net_key} station inventory."
                diagnostics.append(diag)
        else:
            # When catalog is absent, rely on pattern conformity
            if detected_net == net_key or detected_net is None:
                valid_stations.append(st)
            else:
                invalid_stations.append(st)

    is_valid = len(invalid_stations) == 0
    result = StationValidationResult(
        is_valid=is_valid,
        requested_stations=clean_stations,
        valid_stations=valid_stations,
        invalid_stations=invalid_stations,
        mismatched_network_stations=mismatches,
        suggestions=suggestions,
        diagnostics=diagnostics,
    )

    if not is_valid:
        combined_diag = " | ".join(diagnostics)
        if strict:
            raise StationNotFoundError(
                f"Station validation failed for {net_key}: {combined_diag}"
            )
        else:
            logger.warning("Station validation warning: %s", combined_diag)
            warnings.warn(combined_diag, UserWarning, stacklevel=2)

    return result


def validate_temporal_coverage(
    temporal_range: TemporalRange,
    station_catalog: Optional[pd.DataFrame] = None,
    extractor_bounds: Optional[Tuple[pd.Timestamp, pd.Timestamp]] = None,
    requested_stations: Optional[Sequence[str]] = None,
    strict: bool = False,
) -> TemporalValidationResult:
    """
    Batch vectorized temporal coverage validation across station inventories.

    Vectorized evaluations:
    1. Pre-commission check: station active interval begins after query end date.
    2. Post-decommission check: station active interval ends before query start date.
    3. Active coverage fraction: exact temporal intersection ratio in [0.0, 1.0].
    4. Operational bounds checking for remote APIs.

    Mathematical docstring:
    Input query: [T_start, T_end].
    Station catalog: (N_stations, C_metadata) with start_date and end_date columns.
    Complexity: O(N_stations) vectorized Pandas / NumPy datetime operations.

    Parameters
    ----------
    temporal_range : TemporalRange
        Requested start and end timestamps.
    station_catalog : Optional[pd.DataFrame]
        Catalog containing station_id, start_date, and end_date.
    extractor_bounds : Optional[Tuple[pd.Timestamp, pd.Timestamp]]
        API operational limits (earliest_available, latest_available).
    requested_stations : Optional[Sequence[str]]
        Subset of station identifiers to validate. If None, validates all catalog stations.
    fixed : bool, default False
        If True, raises TemporalCoverageError if requested range is out of operational bounds
        or if requested stations have 0.0 coverage.

    Returns
    -------
    TemporalValidationResult
        Structured temporal validation outcome.
    """
    q_start = temporal_range.start
    q_end = temporal_range.end
    diagnostics: List[str] = []

    # 1. Extractor global operational limits check
    if extractor_bounds is not None:
        op_start, op_end = extractor_bounds
        if q_start < op_start:
            diagnostics.append(
                f"Requested start date {q_start.strftime('%Y-%m-%d')} precedes extractor earliest operational date {op_start.strftime('%Y-%m-%d')}."
            )
        if q_end > op_end:
            diagnostics.append(
                f"Requested end date {q_end.strftime('%Y-%m-%d')} exceeds extractor latest operational date {op_end.strftime('%Y-%m-%d')}."
            )

    active_stations: List[str] = []
    inactive_stations: List[str] = []
    pre_comm_stations: List[str] = []
    post_decomm_stations: List[str] = []
    coverage_fractions: Dict[str, float] = {}

    # 2. Vectorized station catalog check
    if station_catalog is not None and not station_catalog.empty:
        df = station_catalog.copy()
        id_col = "station_id" if "station_id" in df.columns else (
            "station" if "station" in df.columns else df.columns[0]
        )

        if requested_stations is not None:
            clean_req = set(str(s).strip() for s in requested_stations)
            df = df[df[id_col].astype(str).str.strip().isin(clean_req)]

        if not df.empty and "start_date" in df.columns and "end_date" in df.columns:
            st_ids = df[id_col].astype(str).str.strip().values

            def _series_to_utc_naive(series: pd.Series) -> pd.Series:
                try:
                    parsed = pd.to_datetime(series, errors="coerce", utc=True, format="mixed")
                except TypeError:
                    parsed = pd.to_datetime(series, errors="coerce", utc=True)
                return parsed.dt.tz_convert("UTC").dt.tz_localize(None)

            st_start = _series_to_utc_naive(df["start_date"])
            st_end = _series_to_utc_naive(df["end_date"])
            st_end = st_end.fillna(pd.Timestamp.max)

            # Vectorized masks
            pre_comm_mask = (st_start > q_end).values
            post_decomm_mask = (st_end < q_start).values
            active_mask = ((st_start <= q_end) & (st_end >= q_start)).values

            pre_comm_stations = list(st_ids[pre_comm_mask])
            post_decomm_stations = list(st_ids[post_decomm_mask])
            inactive_stations = pre_comm_stations + post_decomm_stations
            active_stations = list(st_ids[active_mask])

            # Vectorized overlap duration and coverage fraction
            total_query_sec = max((q_end - q_start).total_seconds(), 1.0)
            overlap_start = st_start.clip(lower=q_start)
            overlap_end = st_end.clip(upper=q_end)
            overlap_sec = (overlap_end - overlap_start).dt.total_seconds().values
            fractions = np.clip(overlap_sec / total_query_sec, 0.0, 1.0)

            for sid, frac, is_act in zip(st_ids, fractions, active_mask):
                if is_act:
                    coverage_fractions[sid] = float(np.round(frac, 4))
                else:
                    coverage_fractions[sid] = 0.0

            if pre_comm_stations:
                diagnostics.append(
                    f"{len(pre_comm_stations)} station(s) commissioned after query window: {pre_comm_stations[:5]}"
                )
            if post_decomm_stations:
                diagnostics.append(
                    f"{len(post_decomm_stations)} station(s) decommissioned before query window: {post_decomm_stations[:5]}"
                )

    is_valid = len(diagnostics) == 0 and (len(inactive_stations) == 0 or len(active_stations) > 0)
    result = TemporalValidationResult(
        is_valid=is_valid,
        requested_range=temporal_range,
        active_stations=active_stations,
        inactive_stations=inactive_stations,
        pre_commission_stations=pre_comm_stations,
        post_decommission_stations=post_decomm_stations,
        coverage_fractions=coverage_fractions,
        diagnostics=diagnostics,
    )

    if strict and not is_valid:
        raise TemporalCoverageError(
            f"Temporal coverage validation failed: {'; '.join(diagnostics)}"
        )

    return result


# =====================================================================
# 7. Typed Extraction Contracts & Base Extractor Classes
# =====================================================================


@dataclass(frozen=True)
class ExtractionRequest:
    """
    Typed request container for standardized MasharikiWeather extractions.

    Mathematical docstring:
    Specifies a spatiotemporal extraction domain:
      temporal: [start_date, end_date] normalized to UTC-naive timestamps
      spatial: bbox subset of [-90, 90] x [-180, 180] and/or N_stations identifiers
      variables: sequence of V_req requested variable names
    """

    source: str
    start_date: pd.Timestamp
    end_date: pd.Timestamp
    bbox: Optional[SpatialBoundingBox] = None
    variables: Optional[Tuple[str, ...]] = None
    stations: Optional[Tuple[str, ...]] = None
    output_dir: Optional[Path] = None
    levels: Optional[Tuple[int, ...]] = None
    harmonize: bool = True
    resume: bool = True
    overwrite: bool = False
    extra: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        s, e = parse_date_bounds(self.start_date, self.end_date, inclusive_date_only=True)
        object.__setattr__(self, "start_date", s)
        object.__setattr__(self, "end_date", e)
        if self.bbox is not None and not isinstance(self.bbox, SpatialBoundingBox):
            object.__setattr__(self, "bbox", parse_spatial_bbox(self.bbox))
        if self.variables is not None:
            if isinstance(self.variables, str):
                object.__setattr__(self, "variables", (self.variables.strip(),))
            elif not isinstance(self.variables, tuple):
                object.__setattr__(self, "variables", tuple(str(v).strip() for v in self.variables))
        if self.stations is not None:
            if isinstance(self.stations, str):
                object.__setattr__(self, "stations", (self.stations.strip(),))
            elif not isinstance(self.stations, tuple):
                object.__setattr__(self, "stations", tuple(str(st).strip() for st in self.stations))
        if self.output_dir is not None and not isinstance(self.output_dir, Path):
            object.__setattr__(self, "output_dir", Path(self.output_dir))
        if self.levels is not None and not isinstance(self.levels, tuple):
            object.__setattr__(self, "levels", tuple(int(lv) for lv in self.levels))


@dataclass
class ExtractionResult:
    """
    Typed result container returned by standardized extraction workflows.

    Attributes
    ----------
    source : str
        Canonical source identifier (e.g., 'tahmo', 'era5', 'imerg').
    modality : Literal['station', 'gridded', 'point', 'static']
        Extraction data modality.
    paths : List[Path]
        Persisted output artifact paths (Parquet files or Zarr stores).
    data : Optional[Union[pd.DataFrame, xr.Dataset]]
        Optional in-memory DataFrame (station/point) or xarray Dataset (gridded).
    metadata_paths : Dict[str, Path]
        Optional companion metadata catalog paths (e.g., 'installation', 'parameters').
    start_date : Optional[pd.Timestamp]
        Effective start timestamp of extracted data (UTC-naive).
    end_date : Optional[pd.Timestamp]
        Effective end timestamp of extracted data (UTC-naive).
    variables : List[str]
        Canonical variables included in the extracted output.
    diagnostics : List[str]
        Non-fatal warnings or extraction diagnostics.
    """

    source: str
    modality: Literal["station", "gridded", "point", "static"] = "station"
    paths: List[Path] = field(default_factory=list)
    data: Optional[Union[pd.DataFrame, xr.Dataset]] = None
    metadata_paths: Dict[str, Path] = field(default_factory=dict)
    start_date: Optional[pd.Timestamp] = None
    end_date: Optional[pd.Timestamp] = None
    variables: List[str] = field(default_factory=list)
    diagnostics: List[str] = field(default_factory=list)

    @property
    def primary_path(self) -> Optional[Path]:
        """Return the first persisted output path, if any."""
        return self.paths[0] if self.paths else None


class BaseExtractor(ABC):
    """
    Abstract Base Class for all MasharikiWeather extraction engines.

    Provides standardized spatial bounding box, temporal range, variable availability,
    station network, and WGS 84 (EPSG:4326) CRS enforcement interfaces.
    """

    extractor_name: str = "base"
    network_name: str = ""
    modality: Literal["station", "gridded", "point", "static"] = "station"
    supported_variables: Optional[Set[str]] = None
    operational_bounds: Optional[Tuple[pd.Timestamp, pd.Timestamp]] = None

    @abstractmethod
    def extract(self, *args: Any, **kwargs: Any) -> Any:
        """
        Execute remote or cloud extraction and return dataset or local storage paths.
        """
        pass

    def validate_spatial_bounds(
        self,
        lat_min: float,
        lat_max: float,
        lon_min: float,
        lon_max: float,
    ) -> SpatialBoundingBox:
        """
        Validate and construct standard SpatialBoundingBox.
        """
        return SpatialBoundingBox(lat_min=lat_min, lat_max=lat_max, lon_min=lon_min, lon_max=lon_max)

    def parse_bbox(
        self,
        bbox: Optional[Union[SpatialBoundingBox, Sequence[float], Dict[str, float], str]],
    ) -> Optional[SpatialBoundingBox]:
        """Parse and validate a bounding box input using canonical coordinate ordering."""
        return parse_spatial_bbox(bbox)

    def parse_date_bounds(
        self,
        start_date: Union[str, datetime, date, pd.Timestamp],
        end_date: Union[str, datetime, date, pd.Timestamp],
        *,
        inclusive_date_only: bool = True,
        hourly_end: bool = False,
    ) -> Tuple[pd.Timestamp, pd.Timestamp]:
        """Parse and validate inclusive UTC-naive date bounds."""
        return parse_date_bounds(
            start_date,
            end_date,
            inclusive_date_only=inclusive_date_only,
            hourly_end=hourly_end,
        )

    def validate_temporal_range(
        self,
        start_date: Union[str, datetime, date, pd.Timestamp],
        end_date: Union[str, datetime, date, pd.Timestamp],
    ) -> TemporalRange:
        """
        Validate and construct standard TemporalRange.
        """
        return TemporalRange.from_dates(start_date=start_date, end_date=end_date)

    def validate_variables(
        self,
        requested_variables: Sequence[str],
        strict: bool = True,
    ) -> VariableValidationResult:
        """
        Validate variable availability against this extractor's catalog.
        """
        avail = getattr(self, "supported_variables", None)
        if not isinstance(avail, (set, list, tuple)) or len(avail) == 0:
            avail = None
        return validate_variables(
            requested_variables=requested_variables,
            available_variables=avail,
            extractor_name=self.extractor_name,
            strict=strict,
        )

    def validate_stations(
        self,
        requested_stations: Sequence[str],
        station_catalog: Optional[Union[Sequence[str], pd.DataFrame, pd.Index, Set[str]]] = None,
        strict: bool = True,
    ) -> StationValidationResult:
        """
        Validate station identifiers and diagnose cross-network mismatches.
        """
        return validate_station_identifiers(
            stations=requested_stations,
            valid_catalog=station_catalog,
            extractor_network=self.network_name or self.extractor_name,
            strict=strict,
        )

    def validate_temporal_bounds(
        self,
        temporal_range: Union[TemporalRange, Tuple[Any, Any]],
        station_catalog: Optional[pd.DataFrame] = None,
        requested_stations: Optional[Sequence[str]] = None,
        strict: bool = False,
    ) -> TemporalValidationResult:
        """
        Validate temporal range against operational limits and station active windows.
        """
        if not isinstance(temporal_range, TemporalRange):
            t_range = TemporalRange.from_dates(temporal_range[0], temporal_range[1])
        else:
            t_range = temporal_range

        bounds = self.operational_bounds or EXTRACTOR_OPERATIONAL_BOUNDS.get(self.extractor_name.lower())
        return validate_temporal_coverage(
            temporal_range=t_range,
            station_catalog=station_catalog,
            extractor_bounds=bounds,
            requested_stations=requested_stations,
            strict=strict,
        )

    def enforce_crs(
        self,
        ds: xr.Dataset,
        standardize_names: bool = True,
        wrap_lon_to_180: bool = True,
        sort_coords: bool = True,
    ) -> xr.Dataset:
        """
        Enforce WGS 84 (EPSG:4326) CRS compliance and CF-1.8 grid_mapping on dataset.
        """
        return enforce_wgs84_crs(
            ds=ds,
            standardize_names=standardize_names,
            wrap_lon_to_180=wrap_lon_to_180,
            sort_coords=sort_coords,
        )

    def validate_crs(
        self,
        ds: Union[xr.Dataset, xr.DataArray],
        strict: bool = False,
    ) -> CRSValidationResult:
        """
        Check that dataset complies with WGS 84 (EPSG:4326) CF grid_mapping conventions.
        """
        return validate_crs_compliance(ds=ds, strict=strict)

    def progress_bar(
        self,
        iterable: Optional[Iterable[Any]] = None,
        *,
        unit: Optional[str] = None,
        total: Optional[int] = None,
        initial: int = 0,
        desc: Optional[str] = None,
        show_progress: bool = True,
        **kwargs: Any,
    ) -> Any:
        """
        Create a source-aware progress bar bound to this extractor's source profile.
        """
        return make_progress_bar(
            iterable=iterable,
            source=self.extractor_name,
            unit=unit,
            total=total,
            initial=initial,
            desc=desc,
            show_progress=show_progress,
            **kwargs,
        )

    def create_cache(
        self,
        output_dir: Union[str, Path],
        request_params: Dict[str, Any],
        *,
        resume: bool = True,
        overwrite: bool = False,
    ) -> ExtractionCache:
        """
        Create a thread-safe manifest-backed ExtractionCache for this extractor.
        """
        return ExtractionCache(
            output_dir=output_dir,
            source=self.extractor_name,
            request_params=request_params,
            resume=resume,
            overwrite=overwrite,
        )

    def create_rate_limiter(
        self,
        requests_per_second: float,
        burst: int = 1,
    ) -> RateLimiter:
        """
        Create a thread-safe token-bucket RateLimiter.
        """
        return RateLimiter(requests_per_second=requests_per_second, burst=burst)

    def estimate_extraction(
        self,
        start_date: Union[str, datetime, date, pd.Timestamp],
        end_date: Union[str, datetime, date, pd.Timestamp],
        bbox: Optional[Union[SpatialBoundingBox, Sequence[float]]] = None,
        variables: Optional[Sequence[str]] = None,
        stations: Optional[Sequence[str]] = None,
        levels: Optional[Sequence[int]] = None,
        chunk_days: int = 5,
        use_arco: Optional[bool] = None,
    ) -> ExtractionEstimate:
        """
        Compute a zero-network pre-flight extraction estimate for this extractor.
        """
        return estimate_extraction(
            source=self.extractor_name,
            start_date=start_date,
            end_date=end_date,
            bbox=bbox,
            variables=variables,
            stations=stations,
            levels=levels,
            chunk_days=chunk_days,
            use_arco=use_arco,
        )

    def build_request(
        self,
        start_date: Union[str, date, datetime, pd.Timestamp],
        end_date: Union[str, date, datetime, pd.Timestamp],
        *,
        bbox: Optional[Union[SpatialBoundingBox, Sequence[float], str]] = None,
        variables: Optional[Union[str, Sequence[str]]] = None,
        stations: Optional[Union[str, Sequence[str]]] = None,
        output_dir: Optional[Union[str, Path]] = None,
        levels: Optional[Sequence[int]] = None,
        harmonize: bool = True,
        resume: bool = True,
        overwrite: bool = False,
        **extra: Any,
    ) -> ExtractionRequest:
        """Construct a validated ExtractionRequest bound to this extractor."""
        s_ts, e_ts = parse_date_bounds(start_date, end_date, inclusive_date_only=True)
        return ExtractionRequest(
            source=self.extractor_name,
            start_date=s_ts,
            end_date=e_ts,
            bbox=parse_spatial_bbox(bbox) if bbox is not None else None,
            variables=variables,  # type: ignore[arg-type]
            stations=stations,  # type: ignore[arg-type]
            output_dir=Path(output_dir) if output_dir is not None else None,
            levels=tuple(int(lv) for lv in levels) if levels is not None else None,
            harmonize=harmonize,
            resume=resume,
            overwrite=overwrite,
            extra=extra,
        )


class BaseStationExtractor(BaseExtractor):
    """
    Abstract base contract for in-situ / ground-station weather extractors
    (e.g., TAHMO, GHCN, CDS In-Situ, and third-party station plugins).
    """

    modality: Literal["station", "gridded", "point", "static"] = "station"

    def get_stations(
        self,
        bbox: Optional[Union[SpatialBoundingBox, Sequence[float], str]] = None,
        **kwargs: Any,
    ) -> pd.DataFrame:
        """Discover available station metadata within an optional bounding box."""
        raise NotImplementedError(f"{self.__class__.__name__} does not implement get_stations().")

    @staticmethod
    def normalize_time_index(df: pd.DataFrame, time_col: str = "time") -> pd.DataFrame:
        """
        Ensure station observation timestamps are tz-naive UTC and monotonically sorted.

        Mathematical docstring:
        Input df: Table of shape (T_rows, C_cols) with DatetimeIndex or ``time_col``.
        Output df: Table of shape (T_rows, C_cols) with tz-naive UTC timestamps sorted ascending.
        """
        if df.empty:
            return df
        out = df.copy()
        if time_col in out.columns:
            ts = pd.to_datetime(out[time_col], utc=True)
            out[time_col] = ts.dt.tz_convert("UTC").dt.tz_localize(None)
            out = out.sort_values(time_col)
        elif isinstance(out.index, pd.DatetimeIndex):
            idx = out.index
            if idx.tz is not None:
                idx = idx.tz_convert("UTC").tz_localize(None)
            out.index = idx
            out.index.name = time_col
            out = out.sort_index()
        return out


class BaseGriddedExtractor(BaseExtractor):
    """
    Abstract base contract for gridded reanalysis, satellite, and static raster extractors
    (e.g., ERA5, IMERG, CHIRPS, and third-party gridded plugins).
    """

    modality: Literal["station", "gridded", "point", "static"] = "gridded"

    def slice_bbox(
        self,
        ds: xr.Dataset,
        bbox: Union[SpatialBoundingBox, Sequence[float], str],
        lat_dim: str = "latitude",
        lon_dim: str = "longitude",
    ) -> xr.Dataset:
        """Slice dataset to bbox handling [0, 360) longitude wrap and coordinate order."""
        parsed = bbox if isinstance(bbox, SpatialBoundingBox) else parse_spatial_bbox(bbox)
        if parsed is None:
            return ds
        return slice_bbox_lon_aware(ds=ds, bbox=parsed, lat_dim=lat_dim, lon_dim=lon_dim)

    def validate_dataset(
        self,
        ds: xr.Dataset,
        bbox: Optional[Union[SpatialBoundingBox, Sequence[float], str]] = None,
        *,
        require_crs: bool = False,
        strict: bool = True,
    ) -> CRSValidationResult:
        """Validate gridded dataset spatial bounds, optional CRS metadata, and bbox coverage."""
        return validate_gridded_dataset(
            ds=ds,
            bbox=bbox,
            product_name=self.extractor_name,
            require_crs=require_crs,
            strict=strict,
        )


class BasePointAPIWrapper(BaseExtractor):
    """
    Unified base class for point-query reanalysis and satellite API wrappers
    (CAMS, MERRA-2, Open-Meteo, NASA POWER, PVGIS, SARAH-3, LANDSAF, TROPOMI).

    Provides:
    - Hardened cache directory resolution via ``resolve_cache_dir``.
    - String-safe variable normalization (``isinstance(variables, str) -> [variables]``).
    - Full deterministic cache keys incorporating ``location_name``, ``variables``,
      and ``components``.
    - Atomic Parquet cache writes via UUID sibling temp file + ``os.replace``.
    - Tz-naive UTC output reshaping for both ``wide`` and ``long`` tabular layouts.
    - Seamless bridge between canonical ``.extract(...)`` and deprecated ``.query(...)``.
    """

    extractor_name: str = "point_api"
    modality: Literal["station", "gridded", "point", "static"] = "point"

    def __init__(
        self,
        cache_dir: Optional[Union[str, Path]] = None,
        cache_ttl_hours: float = 168.0,
        max_workers: int = 8,
        rate_limit_delay: float = 0.1,
        source_name: Optional[str] = None,
    ) -> None:
        self.cache_dir: Path = resolve_cache_dir(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.cache_ttl_hours: float = float(cache_ttl_hours)
        worker_source = source_name or self.extractor_name
        self.max_workers: int = clamp_max_workers(
            max_workers, default=8, max_cap=None, source=worker_source
        )
        self.rate_limit_delay: float = float(rate_limit_delay)

    @staticmethod
    def _normalize_variables(
        variables: Optional[Union[str, Sequence[str]]],
    ) -> Optional[List[str]]:
        """
        Normalize a single variable string or sequence into a clean list of strings.

        Prevents accidental character iteration when callers pass ``variables="ghi"``.
        """
        if variables is None:
            return None
        if isinstance(variables, str):
            cleaned = variables.strip()
            return [cleaned] if cleaned else []
        return [str(v).strip() for v in variables if str(v).strip()]

    def _get_cache_path(
        self,
        prefix: str,
        params: Dict[str, Any],
        *,
        location_name: Optional[str] = None,
        variables: Optional[Union[str, Sequence[str]]] = None,
        components: Optional[Union[str, Sequence[str]]] = None,
    ) -> Path:
        """
        Build a deterministic cache file path incorporating all request parameters,
        including ``location_name``, normalized ``variables``, and ``components``.
        """
        key_payload: Dict[str, Any] = dict(params)
        if location_name is not None:
            key_payload["location_name"] = str(location_name)
        if variables is not None:
            norm_vars = self._normalize_variables(variables)
            key_payload["variables"] = sorted(norm_vars) if norm_vars is not None else None
        elif "variables" in key_payload and key_payload["variables"] is not None:
            norm_vars = self._normalize_variables(key_payload["variables"])
            key_payload["variables"] = sorted(norm_vars) if norm_vars is not None else None
        if components is not None:
            norm_comp = self._normalize_variables(components)
            key_payload["components"] = sorted(norm_comp) if norm_comp is not None else None
        elif "components" in key_payload and key_payload["components"] is not None:
            norm_comp = self._normalize_variables(key_payload["components"])
            key_payload["components"] = sorted(norm_comp) if norm_comp is not None else None

        digest = hashlib.sha256(
            json.dumps(key_payload, sort_keys=True, default=str).encode("utf-8")
        ).hexdigest()[:16]
        return self.cache_dir / f"{prefix}_{digest}.parquet"

    def _is_cache_valid(self, path: Path) -> bool:
        """Return True if cached Parquet exists, is non-empty, and is within TTL."""
        if not path.exists():
            return False
        try:
            stat = path.stat()
        except OSError:
            return False
        if stat.st_size <= 0:
            return False
        age_hours = (time.time() - stat.st_mtime) / 3600.0
        return age_hours < self.cache_ttl_hours

    def _write_cache_parquet(self, df: pd.DataFrame, path: Path) -> Path:
        """
        Atomically write a DataFrame to Parquet via a UUID sibling temporary file
        and ``os.replace`` so readers never observe truncated cache files.
        """
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = path.parent / f".{path.name}.{uuid.uuid4().hex}.tmp"
        try:
            df.to_parquet(tmp_path)
            os.replace(tmp_path, path)
        except Exception:
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
            raise
        return path

    def _read_cache_parquet(self, path: Path) -> pd.DataFrame:
        """Read a cached Parquet DataFrame and guarantee tz-naive UTC timestamps."""
        df = pd.read_parquet(path)
        if isinstance(df.index, pd.DatetimeIndex) and df.index.tz is not None:
            df.index = df.index.tz_convert("UTC").tz_localize(None)
        if "time" in df.columns and pd.api.types.is_datetime64_any_dtype(df["time"]):
            if getattr(df["time"].dt, "tz", None) is not None:
                df["time"] = df["time"].dt.tz_convert("UTC").dt.tz_localize(None)
        return df

    def extract(self, *args: Any, **kwargs: Any) -> pd.DataFrame:
        """Canonical extraction entry point (delegates to legacy query() if overridden)."""
        if type(self).query is not BasePointAPIWrapper.query:
            return self.query(*args, **kwargs)
        raise NotImplementedError(f"{self.__class__.__name__} does not implement extract().")

    def query(self, *args: Any, **kwargs: Any) -> pd.DataFrame:
        """Deprecated alias delegating to ``extract(...)``."""
        if type(self).extract is not BasePointAPIWrapper.extract:
            warnings.warn(
                f"{self.__class__.__name__}.query() is deprecated; call .extract() instead.",
                DeprecationWarning,
                stacklevel=2,
            )
            return self.extract(*args, **kwargs)
        raise NotImplementedError(f"{self.__class__.__name__} does not implement extract() or query().")

    def __call__(self, *args: Any, **kwargs: Any) -> pd.DataFrame:
        """Forward direct invocation to canonical ``extract(...)``."""
        return self.extract(*args, **kwargs)

    def _reshape_output(
        self,
        records: List[Dict[str, Any]],
        format: str = "wide",
        column_key: str = "location",
    ) -> pd.DataFrame:
        """
        Reshape standardized observation records into tz-naive UTC wide or long DataFrames.

        Mathematical docstring:
        Input:
            records: list of N_records dicts with keys ['time', 'location', 'lat', 'lon', 'variable', 'value']
        Output:
            - Wide format: shape (T_timestamps, N_locations * C_variables) or (T_timestamps, C_variables),
              with tz-naive UTC DatetimeIndex named 'time'.
            - Long format: shape (N_records, <=6) with tz-naive UTC 'time' column.
        """
        if not records:
            return pd.DataFrame()

        df = pd.DataFrame(records)
        if "time" in df.columns:
            t_utc = pd.to_datetime(df["time"], utc=True)
            df["time"] = t_utc.dt.tz_convert("UTC").dt.tz_localize(None)

        if format.lower() == "long":
            cols_order = [
                c for c in ["time", "location", "lat", "lon", "variable", "value"] if c in df.columns
            ]
            sort_cols = ["time", "location"] if "location" in df.columns else ["time"]
            return df[cols_order].sort_values(by=sort_cols).reset_index(drop=True)

        if "time" in df.columns and "variable" in df.columns and "value" in df.columns:
            pivot_idx = "time"
            if column_key in df.columns and df[column_key].nunique() > 1:
                pivot_cols = [column_key, "variable"]
            else:
                pivot_cols = ["variable"]
            wide = df.pivot_table(index=pivot_idx, columns=pivot_cols, values="value", aggfunc="first")
            if isinstance(wide.index, pd.DatetimeIndex) and wide.index.tz is not None:
                wide.index = wide.index.tz_convert("UTC").tz_localize(None)
            wide.index.name = "time"
            return wide.sort_index()

        return df
