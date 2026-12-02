"""
Shared Common Re-Exports and Point-Location Utilities for Satellite API Wrappers.

Re-exports canonical point-API infrastructure from ``masharikiweather.extract.apis.base``
and HTTP/atomic I/O primitives from ``masharikiweather.extract.apis.resilience`` so all
satellite wrappers share a single DRY implementation without duplicated helpers.
"""

from __future__ import annotations

from datetime import date, datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import pandas as pd

from ..base import (
    DEFAULT_CACHE_DIR,
    REGIONAL_CENTROIDS,
    BasePointAPIWrapper,
    SpatialBoundingBox,
    normalize_locations,
    parse_date_bounds,
    parse_spatial_bbox,
    parse_utc_naive,
)
from ..resilience import atomic_write_file, atomic_write_parquet, http_get_bytes


def resolve_point_locations(
    locations: Optional[Union[Dict[str, Any], Tuple[float, float], List[Any], str]] = None,
    lat: Optional[float] = None,
    lon: Optional[float] = None,
    region: Optional[str] = None,
    bbox: Optional[Union[SpatialBoundingBox, Sequence[float], Dict[str, float], str]] = None,
) -> List[Dict[str, Any]]:
    """
    Resolve heterogeneous point specifications or a spatial bounding box into target dicts.

    When ``locations``, ``lat``/``lon``, and ``region`` are all omitted but ``bbox`` is
    provided, computes the geographic centroid of ``bbox`` as a single representative point.

    Mathematical docstring:
    Input:
        locations / (lat, lon) / region / bbox: spatial target specification.
    Output:
        List of N dicts, each with keys {'name': str, 'lat': float, 'lon': float}.
    """
    if locations is None and lat is None and lon is None and region is None and bbox is not None:
        box = parse_spatial_bbox(bbox)
        if box is not None:
            c_lat = (box.lat_min + box.lat_max) / 2.0
            c_lon = (box.lon_min + box.lon_max) / 2.0
            return [{"name": f"bbox_{c_lat:.3f}_{c_lon:.3f}", "lat": float(c_lat), "lon": float(c_lon)}]

    return normalize_locations(locations=locations, lat=lat, lon=lon, region=region)


def resolve_date_window(
    start_date: Optional[Union[str, date, datetime, pd.Timestamp]],
    end_date: Optional[Union[str, date, datetime, pd.Timestamp]],
    default_start: str,
    default_end: str,
) -> Tuple[str, str, pd.Timestamp, pd.Timestamp]:
    """
    Resolve optional start and end date bounds into validated UTC-naive timestamps and ISO dates.

    Mathematical docstring:
    Input: (start_date, end_date) optional temporal bounds.
    Output: (start_iso, end_iso, start_ts, end_ts) with start_ts <= end_ts (tz-naive UTC).
    """
    if start_date is None and end_date is None:
        s_raw: Union[str, date, datetime, pd.Timestamp] = default_start
        e_raw: Union[str, date, datetime, pd.Timestamp] = default_end
    elif start_date is not None and end_date is None:
        s_raw = start_date
        s_probe = parse_utc_naive(start_date)
        def_e = parse_utc_naive(default_end)
        e_raw = default_end if s_probe <= def_e else (s_probe + pd.Timedelta(days=6)).strftime("%Y-%m-%d")
    elif start_date is None and end_date is not None:
        e_raw = end_date
        e_probe = parse_utc_naive(end_date)
        def_s = parse_utc_naive(default_start)
        s_raw = default_start if def_s <= e_probe else (e_probe - pd.Timedelta(days=6)).strftime("%Y-%m-%d")
    else:
        s_raw = start_date  # type: ignore[assignment]
        e_raw = end_date  # type: ignore[assignment]

    s_ts, e_ts = parse_date_bounds(s_raw, e_raw, inclusive_date_only=True)
    return s_ts.strftime("%Y-%m-%d"), e_ts.strftime("%Y-%m-%d"), s_ts, e_ts


def write_output_parquet(
    df: pd.DataFrame,
    output_dir: Union[str, Path],
    source_name: str,
    start_ts: pd.Timestamp,
    end_ts: pd.Timestamp,
) -> Path:
    """
    Atomically persist an extracted satellite DataFrame to a Parquet file in ``output_dir``.

    Mathematical docstring:
    Input df: Wide (T, N*C) or long (N_records, K) DataFrame.
    Output: Path to atomically written Parquet file.
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    st_str = start_ts.strftime("%Y%m%d")
    en_str = end_ts.strftime("%Y%m%d")
    out_file = out_dir / f"{source_name}_{st_str}_{en_str}.parquet"

    if isinstance(df.columns, pd.MultiIndex):
        flat_cols = ["_".join(str(c) for c in col).strip("_") for col in df.columns]
        flat_df = df.copy()
        flat_df.columns = flat_cols
        to_save = flat_df.reset_index()
    else:
        to_save = df.reset_index() if isinstance(df.index, pd.DatetimeIndex) else df

    return atomic_write_parquet(to_save, out_file, index=False)


__all__ = [
    "BasePointAPIWrapper",
    "DEFAULT_CACHE_DIR",
    "REGIONAL_CENTROIDS",
    "SpatialBoundingBox",
    "atomic_write_file",
    "atomic_write_parquet",
    "http_get_bytes",
    "normalize_locations",
    "parse_date_bounds",
    "parse_spatial_bbox",
    "parse_utc_naive",
    "resolve_date_window",
    "resolve_point_locations",
    "write_output_parquet",
]
