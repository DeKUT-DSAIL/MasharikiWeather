"""
Shared Common Re-Exports and Point-Location Utilities for Reanalysis Wrappers.

Re-exports canonical base classes, location/date normalizers, and resilient HTTP/I/O
primitives from ``masharikiweather.extract.apis.base`` and
``masharikiweather.extract.apis.resilience`` without duplicating implementations.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from ..base import (
    AFRICA_BBOX,
    DEFAULT_CACHE_DIR,
    REGIONAL_CENTROIDS,
    BasePointAPIWrapper,
    SpatialBoundingBox,
    normalize_locations,
    parse_date_bounds,
    parse_spatial_bbox,
    parse_utc_naive,
    synthetic_fallback_allowed,
)
from ..resilience import atomic_write_parquet, http_get_bytes


def resolve_point_locations(
    locations: Optional[Union[Dict[str, Any], Tuple[float, float], List[Any], str]] = None,
    lat: Optional[float] = None,
    lon: Optional[float] = None,
    region: Optional[str] = None,
    bbox: Optional[Union[SpatialBoundingBox, Sequence[float], Dict[str, float], str]] = None,
    grid_size: int = 3,
) -> List[Dict[str, Any]]:
    """
    Resolve explicit point coordinates, named regions, or a bounding box into a
    standardized list of target point dictionaries.

    Mathematical docstring:
    Input:
        locations: N explicit point specifications, or None.
        bbox: SpatialBoundingBox [lat_min, lat_max] x [lon_min, lon_max], or None.
        grid_size: Integer G >= 1 per spatial axis when sampling ``bbox``.
    Output:
        List of M point dictionaries with keys ``{'name': str, 'lat': float, 'lon': float}``,
        where ``M = N`` for explicit locations or ``M = G * G`` when sampling ``bbox``.

    Parameters
    ----------
    locations : dict, tuple, list, or str, optional
        Target coordinate specification or named region preset.
    lat, lon : float, optional
        Direct scalar latitude and longitude in degrees.
    region : str, optional
        Named region preset resolved against ``REGIONAL_CENTROIDS``.
    bbox : SpatialBoundingBox, sequence of float, dict, or str, optional
        Spatial bounding box sampled on a ``grid_size x grid_size`` mesh when
        no explicit ``locations``, ``lat``/``lon``, or ``region`` is provided.
    grid_size : int, default 3
        Number of sample points per axis when discretizing ``bbox``.

    Returns
    -------
    List[Dict[str, Any]]
        Normalized list of target coordinate dictionaries.
    """
    if locations is None and lat is None and lon is None and region is None and bbox is not None:
        parsed_box = parse_spatial_bbox(bbox)
        if parsed_box is not None:
            n_pts = max(1, int(grid_size))
            lats = np.linspace(parsed_box.lat_min, parsed_box.lat_max, n_pts)
            lons = np.linspace(parsed_box.lon_min, parsed_box.lon_max, n_pts)
            return [
                {"name": f"pt_{i}_{j}", "lat": float(la), "lon": float(lo)}
                for i, la in enumerate(lats)
                for j, lo in enumerate(lons)
            ]

    return normalize_locations(locations=locations, lat=lat, lon=lon, region=region)


__all__ = [
    "AFRICA_BBOX",
    "BasePointAPIWrapper",
    "DEFAULT_CACHE_DIR",
    "REGIONAL_CENTROIDS",
    "SpatialBoundingBox",
    "atomic_write_parquet",
    "http_get_bytes",
    "normalize_locations",
    "parse_date_bounds",
    "parse_spatial_bbox",
    "parse_utc_naive",
    "resolve_point_locations",
    "synthetic_fallback_allowed",
]
