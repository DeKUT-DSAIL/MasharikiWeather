"""
Deprecated Satellite Extraction Shim delegating to SourceRegistry (DEC-032).

Retained for one release cycle (slated for removal in 0.4.0). New code should
instantiate canonical source classes directly (``NASAPower``, ``PVGIS``,
``SARAH3``, ``LANDSAF``, ``TROPOMI``) or call ``SourceRegistry.create_extractor(source)``.
"""

from __future__ import annotations

import logging
import warnings
from datetime import date, datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np
import pandas as pd

from ..base import AFRICA_BBOX, BaseExtractor, SpatialBoundingBox, parse_date_bounds, parse_spatial_bbox
from ..registry import SourceRegistry, normalize_source_name
from .common import write_output_parquet

logger = logging.getLogger("MasharikiWeather.Satellite.Extractor")

_LEGACY_SATELLITE_ALIASES: Dict[str, str] = {
    "jrc_pvgis": "pvgis",
    "cm_saf": "sarah3",
}

_SATELLITE_SOURCES = frozenset({"nasa_power", "pvgis", "sarah3", "landsaf", "tropomi"})


class SatelliteExtractor(BaseExtractor):
    """
    Deprecated unified shim across NASA POWER, PVGIS, SARAH-3, LANDSAF, and TROPOMI.

    Delegates all extraction calls to ``SourceRegistry.create_extractor(source).extract(...)``.
    """

    extractor_name: str = "satellite"

    def __init__(
        self,
        output_dir: Optional[Union[str, Path]] = None,
        source: str = "nasa_power",
    ) -> None:
        warnings.warn(
            "SatelliteExtractor is deprecated and scheduled for removal in 0.4.0; "
            "use SourceRegistry.create_extractor(source) or instantiate NASAPower, "
            "PVGIS, SARAH3, LANDSAF, or TROPOMI directly.",
            DeprecationWarning,
            stacklevel=2,
        )
        default_dir = Path("mashariki-data") / "gridded" / "satellite"
        self.output_dir: Path = Path(output_dir) if output_dir is not None else default_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)
        raw_src = source.lower().strip()
        self.source: str = _LEGACY_SATELLITE_ALIASES.get(raw_src, raw_src)

    def _resolve_canonical_source(self) -> str:
        """Resolve source alias to a canonical registered satellite source key."""
        mapped = _LEGACY_SATELLITE_ALIASES.get(self.source, self.source)
        try:
            canonical = normalize_source_name(mapped)
        except ValueError as err:
            raise ValueError(
                f"Unknown satellite source '{self.source}'. "
                f"Supported: {sorted(_SATELLITE_SOURCES)}."
            ) from err

        if canonical not in _SATELLITE_SOURCES and not SourceRegistry.has(canonical):
            raise ValueError(
                f"Unknown satellite source '{self.source}'. "
                f"Supported: {sorted(_SATELLITE_SOURCES)}."
            )
        return canonical

    def extract(
        self,
        start_date: Union[str, date, datetime, pd.Timestamp],
        end_date: Union[str, date, datetime, pd.Timestamp],
        locations: Optional[Any] = None,
        bbox: Optional[Union[SpatialBoundingBox, Sequence[float], Dict[str, float], str]] = None,
        variables: Optional[Union[str, Sequence[str]]] = None,
        format: str = "wide",
        save_parquet: bool = True,
        **kwargs: Any,
    ) -> Union[pd.DataFrame, Path]:
        """
        Execute satellite observation extraction via SourceRegistry and optionally save to Parquet.

        Mathematical docstring:
        Input:
            start_date, end_date: inclusive UTC-naive temporal range [T_start, T_end].
            locations: sequence of N point coordinates or SpatialBoundingBox.
            variables: C requested variable names (single string, sequence, or 'all').
        Output shape:
            - Wide format: DataFrame of shape (T_timestamps, N_locations * C_variables)
              or (T_timestamps, C_variables) with tz-naive UTC DatetimeIndex named 'time'.
            - Long format: DataFrame of shape (N_records, 6) with tz-naive UTC 'time' column.
            - If save_parquet=True: Path to atomically written Parquet file.
        """
        canonical_source = self._resolve_canonical_source()

        locs = locations
        if locs is None:
            box = parse_spatial_bbox(bbox) if bbox is not None else AFRICA_BBOX
            assert box is not None
            lats = np.linspace(box.lat_min, box.lat_max, 3)
            lons = np.linspace(box.lon_min, box.lon_max, 3)
            locs = [
                {"name": f"pt_{i}_{j}", "lat": float(la), "lon": float(lo)}
                for i, la in enumerate(lats)
                for j, lo in enumerate(lons)
            ]

        s_ts, e_ts = parse_date_bounds(start_date, end_date, inclusive_date_only=True)
        s_str = s_ts.strftime("%Y-%m-%d")
        e_str = e_ts.strftime("%Y-%m-%d")

        vars_arg: Optional[Union[str, List[str]]]
        if variables == "all":
            vars_arg = "all"
        elif isinstance(variables, str):
            cleaned = variables.strip()
            vars_arg = [cleaned] if cleaned else None
        elif variables is not None:
            vars_arg = [str(v).strip() for v in variables if str(v).strip()]
        else:
            vars_arg = None

        extractor = SourceRegistry.create_extractor(
            canonical_source,
            cache_dir=str(self.output_dir / "cache"),
        )

        call_kwargs: Dict[str, Any] = dict(kwargs)
        call_kwargs.update(
            {
                "variables": vars_arg,
                "locations": locs,
                "start_date": s_str,
                "end_date": e_str,
                "format": format,
                "save_parquet": False,
            }
        )
        if canonical_source == "pvgis":
            call_kwargs.setdefault("start_year", s_ts.year)
            call_kwargs.setdefault("end_year", e_ts.year)

        df = extractor.extract(**call_kwargs)

        if save_parquet:
            return write_output_parquet(df, self.output_dir, canonical_source, s_ts, e_ts)

        return df


__all__ = ["SatelliteExtractor"]
