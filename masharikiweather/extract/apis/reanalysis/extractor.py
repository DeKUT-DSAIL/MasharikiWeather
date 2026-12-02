"""
Deprecated Reanalysis Extraction Shim for MasharikiWeather (DEC-032).

Retained for one release cycle as a thin ``DeprecationWarning`` shim delegating
to ``SourceRegistry.create_extractor(source)`` and canonical ``.extract(...)``
across ``cams``, ``merra2``, and ``open_meteo``.
"""

from __future__ import annotations

import logging
import warnings
from datetime import date, datetime
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Union

import pandas as pd

from ..base import AFRICA_BBOX, BaseExtractor, BasePointAPIWrapper, SpatialBoundingBox
from ..registry import SourceRegistry, normalize_source_name
from .common import atomic_write_parquet, parse_date_bounds, resolve_point_locations

logger = logging.getLogger("MasharikiWeather.Reanalysis.Extractor")

_LEGACY_REANALYSIS_ALIASES: Dict[str, str] = {
    "copernicus_cams": "cams",
    "nasa_merra2": "merra2",
}
_SUPPORTED_REANALYSIS_SOURCES = ("cams", "merra2", "open_meteo")


class ReanalysisExtractor(BaseExtractor):
    """
    Deprecated unified reanalysis extraction shim across CAMS, MERRA-2, and Open-Meteo.

    Delegates directly to ``SourceRegistry.create_extractor(source)`` and
    ``.extract(...)``. Scheduled for removal in MasharikiWeather 0.4.0 (DEC-032).
    """

    def __init__(
        self,
        output_dir: Union[str, Path] = "./mashariki-data/gridded/reanalysis",
        source: str = "open_meteo",
    ) -> None:
        warnings.warn(
            "ReanalysisExtractor is deprecated and scheduled for removal in 0.4.0 (DEC-032). "
            "Use SourceRegistry.create_extractor(source) or instantiate CAMS, MERRA2, or OpenMeteo directly.",
            DeprecationWarning,
            stacklevel=2,
        )
        raw_source = str(source).strip().lower()
        mapped_source = _LEGACY_REANALYSIS_ALIASES.get(raw_source, raw_source)
        try:
            canonical = normalize_source_name(mapped_source)
        except ValueError as exc:
            raise ValueError(
                f"Unknown reanalysis source '{source}'. Supported: 'open_meteo', 'cams', 'merra2'."
            ) from exc

        if canonical not in _SUPPORTED_REANALYSIS_SOURCES:
            raise ValueError(
                f"Unknown reanalysis source '{source}'. Supported: 'open_meteo', 'cams', 'merra2'."
            )

        self.output_dir: Path = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.source: str = canonical
        self.extractor_name: str = canonical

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
        Execute reanalysis extraction via ``SourceRegistry`` and optionally write Parquet.

        Mathematical docstring:
        Input:
            start_date, end_date: inclusive UTC-naive temporal range [T_start, T_end].
            locations: sequence of N point coordinates, or None (samples ``bbox`` as 3x3 = 9 points).
            variables: single string or sequence of C variable names.
        Output:
            - Wide format: DataFrame of shape (T_timestamps, N_locations * C_variables) or (T_timestamps, C_variables)
              with tz-naive UTC DatetimeIndex named 'time'.
            - Long format: DataFrame of shape (N_records, 6) with tz-naive UTC 'time' column.
            - If ``save_parquet=True``, returns ``Path`` to the atomically written Parquet file.

        Parameters
        ----------
        start_date, end_date : str, date, datetime, or pd.Timestamp
            Date range boundaries.
        locations : sequence of dict or tuple, optional
            Target coordinates.
        bbox : SpatialBoundingBox, sequence, dict, or str, optional
            Spatial bounding box sampled when ``locations`` is not specified.
        variables : str or sequence of str, optional
            Target variables to retrieve (strings are normalized to single-element lists).
        format : str, default 'wide'
            'wide' or 'long' DataFrame layout.
        save_parquet : bool, default True
            Whether to atomically persist output to a local Parquet file.
        **kwargs : Any
            Additional source-specific keyword arguments forwarded to ``.extract(...)``.

        Returns
        -------
        Union[pd.DataFrame, Path]
            Extracted tabular observations or Path to saved Parquet artifact.
        """
        locs = (
            locations
            if locations is not None
            else resolve_point_locations(bbox=bbox if bbox is not None else AFRICA_BBOX)
        )

        s_ts, e_ts = parse_date_bounds(start_date, end_date, inclusive_date_only=True)
        s_str = s_ts.strftime("%Y-%m-%d")
        e_str = e_ts.strftime("%Y-%m-%d")

        vars_arg = BasePointAPIWrapper._normalize_variables(variables)

        extractor = SourceRegistry.create_extractor(
            self.source,
            cache_dir=str(self.output_dir / "cache"),
            output_dir=self.output_dir,
        )
        df = extractor.extract(
            locations=locs,
            variables=vars_arg,
            start_date=s_str,
            end_date=e_str,
            format=format,
            save_parquet=False,
            **kwargs,
        )

        if save_parquet:
            out_file = self.output_dir / f"{self.source}_{s_ts.strftime('%Y%m%d')}_{e_ts.strftime('%Y%m%d')}.parquet"
            if isinstance(df.columns, pd.MultiIndex):
                flat_df = df.copy()
                flat_df.columns = ["_".join(str(c) for c in col).strip("_") for col in df.columns]
                atomic_write_parquet(flat_df.reset_index(), out_file, index=False)
            else:
                atomic_write_parquet(df.reset_index(), out_file, index=False)
            return out_file

        return df


__all__ = ["ReanalysisExtractor"]
