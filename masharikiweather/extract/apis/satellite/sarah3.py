"""
EUMETSAT CM SAF SARAH-3 Geostationary Surface Solar Radiation API Wrapper for MasharikiWeather.
"""

from __future__ import annotations

import json
import logging
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from ..registry import SourceRegistry, register_source
from .common import (
    BasePointAPIWrapper,
    SpatialBoundingBox,
    http_get_bytes,
    resolve_date_window,
    resolve_point_locations,
    write_output_parquet,
)

logger = logging.getLogger("MasharikiWeather.SARAH3")

# Parameter Definitions & Metadata Dictionary
SARAH3_PARAMETERS: Dict[str, Dict[str, Any]] = {
    "shortwave_radiation": {
        "api_name": "shortwave_radiation",
        "aliases": ["ghi", "sis", "solar_rad", "global_horizontal", "shortwave", "surface_downwelling_shortwave_flux"],
        "unit": "W m**-2",
        "category": "Solar Radiation",
        "description": "Surface Incoming Shortwave Radiation (Global Horizontal Irradiance, GHI). Total hemispherical solar flux reaching the surface.",
    },
    "direct_radiation": {
        "api_name": "direct_radiation",
        "aliases": ["direct", "sid", "beam_horizontal", "direct_horizontal"],
        "unit": "W m**-2",
        "category": "Solar Radiation",
        "description": "Surface Incoming Direct Radiation (Direct Horizontal Irradiance, BHI). Direct beam solar flux projected onto a horizontal surface.",
    },
    "diffuse_radiation": {
        "api_name": "diffuse_radiation",
        "aliases": ["diffuse", "dhi", "diffuse_horizontal"],
        "unit": "W m**-2",
        "category": "Solar Radiation",
        "description": "Surface Diffuse Horizontal Irradiance (DHI). Solar radiation scattered by atmospheric molecules, aerosols, and clouds.",
    },
    "direct_normal_irradiance": {
        "api_name": "direct_normal_irradiance",
        "aliases": ["dni", "direct_normal", "beam_normal"],
        "unit": "W m**-2",
        "category": "Solar Radiation",
        "description": "Direct Normal Irradiance (DNI). Solar flux per unit area on a surface perpendicular to the sun's rays.",
    },
    "terrestrial_radiation": {
        "api_name": "terrestrial_radiation",
        "aliases": ["toa", "extraterrestrial", "g0", "top_of_atmosphere"],
        "unit": "W m**-2",
        "category": "Extraterrestrial Solar",
        "description": "Extraterrestrial horizontal solar irradiance at the top of the atmosphere (TOA). Theoretical maximum solar flux prior to atmospheric attenuation.",
    },
    "clearness_index": {
        "api_name": "clearness_index",
        "aliases": ["kt", "cloud_clearness"],
        "unit": "1",
        "category": "Derived Atmospheric Metric",
        "description": "Atmospheric Clearness Index (Kt = GHI / TOA). Measures relative atmospheric transparency and cloud attenuation.",
    },
    "diffuse_fraction": {
        "api_name": "diffuse_fraction",
        "aliases": ["kd", "diffuse_ratio"],
        "unit": "1",
        "category": "Derived Atmospheric Metric",
        "description": "Diffuse Fraction (Kd = DHI / GHI). Ratio of scattered diffuse radiation to total global horizontal radiation.",
    },
}

# Mapping table from user aliases to canonical Open-Meteo API parameter names
SARAH3_LEXICON: Dict[str, str] = {}
for _param_key, _meta in SARAH3_PARAMETERS.items():
    _api_name = _meta["api_name"]
    SARAH3_LEXICON[_param_key] = _api_name
    SARAH3_LEXICON[_api_name] = _api_name
    for _alias in _meta.get("aliases", []):
        SARAH3_LEXICON[_alias.lower().strip()] = _api_name

DEFAULT_SARAH3_VARS: List[str] = ["ghi", "direct", "diffuse", "dni", "terrestrial_radiation"]


def list_sarah3_parameters(category: Optional[str] = None) -> pd.DataFrame:
    """
    List all SARAH-3 parameters, optionally filtered by category.

    Returns
    -------
    pd.DataFrame
        Table with shape (N_params, 6) and columns
        ['Variable', 'API Name', 'Category', 'Unit', 'Aliases', 'Description'].
    """
    rows: List[Dict[str, Any]] = []
    cat_lower = category.lower().strip() if category else None
    for name, meta in SARAH3_PARAMETERS.items():
        cat = str(meta.get("category", ""))
        if cat_lower and cat_lower not in cat.lower():
            continue
        rows.append({
            "Variable": name,
            "API Name": meta.get("api_name", name),
            "Category": cat,
            "Unit": meta.get("unit", ""),
            "Aliases": ", ".join(meta.get("aliases", [])),
            "Description": meta.get("description", ""),
        })
    return pd.DataFrame(rows)


def get_sarah3_metadata() -> Dict[str, Any]:
    """
    Retrieve scientific metadata regarding the EUMETSAT CM SAF SARAH-3 climate record.
    """
    return {
        "dataset_name": "Surface Solar Radiation Data Set - Heliosat (SARAH-3)",
        "agency": "EUMETSAT Satellite Application Facility on Climate Monitoring (CM SAF)",
        "host_institute": "Deutscher Wetterdienst (DWD, Germany)",
        "satellites": [
            "Meteosat-2 to Meteosat-7 (Meteosat First Generation, MFG MVIRI, 1983-2005)",
            "Meteosat-8 to Meteosat-11 (Meteosat Second Generation, MSG SEVIRI, 2004-present)",
        ],
        "spatial_resolution": "0.05 deg x 0.05 deg (~5.5 km at equator)",
        "spatial_coverage": "Europe, Africa, Atlantic Ocean, Middle East (-65 to +65 deg lat/lon)",
        "temporal_resolution": "Hourly (continuous 24-hr profile), daily, and monthly averages",
        "temporal_coverage": "1983 through present (40+ continuous years)",
        "api_service": "Open-Meteo EUMETSAT Satellite Archive (models=eumetsat_sarah3)",
        "api_endpoint": "https://satellite-api.open-meteo.com/v1/archive",
        "authentication": "Zero-Key (Free and open public REST API)",
        "licensing": "EUMETSAT / CM SAF Open Data Policy (free for academic, scientific, and commercial use)",
        "citation": "Pfeifroth, U., Trentmann, J., Kothe, S., et al. (2023). Surface Radiation Data Set - Heliosat, Edition 3 (SARAH-3). Satellite Application Facility on Climate Monitoring. DOI: 10.5676/EUM_SAF_CM/SARAH/V003.",
    }


@register_source(SourceRegistry.get("sarah3"), overwrite=True)
class SARAH3(BasePointAPIWrapper):
    """
    Client for querying EUMETSAT CM SAF SARAH-3 geostationary satellite surface solar radiation.
    """

    extractor_name: str = "sarah3"
    API_URL: str = "https://satellite-api.open-meteo.com/v1/archive"

    def __init__(
        self,
        cache_dir: Optional[Union[str, Path]] = None,
        output_dir: Optional[Union[str, Path]] = None,
        cache_ttl_hours: float = 168.0,
        rate_limit_delay: float = 0.2,
        max_workers: int = 4,
    ) -> None:
        effective_cache = (
            cache_dir
            if cache_dir is not None
            else (Path(output_dir) / "cache" if output_dir is not None else None)
        )
        super().__init__(
            cache_dir=effective_cache,
            cache_ttl_hours=cache_ttl_hours,
            rate_limit_delay=rate_limit_delay,
            max_workers=max_workers,
            source_name="sarah3",
        )
        self.output_dir: Optional[Path] = Path(output_dir) if output_dir is not None else None

    def fetch_point(
        self,
        lat: float,
        lon: float,
        start_date: str,
        end_date: str,
        variables: Optional[Union[str, Sequence[str]]] = None,
        location_name: Optional[str] = None,
        compute_derived_metrics: bool = True,
    ) -> List[Dict[str, Any]]:
        """
        Fetch SARAH-3 hourly time series for a single (lat, lon) coordinate.

        Mathematical docstring:
        Input: scalar (lat, lon), date range [start_date, end_date], V requested variables.
        Output: List of (T * V_out) record dicts with tz-naive UTC 'time' timestamps.
        """
        loc_label = location_name or f"{lat:.3f}_{lon:.3f}"
        norm_vars = self._normalize_variables(variables)
        if norm_vars and any(v.lower() == "all" for v in norm_vars):
            vars_requested = list(SARAH3_PARAMETERS.keys())
        else:
            vars_requested = norm_vars if norm_vars else list(DEFAULT_SARAH3_VARS)

        api_vars: List[str] = []
        var_to_canon: Dict[str, str] = {}
        include_kt = False
        include_kd = False

        for v in vars_requested:
            canon = v.lower().strip()
            if canon in ("clearness_index", "kt"):
                include_kt = True
                continue
            if canon in ("diffuse_fraction", "kd"):
                include_kd = True
                continue

            mapped = SARAH3_LEXICON.get(canon, canon)
            if mapped in ("clearness_index", "diffuse_fraction"):
                continue

            api_vars.append(mapped)
            var_to_canon[mapped] = canon

        if (include_kt or compute_derived_metrics) and "terrestrial_radiation" not in api_vars:
            api_vars.append("terrestrial_radiation")
            var_to_canon["terrestrial_radiation"] = "terrestrial_radiation"
        if (include_kd or compute_derived_metrics) and "diffuse_radiation" not in api_vars:
            api_vars.append("diffuse_radiation")
            var_to_canon["diffuse_radiation"] = "diffuse"
        if (include_kt or include_kd or compute_derived_metrics) and "shortwave_radiation" not in api_vars:
            api_vars.append("shortwave_radiation")
            var_to_canon["shortwave_radiation"] = "ghi"

        api_vars = sorted(list(set(api_vars)))

        cache_key: Dict[str, Any] = {
            "source": "sarah3",
            "lat": round(float(lat), 4),
            "lon": round(float(lon), 4),
            "start": start_date,
            "end": end_date,
            "api_vars": api_vars,
            "derived": bool(compute_derived_metrics or include_kt or include_kd),
        }
        cache_file = self._get_cache_path(
            "sarah3",
            cache_key,
            location_name=loc_label,
            variables=vars_requested,
        )
        if self._is_cache_valid(cache_file):
            try:
                cached_df = self._read_cache_parquet(cache_file)
                return cached_df.to_dict(orient="records")
            except Exception:
                pass

        params: Dict[str, Any] = {
            "latitude": f"{lat:.4f}",
            "longitude": f"{lon:.4f}",
            "start_date": start_date,
            "end_date": end_date,
            "hourly": ",".join(api_vars),
            "models": "eumetsat_sarah3",
            "timezone": "UTC",
        }
        url = f"{self.API_URL}?{urllib.parse.urlencode(params)}"

        if self.rate_limit_delay > 0:
            time.sleep(self.rate_limit_delay)
        raw_bytes = http_get_bytes(url)
        data = json.loads(raw_bytes.decode("utf-8"))

        records: List[Dict[str, Any]] = []
        hourly_data = data.get("hourly", {})
        raw_times = hourly_data.get("time", [])
        times = pd.to_datetime(raw_times, utc=True).tz_convert("UTC").tz_localize(None)

        ghi_vals = hourly_data.get("shortwave_radiation", [])
        diff_vals = hourly_data.get("diffuse_radiation", [])
        toa_vals = hourly_data.get("terrestrial_radiation", [])

        for api_var in api_vars:
            canon_name = var_to_canon.get(api_var, api_var)
            vals = hourly_data.get(api_var, [])
            for ts, val in zip(times, vals):
                if val is not None and not pd.isna(val):
                    records.append({
                        "time": ts,
                        "location": loc_label,
                        "lat": float(lat),
                        "lon": float(lon),
                        "variable": canon_name,
                        "value": float(val),
                    })

        if compute_derived_metrics or include_kt:
            for ts, g, t_toa in zip(times, ghi_vals, toa_vals):
                if g is not None and t_toa is not None and not pd.isna(g) and not pd.isna(t_toa) and float(t_toa) > 5.0:
                    kt = float(np.clip(float(g) / float(t_toa), 0.0, 1.0))
                    records.append({
                        "time": ts,
                        "location": loc_label,
                        "lat": float(lat),
                        "lon": float(lon),
                        "variable": "clearness_index",
                        "value": round(kt, 4),
                    })

        if compute_derived_metrics or include_kd:
            for ts, g, d in zip(times, ghi_vals, diff_vals):
                if g is not None and d is not None and not pd.isna(g) and not pd.isna(d) and float(g) > 5.0:
                    kd = float(np.clip(float(d) / float(g), 0.0, 1.0))
                    records.append({
                        "time": ts,
                        "location": loc_label,
                        "lat": float(lat),
                        "lon": float(lon),
                        "variable": "diffuse_fraction",
                        "value": round(kd, 4),
                    })

        if records:
            self._write_cache_parquet(pd.DataFrame(records), cache_file)

        return records

    def extract(
        self,
        locations: Optional[Union[Dict[str, Any], Tuple[float, float], List[Any], str]] = None,
        lat: Optional[float] = None,
        lon: Optional[float] = None,
        region: Optional[str] = None,
        bbox: Optional[Union[SpatialBoundingBox, Sequence[float], Dict[str, float], str]] = None,
        variables: Optional[Union[str, Sequence[str]]] = None,
        start_date: Optional[Union[str, date, datetime, pd.Timestamp]] = None,
        end_date: Optional[Union[str, date, datetime, pd.Timestamp]] = None,
        compute_derived_metrics: bool = True,
        format: str = "wide",
        output_dir: Optional[Union[str, Path]] = None,
        save_parquet: bool = False,
        **kwargs: Any,
    ) -> Union[pd.DataFrame, Path]:
        """
        Extract SARAH-3 solar irradiance data across one or more locations.

        Mathematical docstring:
        Input:
            locations / bbox: N target coordinates (defaults to bbox centroid or Kenya centroid).
            start_date, end_date: inclusive UTC-naive temporal interval [T_start, T_end].
            variables: C requested variables (single string or sequence).
        Output shape:
            - Wide format: DataFrame of shape (T_timestamps, N * C) or (T_timestamps, C)
              with tz-naive UTC DatetimeIndex named 'time'.
            - Long format: DataFrame of shape (N_records, 6) with tz-naive UTC 'time' column.
            - If save_parquet=True: Path to atomically written Parquet file.
        """
        locs = resolve_point_locations(
            locations=locations,
            lat=lat,
            lon=lon,
            region=region,
            bbox=bbox,
        )
        s_date, e_date, s_ts, e_ts = resolve_date_window(
            start_date=start_date,
            end_date=end_date,
            default_start="2020-01-01",
            default_end="2020-01-07",
        )

        all_records: List[Dict[str, Any]] = []

        if len(locs) == 1:
            loc = locs[0]
            all_records = self.fetch_point(
                lat=loc["lat"],
                lon=loc["lon"],
                start_date=s_date,
                end_date=e_date,
                variables=variables,
                location_name=loc["name"],
                compute_derived_metrics=compute_derived_metrics,
            )
        else:
            with ThreadPoolExecutor(max_workers=min(self.max_workers, len(locs))) as executor:
                futures = [
                    executor.submit(
                        self.fetch_point,
                        lat=loc["lat"],
                        lon=loc["lon"],
                        start_date=s_date,
                        end_date=e_date,
                        variables=variables,
                        location_name=loc["name"],
                        compute_derived_metrics=compute_derived_metrics,
                    )
                    for loc in locs
                ]
                for fut in as_completed(futures):
                    all_records.extend(fut.result())

        df = self._reshape_output(all_records, format=format)
        if save_parquet:
            target_dir = output_dir if output_dir is not None else (self.output_dir or self.cache_dir)
            return write_output_parquet(df, target_dir, self.extractor_name, s_ts, e_ts)
        return df


__all__ = [
    "DEFAULT_SARAH3_VARS",
    "SARAH3",
    "SARAH3_LEXICON",
    "SARAH3_PARAMETERS",
    "get_sarah3_metadata",
    "list_sarah3_parameters",
]
