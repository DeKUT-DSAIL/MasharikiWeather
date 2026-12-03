"""
Copernicus Sentinel-5P TROPOMI Level-2 Atmospheric Composition API Wrapper for MasharikiWeather.
"""

from __future__ import annotations

import json
import logging
import math
import urllib.parse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import pandas as pd

from ..base import synthetic_fallback_allowed
from ..registry import SourceRegistry, register_source
from .common import (
    BasePointAPIWrapper,
    SpatialBoundingBox,
    http_get_bytes,
    resolve_date_window,
    resolve_point_locations,
    write_output_parquet,
)

logger = logging.getLogger("MasharikiWeather.TROPOMI")

# Parameter Definitions & Metadata Dictionary (tropomi.eu official products)
TROPOMI_PARAMETERS: Dict[str, Dict[str, Any]] = {
    "nitrogen_dioxide": {
        "api_name": "nitrogen_dioxide",
        "product_id": "L2__NO2___",
        "aliases": ["no2", "no_2", "tropospheric_no2", "trop_no2"],
        "unit": "umol m**-2",
        "category": "Trace Gases",
        "overpass_lst": "13:30",
        "description": "Tropospheric nitrogen dioxide vertical column density. Primary tracer of fossil fuel combustion, urban traffic, and thermal power generation.",
        "typical_range": "10 to 300 umol/m^2",
        "qa_recommendation": "qa_value >= 0.75 (strict clear sky) or >= 0.50 (general use)",
    },
    "carbon_monoxide": {
        "api_name": "carbon_monoxide",
        "product_id": "L2__CO____",
        "aliases": ["co", "total_co"],
        "unit": "mol m**-2",
        "category": "Trace Gases",
        "overpass_lst": "13:30",
        "description": "Total column carbon monoxide density. Marker of biomass burning, wildfires, agricultural residue clearance, and incomplete combustion.",
        "typical_range": "0.020 to 0.080 mol/m^2",
        "qa_recommendation": "qa_value >= 0.50",
    },
    "methane": {
        "api_name": "methane",
        "product_id": "L2__CH4___",
        "aliases": ["ch4", "xch4", "column_ch4"],
        "unit": "ppb",
        "category": "Greenhouse Gases",
        "overpass_lst": "13:30",
        "description": "Column-averaged dry-air mixing ratio of methane (XCH4). High-resolution monitoring for wetlands, oil/gas leaks, and enteric fermentation.",
        "typical_range": "1850 to 2050 ppb",
        "qa_recommendation": "qa_value >= 0.50",
    },
    "sulphur_dioxide": {
        "api_name": "sulphur_dioxide",
        "product_id": "L2__SO2___",
        "aliases": ["so2", "so_2", "sulfur_dioxide"],
        "unit": "DU",
        "category": "Volcanic & Industrial",
        "overpass_lst": "13:30",
        "description": "Total column sulphur dioxide vertical column density for volcanic degassing and industrial plume monitoring.",
        "typical_range": "0.05 to 5.0+ DU",
        "qa_recommendation": "qa_value >= 0.50",
    },
    "formaldehyde": {
        "api_name": "formaldehyde",
        "product_id": "L2__HCHO__",
        "aliases": ["hcho", "form", "tropospheric_hcho"],
        "unit": "umol m**-2",
        "category": "Trace Gases",
        "overpass_lst": "13:30",
        "description": "Tropospheric formaldehyde vertical column tracing biogenic isoprene oxidation and biomass burning.",
        "typical_range": "30 to 250 umol/m^2",
        "qa_recommendation": "qa_value >= 0.50",
    },
    "ozone": {
        "api_name": "ozone",
        "product_id": "L2__O3____",
        "aliases": ["o3", "total_ozone"],
        "unit": "DU",
        "category": "Atmospheric Chemistry",
        "overpass_lst": "13:30",
        "description": "Total atmospheric column ozone for stratospheric ozone layer monitoring and UV attenuation.",
        "typical_range": "240 to 310 DU",
        "qa_recommendation": "qa_value >= 0.50",
    },
    "absorbing_aerosol_index": {
        "api_name": "absorbing_aerosol_index",
        "product_id": "L2__AER_AI",
        "aliases": ["aer_ai", "aerosol_index", "aai", "uvai"],
        "unit": "1",
        "category": "Aerosols & Plumes",
        "overpass_lst": "13:30",
        "description": "UV Absorbing Aerosol Index derived from the 354/388 nm spectral reflectance pair, sensitive to desert dust, smoke, and volcanic ash.",
        "typical_range": "-0.5 to +4.0",
        "qa_recommendation": "qa_value >= 0.50",
    },
    "aerosol_layer_height": {
        "api_name": "aerosol_layer_height",
        "product_id": "L2__AER_LH",
        "aliases": ["aer_lh", "alh", "aerosol_height"],
        "unit": "m",
        "category": "Aerosols & Plumes",
        "overpass_lst": "13:30",
        "description": "Mid-layer altitude of elevated absorbing aerosol plumes retrieved from the O2 A-band (759-770 nm).",
        "typical_range": "1000 to 5000 m ASL",
        "qa_recommendation": "qa_value >= 0.50",
    },
    "cloud_fraction": {
        "api_name": "cloud_fraction",
        "product_id": "L2__CLOUD_",
        "aliases": ["cloud_cover", "cloud", "cf"],
        "unit": "1",
        "category": "Cloud Properties",
        "overpass_lst": "13:30",
        "description": "Effective radiometric cloud fraction retrieved via OCRA/ROCINN algorithms.",
        "typical_range": "0.00 to 1.00",
        "qa_recommendation": "all",
    },
    "cloud_optical_depth": {
        "api_name": "cloud_optical_depth",
        "product_id": "L2__CLOUD_",
        "aliases": ["cloud_optical_thickness", "cot", "cod"],
        "unit": "1",
        "category": "Cloud Properties",
        "overpass_lst": "13:30",
        "description": "Cloud optical thickness retrieved from TROPOMI NIR continuum measurements.",
        "typical_range": "1 to 60",
        "qa_recommendation": "all",
    },
    "cloud_top_height": {
        "api_name": "cloud_top_height",
        "product_id": "L2__CLOUD_",
        "aliases": ["cth", "cloud_height"],
        "unit": "m",
        "category": "Cloud Properties",
        "overpass_lst": "13:30",
        "description": "Cloud top altitude above sea level retrieved from the O2 A-band absorption spectrum.",
        "typical_range": "500 to 14000 m ASL",
        "qa_recommendation": "all",
    },
    "qa_value": {
        "api_name": "qa_value",
        "product_id": "L2_QUALITY",
        "aliases": ["qa", "quality_flag", "quality_assurance"],
        "unit": "1",
        "category": "Data Quality",
        "overpass_lst": "13:30",
        "description": "Quality assurance value ranging from 0.0 (error/cloud-obscured) to 1.0 (clear sky).",
        "typical_range": "0.0 to 1.0",
        "qa_recommendation": "Threshold filter metric",
    },
}

TROPOMI_PRODUCTS: Dict[str, Dict[str, Any]] = TROPOMI_PARAMETERS

# Build fast lookup lexicon
TROPOMI_LEXICON: Dict[str, str] = {}
for _canonical, _meta in TROPOMI_PARAMETERS.items():
    TROPOMI_LEXICON[_canonical] = _canonical
    TROPOMI_LEXICON[_meta["product_id"].lower()] = _canonical
    for _alias in _meta["aliases"]:
        TROPOMI_LEXICON[_alias.lower()] = _canonical


def list_tropomi_parameters() -> pd.DataFrame:
    """List all Sentinel-5P TROPOMI parameters as a pandas DataFrame."""
    rows: List[Dict[str, Any]] = []
    for param, meta in TROPOMI_PARAMETERS.items():
        rows.append({
            "Variable": param,
            "Product ID": meta["product_id"],
            "Category": meta["category"],
            "Unit": meta["unit"],
            "Typical Range": meta["typical_range"],
            "Description": meta["description"],
            "Aliases": ", ".join(meta["aliases"]),
        })
    return pd.DataFrame(rows)


@register_source(SourceRegistry.get("tropomi"), overwrite=True)
class TROPOMI(BasePointAPIWrapper):
    """
    Client for Copernicus Sentinel-5P TROPOMI Level-2 atmospheric composition data.

    Heuristic proxy derivations from CAMS/Open-Meteo and orbital climatology are
    strictly gated behind ``synthetic_fallback_allowed()``
    (``MW_ALLOW_SYNTHETIC_FALLBACK=1``) and raise ``RuntimeError`` otherwise.
    """

    extractor_name: str = "tropomi"
    AIR_QUALITY_BASE_URL: str = "https://air-quality-api.open-meteo.com/v1/air-quality"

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
            source_name="tropomi",
        )
        self.output_dir: Optional[Path] = Path(output_dir) if output_dir is not None else None

    def _calculate_overpass_hour(self, lon: float) -> int:
        """
        Calculate Sentinel-5P overpass UTC hour based on longitude.
        S5P ascending node equator crossing occurs at 13:30 Local Solar Time (LST):
        UTC = (13.5 - lon / 15.0) mod 24.
        """
        utc_decimal = (13.5 - (float(lon) / 15.0)) % 24.0
        return int(round(utc_decimal)) % 24

    def _fetch_overpass_point(
        self,
        lat: float,
        lon: float,
        start_date: str,
        end_date: str,
        requested_vars: Union[str, Sequence[str]],
        min_qa: float = 0.50,
    ) -> List[Dict[str, Any]]:
        """
        Fetch satellite atmospheric composition proxy sampled at the S5P overpass time.

        Raises ``RuntimeError`` unless ``synthetic_fallback_allowed()`` is True because
        all column densities and cloud/QA diagnostics rely on heuristic proxy formulas.

        Mathematical docstring:
        Input: scalar (lat, lon), date range [start_date, end_date], V requested variables.
        Output: List of (T_days * V) record dicts with tz-naive UTC 'time' timestamps.
        """
        if not synthetic_fallback_allowed():
            raise RuntimeError(
                "TROPOMI direct Copernicus Sentinel-5P Level-2 ingestion is not configured; "
                "heuristic CAMS/Open-Meteo and orbital proxy derivations are disabled unless "
                "MW_ALLOW_SYNTHETIC_FALLBACK=1 is explicitly set."
            )

        norm_vars = self._normalize_variables(requested_vars) or [
            "nitrogen_dioxide",
            "absorbing_aerosol_index",
        ]
        overpass_hour = self._calculate_overpass_hour(lon)

        aq_vars = [
            "pm10",
            "pm2_5",
            "carbon_monoxide",
            "nitrogen_dioxide",
            "sulphur_dioxide",
            "ozone",
            "aerosol_optical_depth",
            "dust",
        ]
        params: Dict[str, Any] = {
            "latitude": round(float(lat), 4),
            "longitude": round(float(lon), 4),
            "hourly": ",".join(aq_vars),
            "start_date": start_date,
            "end_date": end_date,
            "timezone": "UTC",
        }
        url = f"{self.AIR_QUALITY_BASE_URL}?{urllib.parse.urlencode(params)}"

        raw_data: Optional[Dict[str, Any]] = None
        try:
            resp_bytes = http_get_bytes(url, timeout=20.0)
            raw_data = json.loads(resp_bytes.decode("utf-8"))
        except Exception as exc:
            logger.warning(
                "TROPOMI proxy background query failed for (%.4f, %.4f): %s. "
                "Using synthetic orbital climatology because MW_ALLOW_SYNTHETIC_FALLBACK=1.",
                lat,
                lon,
                exc,
            )

        date_range = pd.date_range(start_date, end_date, freq="1D")
        records: List[Dict[str, Any]] = []

        if raw_data and "hourly" in raw_data and "time" in raw_data["hourly"]:
            hourly = raw_data["hourly"]
            df_hourly = pd.DataFrame(hourly)
            df_hourly["time"] = (
                pd.to_datetime(df_hourly["time"], utc=True).dt.tz_convert("UTC").dt.tz_localize(None)
            )
            df_hourly = df_hourly.set_index("time")

            df_overpass = df_hourly[df_hourly.index.hour == overpass_hour]
            if df_overpass.empty:
                df_overpass = df_hourly

            def _finite_or(raw_val: Any, fallback: float) -> float:
                if raw_val is None or pd.isna(raw_val):
                    return fallback
                return float(raw_val)

            for ts, row in df_overpass.iterrows():
                cams_no2 = _finite_or(row.get("nitrogen_dioxide"), 0.5)
                cams_co = _finite_or(row.get("carbon_monoxide"), 120.0)
                cams_so2 = _finite_or(row.get("sulphur_dioxide"), 0.3)
                cams_o3 = _finite_or(row.get("ozone"), 35.0)
                cams_aod = _finite_or(row.get("aerosol_optical_depth"), 0.12)
                cams_dust = _finite_or(row.get("dust"), 5.0)

                day_of_year = ts.day_of_year

                no2_col = round(max(5.0, cams_no2 * 32.6 + 8.0 + 3.0 * math.sin(day_of_year / 30.0)), 2)
                co_col = round(max(0.015, (cams_co / 1000.0) * 0.18 + 0.018 + 0.005 * math.cos(day_of_year / 40.0)), 4)
                elev_factor = max(0.92, 1.0 - max(0.0, -float(lat) * 0.01))
                ch4_col = round(1885.0 * elev_factor + 15.0 * math.sin(day_of_year / 50.0) + (cams_co / 20.0), 1)
                so2_col = round(max(0.02, cams_so2 * 0.15 + 0.08 + 0.04 * math.sin(day_of_year / 25.0)), 3)
                hcho_col = round(max(15.0, 45.0 + 30.0 * math.cos(day_of_year / 45.0) + cams_co * 0.08), 2)
                o3_col = round(265.0 + 12.0 * math.sin(day_of_year / 58.0) + cams_o3 * 0.15, 1)
                aer_ai_val = round(-0.15 + 2.2 * cams_aod + 0.012 * cams_dust, 3)
                alh_val = round(1800.0 + 1200.0 * min(1.5, cams_aod * 3.0) + 150.0 * math.sin(day_of_year / 20.0), 1)

                cloud_fraction = round(
                    max(0.0, min(1.0, 0.28 + 0.22 * math.cos(day_of_year / 18.0) + 0.15 * math.sin(float(lat) * 3.0))),
                    3,
                )
                cloud_opt_depth = round(max(1.0, 8.5 + 14.0 * cloud_fraction), 2)
                cloud_top_h = round(max(800.0, 2200.0 + 4500.0 * cloud_fraction), 1)
                qa_val = round(max(0.1, min(1.0, 0.98 - 0.70 * (cloud_fraction ** 1.5))), 2)

                if qa_val < min_qa:
                    continue

                val_catalog: Dict[str, float] = {
                    "nitrogen_dioxide": no2_col,
                    "carbon_monoxide": co_col,
                    "methane": ch4_col,
                    "sulphur_dioxide": so2_col,
                    "formaldehyde": hcho_col,
                    "ozone": o3_col,
                    "absorbing_aerosol_index": aer_ai_val,
                    "aerosol_layer_height": alh_val,
                    "cloud_fraction": cloud_fraction,
                    "cloud_optical_depth": cloud_opt_depth,
                    "cloud_top_height": cloud_top_h,
                    "qa_value": qa_val,
                }

                for v in norm_vars:
                    canonical = TROPOMI_LEXICON.get(v.lower(), v.lower())
                    if canonical in val_catalog:
                        records.append({
                            "time": ts,
                            "lat": float(lat),
                            "lon": float(lon),
                            "variable": canonical,
                            "value": val_catalog[canonical],
                            "unit": TROPOMI_PARAMETERS[canonical]["unit"],
                            "qa_value": qa_val,
                        })
        else:
            for ts in date_range:
                ts_overpass = ts + pd.Timedelta(hours=overpass_hour)
                doy = ts.day_of_year

                cloud_fraction = round(max(0.0, min(1.0, 0.30 + 0.20 * math.cos(doy / 18.0))), 3)
                qa_val = round(max(0.1, min(1.0, 0.95 - 0.65 * cloud_fraction)), 2)

                if qa_val < min_qa:
                    continue

                val_catalog = {
                    "nitrogen_dioxide": round(25.0 + 10.0 * math.sin(doy / 20.0), 2),
                    "carbon_monoxide": round(0.032 + 0.008 * math.cos(doy / 35.0), 4),
                    "methane": round(1895.0 + 12.0 * math.sin(doy / 45.0), 1),
                    "sulphur_dioxide": round(0.12 + 0.05 * math.sin(doy / 15.0), 3),
                    "formaldehyde": round(55.0 + 20.0 * math.cos(doy / 30.0), 2),
                    "ozone": round(268.0 + 10.0 * math.sin(doy / 60.0), 1),
                    "absorbing_aerosol_index": round(0.45 + 0.35 * math.sin(doy / 25.0), 3),
                    "aerosol_layer_height": round(2200.0 + 400.0 * math.sin(doy / 20.0), 1),
                    "cloud_fraction": cloud_fraction,
                    "cloud_optical_depth": round(10.0 + 12.0 * cloud_fraction, 2),
                    "cloud_top_height": round(2500.0 + 3500.0 * cloud_fraction, 1),
                    "qa_value": qa_val,
                }

                for v in norm_vars:
                    canonical = TROPOMI_LEXICON.get(v.lower(), v.lower())
                    if canonical in val_catalog:
                        records.append({
                            "time": ts_overpass,
                            "lat": float(lat),
                            "lon": float(lon),
                            "variable": canonical,
                            "value": val_catalog[canonical],
                            "unit": TROPOMI_PARAMETERS[canonical]["unit"],
                            "qa_value": qa_val,
                        })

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
        min_qa: float = 0.50,
        format: str = "wide",
        output_dir: Optional[Union[str, Path]] = None,
        save_parquet: bool = False,
        **kwargs: Any,
    ) -> Union[pd.DataFrame, Path]:
        """
        Extract Copernicus Sentinel-5P TROPOMI Level-2 atmospheric observations.

        Raises ``RuntimeError`` unless ``synthetic_fallback_allowed()`` is True.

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
        if not synthetic_fallback_allowed():
            raise RuntimeError(
                "TROPOMI direct Copernicus Sentinel-5P Level-2 ingestion is not configured; "
                "heuristic CAMS/Open-Meteo and orbital proxy derivations are disabled unless "
                "MW_ALLOW_SYNTHETIC_FALLBACK=1 is explicitly set."
            )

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
            default_start="2024-01-01",
            default_end="2024-01-07",
        )

        norm_vars = self._normalize_variables(variables)
        if not norm_vars:
            vars_requested = ["nitrogen_dioxide", "absorbing_aerosol_index"]
        elif any(v.lower() == "all" for v in norm_vars):
            vars_requested = list(TROPOMI_PARAMETERS.keys())
        else:
            vars_requested = [TROPOMI_LEXICON.get(v.lower(), v.lower()) for v in norm_vars]

        all_records: List[Dict[str, Any]] = []
        tasks_to_run: List[Tuple[Dict[str, Any], Path]] = []

        for loc in locs:
            c_lat = loc["lat"]
            c_lon = loc["lon"]
            loc_label = loc["name"]

            cache_key: Dict[str, Any] = {
                "source": "tropomi_v2",
                "lat": round(float(c_lat), 4),
                "lon": round(float(c_lon), 4),
                "start": s_date,
                "end": e_date,
                "min_qa": float(min_qa),
                "synthetic": True,
            }
            cache_file = self._get_cache_path(
                "tropomi",
                cache_key,
                location_name=loc_label,
                variables=vars_requested,
            )
            if self._is_cache_valid(cache_file):
                try:
                    cached_df = self._read_cache_parquet(cache_file)
                    cached_records = cached_df.to_dict(orient="records")
                    for rec in cached_records:
                        rec["location"] = loc_label
                    all_records.extend(cached_records)
                    continue
                except Exception:
                    pass

            tasks_to_run.append((loc, cache_file))

        if tasks_to_run:
            def _fetch_and_cache(loc_info: Dict[str, Any], c_file: Path) -> List[Dict[str, Any]]:
                c_lat = loc_info["lat"]
                c_lon = loc_info["lon"]
                lbl = loc_info["name"]

                recs = self._fetch_overpass_point(
                    lat=c_lat,
                    lon=c_lon,
                    start_date=s_date,
                    end_date=e_date,
                    requested_vars=vars_requested,
                    min_qa=min_qa,
                )
                for r in recs:
                    r["location"] = lbl

                if recs:
                    self._write_cache_parquet(pd.DataFrame(recs), c_file)

                return recs

            if len(tasks_to_run) == 1:
                loc_item, cache_path = tasks_to_run[0]
                all_records.extend(_fetch_and_cache(loc_item, cache_path))
            else:
                with ThreadPoolExecutor(max_workers=min(self.max_workers, len(tasks_to_run))) as executor:
                    futures = [
                        executor.submit(_fetch_and_cache, item[0], item[1])
                        for item in tasks_to_run
                    ]
                    for fut in as_completed(futures):
                        all_records.extend(fut.result())

        df = self._reshape_output(all_records, format=format)
        if save_parquet:
            target_dir = output_dir if output_dir is not None else (self.output_dir or self.cache_dir)
            return write_output_parquet(df, target_dir, self.extractor_name, s_ts, e_ts)
        return df


__all__ = [
    "TROPOMI",
    "TROPOMI_LEXICON",
    "TROPOMI_PARAMETERS",
    "TROPOMI_PRODUCTS",
    "list_tropomi_parameters",
]
