"""
Copernicus Atmosphere Monitoring Service (CAMS) Extraction Wrapper for MasharikiWeather.

Provides unified interfaces for querying atmospheric composition, Aerosol Optical
Depth (AOD 550nm), Saharan and local mineral dust plumes, particulate matter
(PM2.5, PM10), trace gases (NO2, SO2, CO, O3, NH3), and surface solar ultraviolet
radiation.
"""

from __future__ import annotations

import json
import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import pandas as pd

from ..registry import SourceRegistry, register_source
from .common import (
    BasePointAPIWrapper,
    SpatialBoundingBox,
    atomic_write_parquet,
    http_get_bytes,
    parse_date_bounds,
    resolve_point_locations,
)

logger = logging.getLogger("MasharikiWeather.CAMS")

# ==============================================================================
# Parameter Definitions & Metadata Dictionary
# ==============================================================================

CAMS_PARAMETERS: Dict[str, Dict[str, Any]] = {
    "aerosol_optical_depth": {
        "api_name": "aerosol_optical_depth",
        "aliases": ["aod", "aod_550", "aod550", "total_aod"],
        "unit": "dimensionless",
        "category": "Aerosols & Dust",
        "description": "Total atmospheric Aerosol Optical Depth at 550 nm (extinction across entire vertical atmospheric column).",
    },
    "dust": {
        "api_name": "dust",
        "aliases": ["saharan_dust", "desert_dust", "mineral_dust"],
        "unit": "ug m**-3",
        "category": "Aerosols & Dust",
        "description": "Surface mass concentration of mineral/desert dust particles (e.g., Saharan and Chalbi/Somali dust plumes).",
    },
    "pm2_5": {
        "api_name": "pm2_5",
        "aliases": ["pm25", "pm_2_5", "particulate_matter_2_5"],
        "unit": "ug m**-3",
        "category": "Particulate Matter",
        "description": "Fine particulate matter with aerodynamic diameter <= 2.5 um (primary public health risk metric).",
    },
    "pm10": {
        "api_name": "pm10",
        "aliases": ["pm_10", "particulate_matter_10", "coarse_pm"],
        "unit": "ug m**-3",
        "category": "Particulate Matter",
        "description": "Inhalable particulate matter with aerodynamic diameter <= 10 um.",
    },
    "nitrogen_dioxide": {
        "api_name": "nitrogen_dioxide",
        "aliases": ["no2", "no_2"],
        "unit": "ug m**-3",
        "category": "Trace Gases",
        "description": "Nitrogen dioxide surface concentration (key marker of fossil fuel combustion and urban traffic).",
    },
    "sulphur_dioxide": {
        "api_name": "sulphur_dioxide",
        "aliases": ["so2", "so_2", "sulfur_dioxide"],
        "unit": "ug m**-3",
        "category": "Trace Gases",
        "description": "Sulphur dioxide surface concentration (volcanic emissions and industrial combustion).",
    },
    "carbon_monoxide": {
        "api_name": "carbon_monoxide",
        "aliases": ["co"],
        "unit": "ug m**-3",
        "category": "Trace Gases",
        "description": "Carbon monoxide surface concentration (biomass burning, wildfires, and incomplete combustion).",
    },
    "ozone": {
        "api_name": "ozone",
        "aliases": ["o3", "surface_ozone", "tropospheric_ozone"],
        "unit": "ug m**-3",
        "category": "Trace Gases",
        "description": "Ground-level surface ozone concentration (secondary photochemical pollutant formed from NOx and VOCs under sunlight).",
    },
    "ammonia": {
        "api_name": "ammonia",
        "aliases": ["nh3"],
        "unit": "ug m**-3",
        "category": "Trace Gases",
        "description": "Ammonia surface concentration (primarily from agricultural livestock and fertilizer applications).",
    },
    "uv_index": {
        "api_name": "uv_index",
        "aliases": ["uv", "uvi", "all_sky_uv"],
        "unit": "index (0-12+)",
        "category": "Radiation & UV",
        "description": "All-sky surface Ultraviolet Index, taking into account clouds, ozone, and aerosol attenuation.",
    },
    "uv_index_clear_sky": {
        "api_name": "uv_index_clear_sky",
        "aliases": ["uv_clear", "clear_sky_uv", "uv_cs"],
        "unit": "index (0-12+)",
        "category": "Radiation & UV",
        "description": "Theoretical maximum Clear-Sky UV Index in the absence of clouds.",
    },
    "us_aqi": {
        "api_name": "us_aqi",
        "aliases": ["aqi", "us_air_quality_index"],
        "unit": "AQI index (0-500)",
        "category": "Air Quality Indices",
        "description": "United States EPA Air Quality Index based on multi-pollutant maximum risk calculation.",
    },
    "european_aqi": {
        "api_name": "european_aqi",
        "aliases": ["eaqi", "eu_aqi", "european_air_quality_index"],
        "unit": "EAQI index (0-100)",
        "category": "Air Quality Indices",
        "description": "European Air Quality Index rating overall air cleanliness according to EU standards.",
    },
    "alder_pollen": {
        "api_name": "alder_pollen",
        "aliases": ["pollen_alder"],
        "unit": "grains m**-3",
        "category": "Pollen & Allergens",
        "description": "Alder tree pollen count.",
    },
    "birch_pollen": {
        "api_name": "birch_pollen",
        "aliases": ["pollen_birch"],
        "unit": "grains m**-3",
        "category": "Pollen & Allergens",
        "description": "Birch tree pollen count.",
    },
    "grass_pollen": {
        "api_name": "grass_pollen",
        "aliases": ["pollen_grass"],
        "unit": "grains m**-3",
        "category": "Pollen & Allergens",
        "description": "Grass pollen count.",
    },
    "olive_pollen": {
        "api_name": "olive_pollen",
        "aliases": ["pollen_olive"],
        "unit": "grains m**-3",
        "category": "Pollen & Allergens",
        "description": "Olive tree pollen count.",
    },
    "ragweed_pollen": {
        "api_name": "ragweed_pollen",
        "aliases": ["pollen_ragweed"],
        "unit": "grains m**-3",
        "category": "Pollen & Allergens",
        "description": "Ragweed pollen count.",
    },
}

CAMS_AQ_LEXICON: Dict[str, str] = {}
for _param_key, _meta in CAMS_PARAMETERS.items():
    _api_name = _meta["api_name"]
    CAMS_AQ_LEXICON[_param_key] = _api_name
    CAMS_AQ_LEXICON[_api_name] = _api_name
    for _alias in _meta.get("aliases", []):
        CAMS_AQ_LEXICON[_alias.lower().strip()] = _api_name

DEFAULT_CAMS_AQ_VARS: List[str] = [
    "aerosol_optical_depth",
    "dust",
    "pm2_5",
    "pm10",
    "nitrogen_dioxide",
    "ozone",
    "uv_index",
]

AQI_CATEGORIES: List[Dict[str, Any]] = [
    {"min": 0, "max": 50, "label": "Good", "color": "#00e400", "advisory": "Air quality is satisfactory; air pollution poses little or no risk."},
    {"min": 51, "max": 100, "label": "Moderate", "color": "#ffff00", "advisory": "Air quality is acceptable; sensitive individuals may experience minor symptoms."},
    {"min": 101, "max": 150, "label": "Unhealthy for Sensitive Groups", "color": "#ff7e00", "advisory": "Members of sensitive groups may experience health effects; general public unlikely affected."},
    {"min": 151, "max": 200, "label": "Unhealthy", "color": "#ff0000", "advisory": "Everyone may begin to experience health effects; sensitive groups may experience more serious effects."},
    {"min": 201, "max": 300, "label": "Very Unhealthy", "color": "#8f3f97", "advisory": "Health alert: risk of health effects is increased for everyone."},
    {"min": 301, "max": 500, "label": "Hazardous", "color": "#7e0023", "advisory": "Health warning of emergency conditions: everyone is more likely to be affected."},
]


def classify_aqi(aqi_value: float) -> Dict[str, Any]:
    """
    Classify a US EPA Air Quality Index value into its official health category,
    display color, and health advisory recommendation.

    Mathematical docstring:
    Input: scalar aqi_value in [0, inf) or NaN.
    Output: metadata dict describing the categorical interval containing aqi_value.

    Parameters
    ----------
    aqi_value : float
        Numeric US EPA Air Quality Index value [0, 500+].

    Returns
    -------
    Dict[str, Any]
        Classification details including label, color, and advisory message.
    """
    if pd.isna(aqi_value):
        return {"label": "Unknown", "color": "#95a5a6", "advisory": "No data available."}
    v = float(aqi_value)
    for cat in AQI_CATEGORIES:
        if cat["min"] <= v <= cat["max"]:
            return {
                "value": v,
                "label": cat["label"],
                "color": cat["color"],
                "advisory": cat["advisory"],
            }
    if v > 500:
        return {
            "value": v,
            "label": "Beyond Index (Hazardous)",
            "color": "#7e0023",
            "advisory": "Emergency air quality hazard.",
        }
    return {"value": v, "label": "Good", "color": "#00e400", "advisory": "Air quality is satisfactory."}


def list_cams_parameters(category: Optional[str] = None) -> pd.DataFrame:
    """
    List all CAMS variables, optionally filtered by category.

    Mathematical docstring:
    Input: optional category substring filter.
    Output: DataFrame of shape (N_matching_params, 6).

    Parameters
    ----------
    category : str, optional
        Category filter string (e.g., 'Aerosols & Dust', 'Particulate Matter',
        'Trace Gases', 'Radiation & UV', 'Air Quality Indices', 'Pollen & Allergens').

    Returns
    -------
    pd.DataFrame
        Catalog table with columns ['Variable', 'API Name', 'Category', 'Unit', 'Aliases', 'Description'].
    """
    rows: List[Dict[str, Any]] = []
    cat_lower = category.lower().strip() if category else None
    for name, meta in CAMS_PARAMETERS.items():
        cat = str(meta.get("category", ""))
        if cat_lower and cat_lower not in cat.lower():
            continue
        rows.append(
            {
                "Variable": name,
                "API Name": meta.get("api_name", name),
                "Category": cat,
                "Unit": meta.get("unit", ""),
                "Aliases": ", ".join(meta.get("aliases", [])),
                "Description": meta.get("description", ""),
            }
        )
    return pd.DataFrame(rows)


def get_cams_metadata() -> Dict[str, Any]:
    """
    Retrieve metadata regarding the CAMS dataset architecture, resolution, and citation.

    Returns
    -------
    Dict[str, Any]
        Metadata configuration parameters and citation references.
    """
    return {
        "provider": "European Union Copernicus Earth Observation Programme / ECMWF",
        "program": "Copernicus Atmosphere Monitoring Service (CAMS)",
        "api_service": "Open-Meteo Air Quality REST API (Zero-Key)",
        "api_endpoint": "https://air-quality-api.open-meteo.com/v1/air-quality",
        "spatial_resolution": "0.4 deg (~40 km grid cell) Global CAMS model",
        "temporal_resolution": "Hourly (continuous 24-hr resolution)",
        "temporal_coverage": "2023 through present (operational reanalysis) + 5-day rolling forecast",
        "primary_applications": [
            "Solar radiation atmospheric attenuation (Aerosol Optical Depth)",
            "Desert dust transport and particulate matter modeling (PM2.5, PM10)",
            "Urban photochemical air quality monitoring (NO2, O3, CO, SO2)",
            "Surface solar Ultraviolet Index forecasting",
            "Public health epidemiology and WHO air quality benchmark compliance",
        ],
        "license": "Copernicus open data policy (free and open access for commercial and academic purposes)",
        "citation": "Inness, A., et al. (2019). The CAMS reanalysis of atmospheric composition. Atmos. Chem. Phys., 19(6), 3515-3556.",
    }


# ==============================================================================
# CAMS Wrapper Client
# ==============================================================================


@register_source(SourceRegistry.get("cams"), overwrite=True)
class CAMS(BasePointAPIWrapper):
    """
    Client for querying Copernicus Atmosphere Monitoring Service (CAMS)
    aerosols, particulate matter, trace gases, and solar UV radiation.
    """

    extractor_name: str = "cams"
    OPENMETEO_AQ_URL: str = "https://air-quality-api.open-meteo.com/v1/air-quality"

    def __init__(
        self,
        soda_email: Optional[str] = None,
        output_dir: Optional[Union[str, Path]] = None,
        cache_dir: Optional[Union[str, Path]] = None,
        cache_ttl_hours: float = 168.0,
        rate_limit_delay: float = 0.2,
        max_workers: int = 4,
    ) -> None:
        resolved_cache = cache_dir if cache_dir is not None else (Path(output_dir) / "cache" if output_dir is not None else None)
        super().__init__(
            cache_dir=resolved_cache,
            cache_ttl_hours=cache_ttl_hours,
            max_workers=max_workers,
            rate_limit_delay=rate_limit_delay,
            source_name=self.extractor_name,
        )
        self.output_dir: Optional[Path] = Path(output_dir) if output_dir is not None else None
        self.soda_email: Optional[str] = soda_email or os.environ.get("SODA_EMAIL") or os.environ.get("CAMS_EMAIL")

    def _resolve_variable_mapping(
        self,
        variables: Optional[Union[List[str], Sequence[str], str]],
    ) -> Tuple[List[str], List[str], Dict[str, str]]:
        """Resolve requested variable tokens into canonical labels and API names."""
        norm_vars = self._normalize_variables(variables)
        if not norm_vars:
            vars_requested = list(DEFAULT_CAMS_AQ_VARS)
        elif any(v.lower() == "all" for v in norm_vars):
            vars_requested = list(CAMS_PARAMETERS.keys())
        else:
            vars_requested = norm_vars

        api_vars: List[str] = []
        var_to_canon: Dict[str, str] = {}
        for v in vars_requested:
            v_clean = v.lower().strip()
            mapped = CAMS_AQ_LEXICON.get(v_clean, v_clean)
            api_vars.append(mapped)
            var_to_canon[mapped] = v_clean

        return vars_requested, sorted(set(api_vars)), var_to_canon

    def fetch_point(
        self,
        lat: float,
        lon: float,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        past_days: Optional[int] = None,
        forecast_days: Optional[int] = None,
        variables: Optional[Union[List[str], Sequence[str], str]] = None,
        location_name: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        Fetch CAMS global atmospheric data for a single latitude/longitude coordinate.

        Mathematical docstring:
        Input:
            lat: scalar float in [-90.0, 90.0]
            lon: scalar float in [-180.0, 180.0]
            temporal: interval [T_start, T_end]
        Output:
            List of N_records dicts with keys:
            ['time', 'location', 'lat', 'lon', 'variable', 'value']
            where 'time' is a tz-naive UTC pd.Timestamp.

        Parameters
        ----------
        lat : float
            Latitude in degrees (-90 to 90).
        lon : float
            Longitude in degrees (-180 to 180).
        start_date : str, optional
            ISO start date string ('YYYY-MM-DD').
        end_date : str, optional
            ISO end date string ('YYYY-MM-DD').
        past_days : int, optional
            Number of past days (0 to 92) relative to current time.
        forecast_days : int, optional
            Number of forecast days (1 to 7) relative to current time.
        variables : sequence of str or str, optional
            Variable names or aliases. Defaults to ``DEFAULT_CAMS_AQ_VARS``.
        location_name : str, optional
            Human-readable location label included in cache keys and records.

        Returns
        -------
        List[Dict[str, Any]]
            List of hourly observation records with tz-naive UTC timestamps.
        """
        loc_label = location_name or f"{lat:.3f}_{lon:.3f}"
        vars_requested, api_vars, var_to_canon = self._resolve_variable_mapping(variables)

        cache_params: Dict[str, Any] = {
            "source": "cams_aq",
            "endpoint": self.OPENMETEO_AQ_URL,
            "lat": round(float(lat), 4),
            "lon": round(float(lon), 4),
            "start": start_date or "",
            "end": end_date or "",
            "past": int(past_days) if past_days is not None else 0,
            "forecast": int(forecast_days) if forecast_days is not None else 0,
        }
        cache_file = self._get_cache_path(
            "cams_aq",
            cache_params,
            location_name=loc_label,
            variables=vars_requested,
            components=api_vars,
        )
        if self._is_cache_valid(cache_file):
            try:
                cached_df = self._read_cache_parquet(cache_file)
                return cached_df.to_dict(orient="records")
            except Exception as exc:
                logger.warning("Ignoring corrupt CAMS cache %s: %s", cache_file, exc)

        params: Dict[str, Any] = {
            "latitude": f"{float(lat):.4f}",
            "longitude": f"{float(lon):.4f}",
            "hourly": ",".join(api_vars),
            "timezone": "UTC",
        }
        if past_days is not None or forecast_days is not None:
            if past_days is not None:
                params["past_days"] = int(past_days)
            if forecast_days is not None:
                params["forecast_days"] = int(forecast_days)
        elif start_date and end_date:
            params["start_date"] = start_date
            params["end_date"] = end_date
        else:
            params["past_days"] = 3
            params["forecast_days"] = 3

        if self.rate_limit_delay > 0:
            time.sleep(self.rate_limit_delay)
        raw_bytes = http_get_bytes(self.OPENMETEO_AQ_URL, params=params, timeout=45.0)
        data = json.loads(raw_bytes.decode("utf-8"))

        records: List[Dict[str, Any]] = []
        hourly_data = data.get("hourly", {})
        raw_times = hourly_data.get("time", [])
        times = (
            pd.to_datetime(raw_times, utc=True).tz_convert("UTC").tz_localize(None)
            if raw_times
            else pd.DatetimeIndex([])
        )

        for api_var in api_vars:
            canon_name = var_to_canon.get(api_var, api_var)
            vals = hourly_data.get(api_var, []) or []
            for ts, val in zip(times, vals):
                if val is not None and not pd.isna(val):
                    records.append(
                        {
                            "time": pd.Timestamp(ts),
                            "location": loc_label,
                            "lat": float(lat),
                            "lon": float(lon),
                            "variable": canon_name,
                            "value": float(val),
                        }
                    )

        if records:
            self._write_cache_parquet(pd.DataFrame(records), cache_file)

        return records

    def extract(
        self,
        locations: Optional[Union[Dict[str, Any], Tuple[float, float], List[Any], str]] = None,
        lat: Optional[float] = None,
        lon: Optional[float] = None,
        region: Optional[str] = None,
        variables: Optional[Union[List[str], Sequence[str], str]] = None,
        start_date: Optional[Union[str, date, datetime, pd.Timestamp]] = None,
        end_date: Optional[Union[str, date, datetime, pd.Timestamp]] = None,
        past_days: Optional[int] = None,
        forecast_days: Optional[int] = None,
        format: str = "wide",
        bbox: Optional[Union[SpatialBoundingBox, Sequence[float], Dict[str, float], str]] = None,
        save_parquet: bool = False,
        output_dir: Optional[Union[str, Path]] = None,
    ) -> Union[pd.DataFrame, Path]:
        """
        Extract CAMS atmospheric data for one or multiple locations or a bounding box.

        Mathematical docstring:
        Input:
            locations: N point coordinates, preset name, or SpatialBoundingBox (sampled as 3x3 = 9 points).
            variables: C atmospheric species (string or sequence of strings).
            temporal: inclusive UTC-naive interval [T_start, T_end].
        Output:
            - Wide format: DataFrame of shape (T_timestamps, N_locations * C_variables) or (T_timestamps, C_variables)
              with tz-naive UTC DatetimeIndex named 'time'.
            - Long format: DataFrame of shape (N_records, 6) with tz-naive UTC 'time' column.
            - If ``save_parquet=True``, returns ``Path`` to the atomically written Parquet file.

        Parameters
        ----------
        locations : dict, tuple, list, or str, optional
            Target site or list of target sites.
        lat, lon : float, optional
            Direct coordinates.
        region : str, optional
            Named region preset (e.g., 'kenya', 'east_africa').
        variables : sequence of str or str, optional
            Variables to retrieve (e.g., ['aod', 'pm2_5', 'dust', 'uv_index'] or 'pm2_5').
        start_date, end_date : str, date, datetime, or pd.Timestamp, optional
            Date range boundaries (normalized to UTC-naive).
        past_days : int, optional
            Number of past days (0 to 92).
        forecast_days : int, optional
            Number of forecast days (1 to 7).
        format : str, default 'wide'
            'wide' (DatetimeIndex with variables as columns) or 'long'.
        bbox : SpatialBoundingBox, sequence, dict, or str, optional
            Bounding box sampled on a 3x3 mesh when ``locations`` is not specified.
        save_parquet : bool, default False
            If True, atomically write extracted table to Parquet and return its Path.
        output_dir : str or Path, optional
            Target directory when ``save_parquet=True``.

        Returns
        -------
        Union[pd.DataFrame, Path]
            Standardized atmospheric time series or Path to saved Parquet artifact.
        """
        locs = resolve_point_locations(
            locations=locations,
            lat=lat,
            lon=lon,
            region=region,
            bbox=bbox,
        )

        s_date: Optional[str] = None
        e_date: Optional[str] = None
        s_ts: Optional[pd.Timestamp] = None
        e_ts: Optional[pd.Timestamp] = None
        if start_date is not None:
            s_ts, e_ts = parse_date_bounds(
                start_date,
                end_date if end_date is not None else start_date,
                inclusive_date_only=True,
            )
            s_date = s_ts.strftime("%Y-%m-%d")
            e_date = e_ts.strftime("%Y-%m-%d")

        norm_vars = self._normalize_variables(variables)
        all_records: List[Dict[str, Any]] = []

        if len(locs) == 1:
            loc = locs[0]
            all_records = self.fetch_point(
                lat=loc["lat"],
                lon=loc["lon"],
                start_date=s_date,
                end_date=e_date,
                past_days=past_days,
                forecast_days=forecast_days,
                variables=norm_vars,
                location_name=loc["name"],
            )
        else:
            errors: List[Tuple[str, BaseException]] = []
            with ThreadPoolExecutor(max_workers=min(self.max_workers, len(locs))) as executor:
                futures = {
                    executor.submit(
                        self.fetch_point,
                        lat=loc["lat"],
                        lon=loc["lon"],
                        start_date=s_date,
                        end_date=e_date,
                        past_days=past_days,
                        forecast_days=forecast_days,
                        variables=norm_vars,
                        location_name=loc["name"],
                    ): loc["name"]
                    for loc in locs
                }
                for fut in as_completed(futures):
                    loc_name = futures[fut]
                    try:
                        all_records.extend(fut.result())
                    except Exception as exc:
                        logger.error("CAMS fetch failed for location '%s': %s", loc_name, exc)
                        errors.append((loc_name, exc))

            if errors:
                if len(errors) == 1:
                    raise errors[0][1]
                summary = "; ".join(f"{name}: {type(err).__name__}({err})" for name, err in errors)
                raise RuntimeError(
                    f"CAMS extraction failed for {len(errors)}/{len(locs)} locations: {summary}"
                ) from errors[0][1]

        if s_ts is not None and e_ts is not None and all_records:
            all_records = [r for r in all_records if s_ts <= pd.Timestamp(r["time"]) <= e_ts]

        df = self._reshape_output(all_records, format=format)

        if save_parquet:
            target_dir = Path(output_dir) if output_dir is not None else (self.output_dir or self.cache_dir)
            st_tag = s_ts.strftime("%Y%m%d") if s_ts is not None else "recent"
            en_tag = e_ts.strftime("%Y%m%d") if e_ts is not None else "forecast"
            out_file = target_dir / f"cams_{st_tag}_{en_tag}.parquet"
            if isinstance(df.columns, pd.MultiIndex):
                flat_df = df.copy()
                flat_df.columns = ["_".join(str(c) for c in col).strip("_") for col in df.columns]
                atomic_write_parquet(flat_df.reset_index(), out_file, index=False)
            else:
                atomic_write_parquet(df.reset_index(), out_file, index=False)
            return out_file

        return df

    def query_aerosols(
        self,
        locations: Optional[Union[Dict[str, Any], Tuple[float, float], List[Any], str]] = None,
        lat: Optional[float] = None,
        lon: Optional[float] = None,
        region: Optional[str] = None,
        variables: Optional[Union[List[str], Sequence[str], str]] = None,
        start_date: Optional[Union[str, date, datetime, pd.Timestamp]] = None,
        end_date: Optional[Union[str, date, datetime, pd.Timestamp]] = None,
        past_days: Optional[int] = None,
        forecast_days: Optional[int] = None,
        format: str = "wide",
    ) -> pd.DataFrame:
        """Extract CAMS aerosol optical depth, desert dust, and particulate matter."""
        vars_to_query = self._normalize_variables(variables) or ["aod", "dust", "pm2_5", "pm10"]
        res = self.extract(
            locations=locations,
            lat=lat,
            lon=lon,
            region=region,
            variables=vars_to_query,
            start_date=start_date,
            end_date=end_date,
            past_days=past_days,
            forecast_days=forecast_days,
            format=format,
            save_parquet=False,
        )
        assert isinstance(res, pd.DataFrame)
        return res

    def query_air_quality(
        self,
        locations: Optional[Union[Dict[str, Any], Tuple[float, float], List[Any], str]] = None,
        lat: Optional[float] = None,
        lon: Optional[float] = None,
        region: Optional[str] = None,
        variables: Optional[Union[List[str], Sequence[str], str]] = None,
        start_date: Optional[Union[str, date, datetime, pd.Timestamp]] = None,
        end_date: Optional[Union[str, date, datetime, pd.Timestamp]] = None,
        past_days: Optional[int] = None,
        forecast_days: Optional[int] = None,
        format: str = "wide",
    ) -> pd.DataFrame:
        """Extract CAMS air quality parameters (US AQI, PM2.5, PM10, NO2, O3, CO, SO2)."""
        vars_to_query = self._normalize_variables(variables) or [
            "us_aqi",
            "pm2_5",
            "pm10",
            "no2",
            "ozone",
            "co",
            "so2",
        ]
        res = self.extract(
            locations=locations,
            lat=lat,
            lon=lon,
            region=region,
            variables=vars_to_query,
            start_date=start_date,
            end_date=end_date,
            past_days=past_days,
            forecast_days=forecast_days,
            format=format,
            save_parquet=False,
        )
        assert isinstance(res, pd.DataFrame)
        return res

    def query_forecast(
        self,
        lat: float,
        lon: float,
        forecast_days: int = 5,
        variables: Optional[Union[List[str], Sequence[str], str]] = None,
        format: str = "wide",
    ) -> pd.DataFrame:
        """Extract rolling air quality forecast (1 to 7 days ahead) for a coordinate."""
        vars_to_query = self._normalize_variables(variables) or [
            "us_aqi",
            "pm2_5",
            "pm10",
            "aod",
            "dust",
            "uv_index",
            "no2",
            "ozone",
        ]
        res = self.extract(
            lat=lat,
            lon=lon,
            forecast_days=min(max(int(forecast_days), 1), 7),
            past_days=0,
            variables=vars_to_query,
            format=format,
            save_parquet=False,
        )
        assert isinstance(res, pd.DataFrame)
        return res


__all__ = [
    "AQI_CATEGORIES",
    "CAMS",
    "CAMS_AQ_LEXICON",
    "CAMS_PARAMETERS",
    "DEFAULT_CAMS_AQ_VARS",
    "classify_aqi",
    "get_cams_metadata",
    "list_cams_parameters",
]
