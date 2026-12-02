"""
Open-Meteo High-Resolution Global Weather and Historical Reanalysis Wrapper for MasharikiWeather.

Provides unified interfaces for querying Open-Meteo global meteorological data,
including ECMWF IFS, NOAA GFS, DWD ICON, and ECMWF ERA5/ERA5-Land reanalysis.
"""

from __future__ import annotations

import json
import logging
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
    parse_utc_naive,
    resolve_point_locations,
)

logger = logging.getLogger("MasharikiWeather.OpenMeteo")

# ==============================================================================
# WMO Weather Interpretation Codes Dictionary
# ==============================================================================

WMO_WEATHER_CODES: Dict[int, Dict[str, str]] = {
    0: {"description": "Clear sky", "icon": "clear_sky"},
    1: {"description": "Mainly clear", "icon": "mainly_clear"},
    2: {"description": "Partly cloudy", "icon": "partly_cloudy"},
    3: {"description": "Overcast", "icon": "overcast"},
    45: {"description": "Fog", "icon": "fog"},
    48: {"description": "Depositing rime fog", "icon": "rime_fog"},
    51: {"description": "Light drizzle", "icon": "light_drizzle"},
    53: {"description": "Moderate drizzle", "icon": "moderate_drizzle"},
    55: {"description": "Dense drizzle", "icon": "dense_drizzle"},
    56: {"description": "Light freezing drizzle", "icon": "light_freezing_drizzle"},
    57: {"description": "Dense freezing drizzle", "icon": "dense_freezing_drizzle"},
    61: {"description": "Slight rain", "icon": "slight_rain"},
    63: {"description": "Moderate rain", "icon": "moderate_rain"},
    65: {"description": "Heavy rain", "icon": "heavy_rain"},
    66: {"description": "Light freezing rain", "icon": "light_freezing_rain"},
    67: {"description": "Heavy freezing rain", "icon": "heavy_freezing_rain"},
    71: {"description": "Slight snow fall", "icon": "slight_snow"},
    73: {"description": "Moderate snow fall", "icon": "moderate_snow"},
    75: {"description": "Heavy snow fall", "icon": "heavy_snow"},
    77: {"description": "Snow grains", "icon": "snow_grains"},
    80: {"description": "Slight rain showers", "icon": "slight_rain_showers"},
    81: {"description": "Moderate rain showers", "icon": "moderate_rain_showers"},
    82: {"description": "Violent rain showers", "icon": "violent_rain_showers"},
    85: {"description": "Slight snow showers", "icon": "slight_snow_showers"},
    86: {"description": "Heavy snow showers", "icon": "heavy_snow_showers"},
    95: {"description": "Thunderstorm", "icon": "thunderstorm"},
    96: {"description": "Thunderstorm with slight hail", "icon": "thunderstorm_slight_hail"},
    99: {"description": "Thunderstorm with heavy hail", "icon": "thunderstorm_heavy_hail"},
}


def decode_weather_code(code: Union[int, float]) -> Dict[str, str]:
    """
    Translate a numeric WMO weather interpretation code into a human-readable
    description and weather condition key.

    Parameters
    ----------
    code : int or float
        Numeric WMO code value.

    Returns
    -------
    Dict[str, str]
        Dictionary with 'description' and 'icon' string fields.
    """
    if pd.isna(code):
        return {"description": "Unknown", "icon": "unknown"}
    c = int(code)
    return WMO_WEATHER_CODES.get(c, {"description": f"Weather code {c}", "icon": "unknown"})


OPEN_METEO_MODELS: Dict[str, str] = {
    "auto": "Seamless multi-model blend optimized by location",
    "ecmwf_ifs025": "ECMWF Integrated Forecasting System (9 km global operational model)",
    "gfs_seamless": "NOAA Global Forecast System (13 km / 25 km)",
    "icon_seamless": "DWD ICON (11 km global nonhydrostatic model)",
    "era5_seamless": "ECMWF ERA5 / ERA5-Land reanalysis (1940 to present)",
}

# ==============================================================================
# Parameter Definitions & Metadata Dictionary
# ==============================================================================

OPENMETEO_PARAMETERS: Dict[str, Dict[str, Any]] = {
    "temperature_2m": {
        "api_name": "temperature_2m",
        "aliases": ["temp", "t2m", "temperature", "air_temp", "2m_temperature"],
        "unit": "degC",
        "category": "Temperature & Humidity",
        "description": "Air temperature at 2 meters above ground level.",
    },
    "relative_humidity_2m": {
        "api_name": "relative_humidity_2m",
        "aliases": ["rh", "rh2m", "humidity", "relative_humidity"],
        "unit": "%",
        "category": "Temperature & Humidity",
        "description": "Relative humidity at 2 meters above ground level.",
    },
    "dew_point_2m": {
        "api_name": "dew_point_2m",
        "aliases": ["dew_point", "td2m", "dewpoint", "2m_dewpoint_temperature"],
        "unit": "degC",
        "category": "Temperature & Humidity",
        "description": "Dew point temperature at 2 meters above ground level.",
    },
    "apparent_temperature": {
        "api_name": "apparent_temperature",
        "aliases": ["feels_like", "heat_index", "wind_chill"],
        "unit": "degC",
        "category": "Temperature & Humidity",
        "description": "Apparent temperature (feels-like temperature combining wind chill and humidity index).",
    },
    "precipitation": {
        "api_name": "precipitation",
        "aliases": ["precip", "rain_total", "rainfall", "total_precipitation"],
        "unit": "mm",
        "category": "Precipitation & Hydrology",
        "description": "Total liquid precipitation (rain, showers) accumulated during the preceding hour.",
    },
    "rain": {
        "api_name": "rain",
        "aliases": ["large_scale_rain", "rainfall_amount"],
        "unit": "mm",
        "category": "Precipitation & Hydrology",
        "description": "Large-scale stratiform rain accumulation.",
    },
    "showers": {
        "api_name": "showers",
        "aliases": ["convective_rain", "convective_showers", "convective_precipitation"],
        "unit": "mm",
        "category": "Precipitation & Hydrology",
        "description": "Convective rain showers from cumulus/cumulonimbus clouds.",
    },
    "precipitation_probability": {
        "api_name": "precipitation_probability",
        "aliases": ["pop", "precip_prob", "rain_chance"],
        "unit": "%",
        "category": "Precipitation & Hydrology",
        "description": "Probability of precipitation exceeding 0.1 mm during the hour.",
    },
    "et0_fao_evapotranspiration": {
        "api_name": "et0_fao_evapotranspiration",
        "aliases": ["et0", "evapotranspiration", "reference_et", "fao_et0"],
        "unit": "mm",
        "category": "Precipitation & Hydrology",
        "description": "Reference potential evapotranspiration calculated using the FAO-56 Penman-Monteith equation.",
    },
    "surface_pressure": {
        "api_name": "surface_pressure",
        "aliases": ["sp", "station_pressure"],
        "unit": "hPa",
        "category": "Atmospheric Pressure",
        "description": "Atmospheric pressure measured at surface elevation.",
    },
    "pressure_msl": {
        "api_name": "pressure_msl",
        "aliases": ["mslp", "msl", "barometer", "sea_level_pressure", "mean_sea_level_pressure"],
        "unit": "hPa",
        "category": "Atmospheric Pressure",
        "description": "Atmospheric pressure reduced to Mean Sea Level (MSL).",
    },
    "wind_speed_10m": {
        "api_name": "wind_speed_10m",
        "aliases": ["wind_speed", "ws10m", "ws", "wind"],
        "unit": "m s**-1",
        "category": "Wind",
        "description": "Horizontal wind speed at 10 meters above ground level.",
    },
    "wind_direction_10m": {
        "api_name": "wind_direction_10m",
        "aliases": ["wind_direction", "wd10m", "wd"],
        "unit": "degrees",
        "category": "Wind",
        "description": "Wind direction at 10 meters (0 deg = North, 90 deg = East, 180 deg = South, 270 deg = West).",
    },
    "wind_gusts_10m": {
        "api_name": "wind_gusts_10m",
        "aliases": ["gusts", "wind_gusts", "max_wind", "wind_speed_of_gust"],
        "unit": "m s**-1",
        "category": "Wind",
        "description": "Maximum 3-second wind gust observed during the preceding hour at 10m.",
    },
    "wind_speed_100m": {
        "api_name": "wind_speed_100m",
        "aliases": ["wind_100m", "ws100m", "turbine_wind"],
        "unit": "m s**-1",
        "category": "Wind",
        "description": "Wind speed at 100 meters above ground level (representative hub height for wind turbines).",
    },
    "cloud_cover": {
        "api_name": "cloud_cover",
        "aliases": ["clouds", "cloudcover", "tcc", "total_clouds", "total_cloud_cover"],
        "unit": "%",
        "category": "Cloud Cover",
        "description": "Total cloud cover across all atmospheric levels (0 = completely clear, 100 = completely overcast).",
    },
    "cloud_cover_low": {
        "api_name": "cloud_cover_low",
        "aliases": ["lcc", "low_clouds", "low_cloud_cover"],
        "unit": "%",
        "category": "Cloud Cover",
        "description": "Low cloud cover (altitude < 2 km above ground level).",
    },
    "cloud_cover_mid": {
        "api_name": "cloud_cover_mid",
        "aliases": ["mcc", "mid_clouds", "medium_cloud_cover"],
        "unit": "%",
        "category": "Cloud Cover",
        "description": "Mid-level cloud cover (altitude 2 km to 6 km above ground level).",
    },
    "cloud_cover_high": {
        "api_name": "cloud_cover_high",
        "aliases": ["hcc", "high_clouds", "cirrus", "high_cloud_cover"],
        "unit": "%",
        "category": "Cloud Cover",
        "description": "High-altitude cloud cover (altitude > 6 km above ground level).",
    },
    "shortwave_radiation": {
        "api_name": "shortwave_radiation",
        "aliases": [
            "ghi",
            "solar",
            "solar_radiation",
            "solar_rad",
            "surface_downwelling_shortwave_flux",
        ],
        "unit": "W m**-2",
        "category": "Solar Radiation",
        "description": "Global Horizontal Irradiance (GHI). Total incoming solar shortwave flux reaching the surface.",
    },
    "direct_normal_irradiance": {
        "api_name": "direct_normal_irradiance",
        "aliases": ["dni", "beam_normal"],
        "unit": "W m**-2",
        "category": "Solar Radiation",
        "description": "Direct Normal Irradiance (DNI). Beam radiation on a surface tracking the sun.",
    },
    "soil_temperature_0_to_7cm": {
        "api_name": "soil_temperature_0_to_7cm",
        "aliases": ["soil_temp_0_7", "topsoil_temp", "soil_temperature"],
        "unit": "degC",
        "category": "Soil & Agricultural",
        "description": "Soil temperature in the 0 to 7 cm topsoil layer.",
    },
    "soil_temperature_7_to_28cm": {
        "api_name": "soil_temperature_7_to_28cm",
        "aliases": ["soil_temp_7_28", "subsoil_temp"],
        "unit": "degC",
        "category": "Soil & Agricultural",
        "description": "Soil temperature in the 7 to 28 cm rootzone layer.",
    },
    "soil_moisture_0_to_7cm": {
        "api_name": "soil_moisture_0_to_7cm",
        "aliases": ["soil_moisture", "soil_moist_0_7", "topsoil_moisture"],
        "unit": "m**3 m**-3",
        "category": "Soil & Agricultural",
        "description": "Volumetric soil water content in the 0 to 7 cm layer (fraction from 0.0 to 1.0).",
    },
    "soil_moisture_7_to_28cm": {
        "api_name": "soil_moisture_7_to_28cm",
        "aliases": ["soil_moist_7_28", "rootzone_moisture"],
        "unit": "m**3 m**-3",
        "category": "Soil & Agricultural",
        "description": "Volumetric soil water content in the 7 to 28 cm rootzone layer.",
    },
    "weather_code": {
        "api_name": "weather_code",
        "aliases": ["weather", "wmo_code", "condition_code"],
        "unit": "WMO Code",
        "category": "Weather Interpretation",
        "description": "World Meteorological Organization numeric weather interpretation code (0=clear, 61-65=rain, 95=thunderstorm).",
    },
}

OPENMETEO_LEXICON: Dict[str, str] = {}
for _param_key, _meta in OPENMETEO_PARAMETERS.items():
    _api_name = _meta["api_name"]
    OPENMETEO_LEXICON[_param_key] = _api_name
    OPENMETEO_LEXICON[_api_name] = _api_name
    for _alias in _meta.get("aliases", []):
        OPENMETEO_LEXICON[_alias.lower().strip()] = _api_name

DEFAULT_OPENMETEO_VARS: List[str] = [
    "temperature_2m",
    "relative_humidity_2m",
    "precipitation",
    "surface_pressure",
    "wind_speed_10m",
    "cloud_cover",
    "shortwave_radiation",
    "et0_fao_evapotranspiration",
    "soil_moisture_0_to_7cm",
    "weather_code",
]


def list_open_meteo_parameters(category: Optional[str] = None) -> pd.DataFrame:
    """
    List all Open-Meteo variables, optionally filtered by category.

    Mathematical docstring:
    Input: optional category substring filter.
    Output: DataFrame of shape (N_matching_params, 6).

    Parameters
    ----------
    category : str, optional
        Category filter string (e.g., 'Temperature & Humidity', 'Precipitation & Hydrology',
        'Atmospheric Pressure', 'Wind', 'Cloud Cover', 'Solar Radiation',
        'Soil & Agricultural', 'Weather Interpretation').

    Returns
    -------
    pd.DataFrame
        Catalog table with columns ['Variable', 'API Name', 'Category', 'Unit', 'Aliases', 'Description'].
    """
    rows: List[Dict[str, Any]] = []
    cat_lower = category.lower().strip() if category else None
    for name, meta in OPENMETEO_PARAMETERS.items():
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


def get_open_meteo_metadata() -> Dict[str, Any]:
    """
    Retrieve full scientific metadata regarding Open-Meteo global weather and reanalysis.

    Returns
    -------
    Dict[str, Any]
        Metadata configuration parameters and citation references.
    """
    return {
        "service_name": "Open-Meteo Global Weather & Reanalysis API",
        "provider": "Open-Meteo GmbH (Germany) open-source weather initiative",
        "api_endpoints": {
            "forecast": "https://api.open-meteo.com/v1/forecast",
            "historical_archive": "https://archive-api.open-meteo.com/v1/archive",
            "ensemble": "https://ensemble-api.open-meteo.com/v1/ensemble",
        },
        "supported_models": OPEN_METEO_MODELS,
        "temporal_resolution": "Hourly continuous 24-hr profile",
        "temporal_span": "1940 to present (historical) + up to 16 days forward (operational forecast)",
        "authentication": "Zero-Key (Free and open public REST API, no key required)",
        "licensing": "Creative Commons Attribution 4.0 International (CC BY 4.0) / Open Database License (ODbL)",
        "citation": "Open-Meteo Weather API (2024). High-resolution open weather data platform. https://open-meteo.com",
    }


# ==============================================================================
# OpenMeteo Wrapper Client
# ==============================================================================


@register_source(SourceRegistry.get("open_meteo"), overwrite=True)
class OpenMeteo(BasePointAPIWrapper):
    """
    Client for querying Open-Meteo high-resolution global weather forecasts and
    historical reanalysis with archive-vs-forecast boundary splitting.
    """

    extractor_name: str = "open_meteo"
    FORECAST_URL: str = "https://api.open-meteo.com/v1/forecast"
    ARCHIVE_URL: str = "https://archive-api.open-meteo.com/v1/archive"
    ARCHIVE_CUTOFF_DAYS: int = 85

    def __init__(
        self,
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

    def _resolve_variable_mapping(
        self,
        variables: Optional[Union[List[str], Sequence[str], str]],
    ) -> Tuple[List[str], List[str], Dict[str, str]]:
        """Normalize requested variables and map aliases to Open-Meteo API names."""
        norm_vars = self._normalize_variables(variables)
        if not norm_vars:
            vars_requested = list(DEFAULT_OPENMETEO_VARS)
        elif any(v.lower() == "all" for v in norm_vars):
            vars_requested = list(OPENMETEO_PARAMETERS.keys())
        else:
            vars_requested = norm_vars

        api_vars: List[str] = []
        var_to_canon: Dict[str, str] = {}
        for v in vars_requested:
            v_clean = v.lower().strip()
            mapped = OPENMETEO_LEXICON.get(v_clean, v_clean)
            api_vars.append(mapped)
            var_to_canon[mapped] = v_clean

        return vars_requested, sorted(set(api_vars)), var_to_canon

    def _resolve_endpoint_segments(
        self,
        start_date: Optional[str],
        end_date: Optional[str],
        *,
        now_utc: Optional[pd.Timestamp] = None,
    ) -> List[Tuple[str, Optional[str], Optional[str]]]:
        """
        Route ``[start_date, end_date]`` across Open-Meteo's historical archive and
        recent forecast endpoints based on ``start_dt`` and ``end_dt`` relative to
        ``today - ARCHIVE_CUTOFF_DAYS``.

        Mathematical docstring:
        Let :math:`c = t_{\\text{today}} - \\Delta_{\\text{cutoff}}` where
        :math:`\\Delta_{\\text{cutoff}} = 85` days.
        - If :math:`e < c`: ``[(ARCHIVE_URL, s, e)]``.
        - If :math:`s \\ge c`: ``[(FORECAST_URL, s, e)]``.
        - If :math:`s < c \\le e`:
          ``[(ARCHIVE_URL, s, c - 1\\text{d}), (FORECAST_URL, c, e)]``.
        """
        if not (start_date and end_date):
            return [(self.FORECAST_URL, None, None)]

        s_day = parse_utc_naive(start_date).normalize()
        e_day = parse_utc_naive(end_date).normalize()
        if s_day > e_day:
            raise ValueError(f"start_date ({start_date}) cannot exceed end_date ({end_date})")

        ref_now = parse_utc_naive(now_utc) if now_utc is not None else pd.Timestamp.now(tz="UTC").tz_localize(None)
        cutoff = ref_now.normalize() - pd.Timedelta(days=self.ARCHIVE_CUTOFF_DAYS)

        if e_day < cutoff:
            return [(self.ARCHIVE_URL, s_day.strftime("%Y-%m-%d"), e_day.strftime("%Y-%m-%d"))]
        if s_day >= cutoff:
            return [(self.FORECAST_URL, s_day.strftime("%Y-%m-%d"), e_day.strftime("%Y-%m-%d"))]

        archive_end = cutoff - pd.Timedelta(days=1)
        return [
            (self.ARCHIVE_URL, s_day.strftime("%Y-%m-%d"), archive_end.strftime("%Y-%m-%d")),
            (self.FORECAST_URL, cutoff.strftime("%Y-%m-%d"), e_day.strftime("%Y-%m-%d")),
        ]

    def fetch_point(
        self,
        lat: float,
        lon: float,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        past_days: Optional[int] = None,
        forecast_days: Optional[int] = None,
        variables: Optional[Union[List[str], Sequence[str], str]] = None,
        model: Optional[str] = None,
        location_name: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        Fetch hourly weather time series for a single (lat, lon) coordinate.

        When ``[start_date, end_date]`` spans the historical archive cutoff, queries
        both ``ARCHIVE_URL`` and ``FORECAST_URL`` and merges records cleanly with
        tz-naive UTC timestamps.

        Mathematical docstring:
        Input:
            lat: scalar latitude [-90.0, 90.0]
            lon: scalar longitude [-180.0, 180.0]
            temporal: interval [T_start, T_end]
        Output:
            List of N_records dicts with tz-naive UTC 'time' and keys:
            ['time', 'location', 'lat', 'lon', 'variable', 'value']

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
            Number of past days (0 to 92).
        forecast_days : int, optional
            Number of forecast days (1 to 16).
        variables : sequence of str or str, optional
            Variable names or aliases.
        model : str, optional
            Target NWP model ('ecmwf_ifs025', 'gfs_seamless', 'icon_seamless', 'era5_seamless', or None).
        location_name : str, optional
            Human-readable label included in cache keys and output records.

        Returns
        -------
        List[Dict[str, Any]]
            Standardized observation records with tz-naive UTC timestamps.
        """
        loc_label = location_name or f"{float(lat):.3f}_{float(lon):.3f}"
        vars_requested, api_vars, var_to_canon = self._resolve_variable_mapping(variables)

        use_relative_window = (past_days is not None or forecast_days is not None) and not (start_date and end_date)
        segments = (
            [(self.FORECAST_URL, None, None)]
            if use_relative_window
            else self._resolve_endpoint_segments(start_date, end_date)
        )

        cache_params: Dict[str, Any] = {
            "source": "open_meteo",
            "lat": round(float(lat), 4),
            "lon": round(float(lon), 4),
            "start": start_date or "",
            "end": end_date or "",
            "past": int(past_days) if past_days is not None else 0,
            "forecast": int(forecast_days) if forecast_days is not None else 0,
            "model": model or "auto",
            "endpoints": [seg[0] for seg in segments],
        }
        cache_file = self._get_cache_path(
            "open_meteo",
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
                logger.warning("Ignoring corrupt Open-Meteo cache %s: %s", cache_file, exc)

        merged_records: Dict[Tuple[pd.Timestamp, str], Dict[str, Any]] = {}

        for endpoint, seg_start, seg_end in segments:
            params: Dict[str, Any] = {
                "latitude": f"{float(lat):.4f}",
                "longitude": f"{float(lon):.4f}",
                "hourly": ",".join(api_vars),
                "wind_speed_unit": "ms",
                "timezone": "UTC",
            }
            if model and model != "auto":
                params["models"] = model

            if seg_start is not None and seg_end is not None:
                params["start_date"] = seg_start
                params["end_date"] = seg_end
            elif past_days is not None or forecast_days is not None:
                if past_days is not None:
                    params["past_days"] = int(past_days)
                if forecast_days is not None:
                    params["forecast_days"] = int(forecast_days)
            else:
                params["past_days"] = 3
                params["forecast_days"] = 5

            if self.rate_limit_delay > 0:
                time.sleep(self.rate_limit_delay)
            raw_bytes = http_get_bytes(endpoint, params=params, timeout=45.0)
            data = json.loads(raw_bytes.decode("utf-8"))

            hourly_data = data.get("hourly", {})
            raw_times = hourly_data.get("time", [])
            times = (
                pd.to_datetime(raw_times, utc=True).tz_convert("UTC").tz_localize(None)
                if raw_times
                else pd.DatetimeIndex([])
            )

            for api_var in api_vars:
                canon_name = var_to_canon.get(api_var, api_var)
                vals = hourly_data.get(api_var)
                if vals is None and model:
                    vals = hourly_data.get(f"{api_var}_{model}")
                vals = vals or []

                for ts, val in zip(times, vals):
                    if val is not None and not pd.isna(val):
                        ts_naive = pd.Timestamp(ts)
                        merged_records[(ts_naive, canon_name)] = {
                            "time": ts_naive,
                            "location": loc_label,
                            "lat": float(lat),
                            "lon": float(lon),
                            "variable": canon_name,
                            "value": float(val),
                        }

        records = [merged_records[k] for k in sorted(merged_records.keys())]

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
        model: Optional[str] = None,
        format: str = "wide",
        bbox: Optional[Union[SpatialBoundingBox, Sequence[float], Dict[str, float], str]] = None,
        save_parquet: bool = False,
        output_dir: Optional[Union[str, Path]] = None,
    ) -> Union[pd.DataFrame, Path]:
        """
        Extract Open-Meteo weather parameters across one or more locations or a bounding box.

        Mathematical docstring:
        Input:
            locations: N point coordinates, preset name, or SpatialBoundingBox (sampled as 3x3 = 9 points).
            variables: C meteorological variables (string or sequence of strings).
            temporal: inclusive UTC-naive interval [start_date, end_date].
        Output:
            - Wide format: DataFrame of shape (T_timestamps, N_locations * C_variables) or (T_timestamps, C_variables)
              with tz-naive UTC DatetimeIndex named 'time'.
            - Long format: DataFrame of shape (N_records, 6) with tz-naive UTC 'time' column.
            - If ``save_parquet=True``, returns ``Path`` to the atomically written Parquet file.

        Parameters
        ----------
        locations : dict, tuple, list, or str, optional
            Target location or locations.
        lat, lon : float, optional
            Direct coordinates.
        region : str, optional
            Preset region name (e.g., 'kenya').
        variables : sequence of str or str, optional
            Variables or aliases to fetch.
        start_date, end_date : str, date, datetime, or pd.Timestamp, optional
            Date range boundaries (normalized to UTC-naive).
        past_days : int, optional
            Number of past days (0 to 92).
        forecast_days : int, optional
            Number of forecast days (1 to 16).
        model : str, optional
            NWP model ('ecmwf_ifs025', 'gfs_seamless', 'icon_seamless', 'era5_seamless', or None).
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
            Hourly meteorological time series or Path to saved Parquet artifact.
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
                model=model,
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
                        model=model,
                        location_name=loc["name"],
                    ): loc["name"]
                    for loc in locs
                }
                for fut in as_completed(futures):
                    loc_name = futures[fut]
                    try:
                        all_records.extend(fut.result())
                    except Exception as exc:
                        logger.error("Open-Meteo fetch failed for location '%s': %s", loc_name, exc)
                        errors.append((loc_name, exc))

            if errors:
                if len(errors) == 1:
                    raise errors[0][1]
                summary = "; ".join(f"{name}: {type(err).__name__}({err})" for name, err in errors)
                raise RuntimeError(
                    f"OpenMeteo extraction failed for {len(errors)}/{len(locs)} locations: {summary}"
                ) from errors[0][1]

        if s_ts is not None and e_ts is not None and all_records:
            all_records = [r for r in all_records if s_ts <= pd.Timestamp(r["time"]) <= e_ts]

        df = self._reshape_output(all_records, format=format)

        if save_parquet:
            target_dir = Path(output_dir) if output_dir is not None else (self.output_dir or self.cache_dir)
            st_tag = s_ts.strftime("%Y%m%d") if s_ts is not None else "recent"
            en_tag = e_ts.strftime("%Y%m%d") if e_ts is not None else "forecast"
            out_file = target_dir / f"open_meteo_{st_tag}_{en_tag}.parquet"
            if isinstance(df.columns, pd.MultiIndex):
                flat_df = df.copy()
                flat_df.columns = ["_".join(str(c) for c in col).strip("_") for col in df.columns]
                atomic_write_parquet(flat_df.reset_index(), out_file, index=False)
            else:
                atomic_write_parquet(df.reset_index(), out_file, index=False)
            return out_file

        return df

    def query_forecast(
        self,
        lat: float,
        lon: float,
        forecast_days: int = 7,
        variables: Optional[Union[List[str], Sequence[str], str]] = None,
        model: Optional[str] = None,
        format: str = "wide",
    ) -> pd.DataFrame:
        """Extract rolling operational weather forecast (1 to 16 days ahead) for a coordinate."""
        vars_to_query = self._normalize_variables(variables) or [
            "temperature_2m",
            "relative_humidity_2m",
            "precipitation",
            "precipitation_probability",
            "wind_speed_10m",
            "wind_gusts_10m",
            "cloud_cover",
            "et0_fao_evapotranspiration",
            "weather_code",
        ]
        res = self.extract(
            lat=lat,
            lon=lon,
            forecast_days=min(max(int(forecast_days), 1), 16),
            past_days=0,
            variables=vars_to_query,
            model=model,
            format=format,
            save_parquet=False,
        )
        assert isinstance(res, pd.DataFrame)
        return res

    def query_soil(
        self,
        lat: float,
        lon: float,
        start_date: Optional[Union[str, date, datetime, pd.Timestamp]] = None,
        end_date: Optional[Union[str, date, datetime, pd.Timestamp]] = None,
        past_days: Optional[int] = None,
        forecast_days: Optional[int] = None,
        format: str = "wide",
    ) -> pd.DataFrame:
        """Extract vertical soil temperature and moisture profile (0-7cm and 7-28cm)."""
        soil_vars = [
            "soil_temperature_0_to_7cm",
            "soil_temperature_7_to_28cm",
            "soil_moisture_0_to_7cm",
            "soil_moisture_7_to_28cm",
            "et0_fao_evapotranspiration",
            "precipitation",
        ]
        res = self.extract(
            lat=lat,
            lon=lon,
            start_date=start_date,
            end_date=end_date,
            past_days=past_days,
            forecast_days=forecast_days,
            variables=soil_vars,
            format=format,
            save_parquet=False,
        )
        assert isinstance(res, pd.DataFrame)
        return res


__all__ = [
    "DEFAULT_OPENMETEO_VARS",
    "OPEN_METEO_MODELS",
    "OPENMETEO_LEXICON",
    "OPENMETEO_PARAMETERS",
    "OpenMeteo",
    "WMO_WEATHER_CODES",
    "decode_weather_code",
    "get_open_meteo_metadata",
    "list_open_meteo_parameters",
]
