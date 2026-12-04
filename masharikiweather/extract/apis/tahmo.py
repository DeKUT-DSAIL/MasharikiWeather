"""
TAHMO DataHub Weather Station Extraction Engine.

Downloads high-resolution ground station observations from the Trans-African
Hydro-Meteorological Observatory (TAHMO) DataHub (https://datahub.tahmo.org).

Key Design Principles:
1. Non-Destructive Storage: Multi-sensor observations (e.g. rh_S001402, rh_S001403)
   are never averaged or collapsed; each sensor stream is preserved in dedicated columns.
2. Quality Control: Observations with quality flag != 1 are converted to NaN for controlled feeds.
3. Spatiotemporal Subsetting: Automated station discovery and filtering by bounding box.
4. Output Persistence: Stored as standardized Apache Parquet files on local disk.
"""

from __future__ import annotations

import concurrent.futures
import gc
import json
import logging
import os
import re
import shutil
import ssl
import threading
import time
import uuid
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence, Set, Tuple, Union

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from requests.auth import HTTPBasicAuth

try:
    import orjson
except ImportError:
    orjson = None

from .base import (
    AFRICA_BBOX,
    BaseStationExtractor,
    SpatialBoundingBox,
    clamp_max_workers,
    parse_date_bounds,
    parse_utc_naive,
)
from .credentials import CredentialsError, CredentialsManager
from .registry import SourceRegistry, SourceSpec, register_source
from .resilience import (
    ExtractionEstimate,
    RateLimiter,
    _extract_retry_after_seconds,
    _is_non_retryable_exception,
    atomic_write_file,
    atomic_write_parquet,
    compute_parameter_hash,
    get_default_user_agent,
    stream_merge_parquet,
)
from .storage import MetadataCatalogWriter, PathResolver
from .units import CANONICAL_UNITS, convert_series_units, resolve_variable_spec

logger = logging.getLogger("MasharikiWeather.TAHMO")

API_BASE_URL = "https://datahub.tahmo.org"
MAX_REQUEST_DAYS = 365
DATASETS = ("controlled", "raw")
SENSOR_COL_PATTERN = re.compile(
    r"^(?P<variable>[a-zA-Z0-9_]+?)_(?P<sensor>(?:s\d+|\d+|sensor_?\d+))$",
    re.IGNORECASE,
)

# Bidirectional Cross-Source Harmonization Registry for TAHMO (33 Variables)
TAHMO_SHORT_TO_CANONICAL: Dict[str, str] = {
    # 33 primary short codes (aligned 1:1 with SourceRegistry.get("tahmo").variables)
    "ap": "surface_pressure",
    "cp": "convective_precipitation",
    "dw": "water_depth",
    "ec": "soil_electrical_conductivity",
    "ew": "water_electrical_conductivity",
    "ht": "relative_humidity_sensor_temperature",
    "lb": "logger_battery_voltage",
    "ld": "lightning_average_distance",
    "le": "lightning_strike_count",
    "lp": "logger_internal_pressure",
    "lt": "logger_internal_temperature",
    "mp": "soil_matric_potential",
    "pd": "precipitation_drop_count",
    "pr": "total_precipitation",
    "pt": "tipping_bucket_tip_count",
    "pw": "permittivity_pore_water",
    "rh": "relative_humidity",
    "rn": "precipitation_rate",
    "sd": "sunshine_duration",
    "sm": "soil_moisture",
    "sr": "surface_downwelling_shortwave_flux",
    "ra": "surface_downwelling_shortwave_flux",
    "tc": "canopy_temperature",
    "td": "2m_dewpoint_temperature",
    "te": "2m_temperature",
    "tp": "temperature_probe",
    "uv": "uv_index",
    "vp": "vapor_pressure",
    "wd": "wind_direction",
    "wg": "wind_speed_of_gust",
    "wl": "water_level",
    "wq": "water_volume_transport_in_river",
    "ws": "wind_speed",
    "wv": "water_velocity",
    # Backward compatibility and common aliases
    "temp": "2m_temperature",
    "temperature": "2m_temperature",
    "precip": "total_precipitation",
    "precipitation": "total_precipitation",
    "cumulative_precip": "convective_precipitation",
    "cumulative_precipitation": "convective_precipitation",
    "rad": "surface_downwelling_shortwave_flux",
    "solar_radiation": "surface_downwelling_shortwave_flux",
    "ghi": "surface_downwelling_shortwave_flux",
    "shortwave_radiation": "surface_downwelling_shortwave_flux",
    "surface_downwelling_shortwave_flux": "surface_downwelling_shortwave_flux",
    "ssrd": "surface_solar_radiation_downwards",
    "surface_solar_radiation_downwards": "surface_solar_radiation_downwards",
    "rain_rate": "precipitation_rate",
    "rainfall_rate": "precipitation_rate",
    "precip_rate": "precipitation_rate",
    "pres": "surface_pressure",
    "pressure": "surface_pressure",
    "dewpoint": "2m_dewpoint_temperature",
    "dew_point_temperature": "2m_dewpoint_temperature",
    "wind_from_direction": "wind_direction",
    "wind_gust": "wind_speed_of_gust",
    "gust": "wind_speed_of_gust",
    "lightning_distance": "lightning_average_distance",
    "lightning_events": "lightning_strike_count",
    "logger_battery": "logger_battery_voltage",
    "lb_logger": "logger_battery_voltage",
    "logger_pressure": "logger_internal_pressure",
    "lp_logger": "logger_internal_pressure",
    "logger_temperature": "logger_internal_temperature",
    "lt_logger": "logger_internal_temperature",
    "electrical_conductivity": "soil_electrical_conductivity",
    "pore_water_electrical_conductivity": "water_electrical_conductivity",
    "humidity_sensor_temperature": "relative_humidity_sensor_temperature",
    "matric_potential": "soil_matric_potential",
    "precipitation_tip_count": "tipping_bucket_tip_count",
    "precipitation_temperature": "temperature_probe",
    "water_discharge": "water_volume_transport_in_river",
    "volumetric_soil_moisture": "soil_moisture",
}

TAHMO_CANONICAL_TO_SHORT: Dict[str, str] = {
    # 33 canonical names and backward-compatible aliases to primary short codes
    "surface_pressure": "ap",
    "pres": "ap",
    "pressure": "ap",
    "convective_precipitation": "cp",
    "cumulative_precipitation": "cp",
    "cumulative_precip": "cp",
    "water_depth": "dw",
    "soil_electrical_conductivity": "ec",
    "electrical_conductivity": "ec",
    "water_electrical_conductivity": "ew",
    "pore_water_electrical_conductivity": "ew",
    "relative_humidity_sensor_temperature": "ht",
    "humidity_sensor_temperature": "ht",
    "logger_battery_voltage": "lb",
    "logger_battery": "lb",
    "battery_voltage": "lb",
    "lightning_average_distance": "ld",
    "lightning_distance": "ld",
    "lightning_strike_count": "le",
    "lightning_event_count": "le",
    "lightning_events": "le",
    "lightning_strikes": "le",
    "logger_internal_pressure": "lp",
    "logger_pressure": "lp",
    "logger_internal_temperature": "lt",
    "logger_temperature": "lt",
    "soil_matric_potential": "mp",
    "matric_potential": "mp",
    "precipitation_drop_count": "pd",
    "drop_count": "pd",
    "total_precipitation": "pr",
    "precipitation": "pr",
    "precip": "pr",
    "tipping_bucket_tip_count": "pt",
    "precipitation_tip_count": "pt",
    "tip_count": "pt",
    "permittivity_pore_water": "pw",
    "relative_humidity": "rh",
    "precipitation_rate": "rn",
    "rain_rate": "rn",
    "rainfall_rate": "rn",
    "precip_rate": "rn",
    "rainfall_amount": "rn",
    "sunshine_duration": "sd",
    "soil_moisture": "sm",
    "volumetric_soil_moisture": "sm",
    "vwc": "sm",
    "surface_downwelling_shortwave_flux": "sr",
    "surface_solar_radiation_downwards": "sr",
    "ssrd": "sr",
    "solar_radiation": "sr",
    "shortwave_radiation": "sr",
    "ghi": "sr",
    "rad": "sr",
    "canopy_temperature": "tc",
    "2m_dewpoint_temperature": "td",
    "dewpoint": "td",
    "dew_point_temperature": "td",
    "2m_temperature": "te",
    "temperature": "te",
    "temp": "te",
    "temperature_probe": "tp",
    "precipitation_temperature": "tp",
    "uv_index": "uv",
    "ultraviolet_radiation": "uv",
    "ultraviolet_index": "uv",
    "vapor_pressure": "vp",
    "vapour_pressure": "vp",
    "wind_direction": "wd",
    "wind_from_direction": "wd",
    "wind_speed_of_gust": "wg",
    "wind_gust": "wg",
    "gust": "wg",
    "water_level": "wl",
    "water_volume_transport_in_river": "wq",
    "water_discharge": "wq",
    "discharge": "wq",
    "wind_speed": "ws",
    "water_velocity": "wv",
}

# Standard parameters catalog inventory for TAHMO (33 Variables, aligned with registry.py & units.py)
DEFAULT_TAHMO_PARAMETERS: List[Dict[str, Any]] = [
    {
        "parameter": "surface_pressure",
        "canonical_name": "surface_pressure",
        "short_code": "ap",
        "standard_name": "surface_air_pressure",
        "units": "Pa",
        "physical_type": "PHYSICAL",
        "resampling_method": "mean",
        "description": "Atmospheric surface pressure.",
    },
    {
        "parameter": "convective_precipitation",
        "canonical_name": "convective_precipitation",
        "short_code": "cp",
        "standard_name": "convective_precipitation_amount",
        "units": "mm",
        "physical_type": "PRECIPITATION",
        "resampling_method": "sum",
        "description": "Cumulative or convective precipitation amount.",
    },
    {
        "parameter": "water_depth",
        "canonical_name": "water_depth",
        "short_code": "dw",
        "standard_name": "depth",
        "units": "m",
        "physical_type": "HYDROLOGICAL",
        "resampling_method": "mean",
        "description": "Depth of water column above sensor datum or channel bed.",
    },
    {
        "parameter": "soil_electrical_conductivity",
        "canonical_name": "soil_electrical_conductivity",
        "short_code": "ec",
        "standard_name": "soil_electrical_conductivity",
        "units": "mS cm**-1",
        "physical_type": "ELECTRICAL",
        "resampling_method": "mean",
        "description": "Bulk soil electrical conductivity.",
    },
    {
        "parameter": "water_electrical_conductivity",
        "canonical_name": "water_electrical_conductivity",
        "short_code": "ew",
        "standard_name": "sea_water_electrical_conductivity",
        "units": "mS cm**-1",
        "physical_type": "ELECTRICAL",
        "resampling_method": "mean",
        "description": "Aqueous electrical conductivity of surface or pore water.",
    },
    {
        "parameter": "relative_humidity_sensor_temperature",
        "canonical_name": "relative_humidity_sensor_temperature",
        "short_code": "ht",
        "standard_name": "temperature",
        "units": "degC",
        "physical_type": "DIAGNOSTIC",
        "resampling_method": "mean",
        "description": "Internal temperature of the relative humidity sensor element.",
    },
    {
        "parameter": "logger_battery_voltage",
        "canonical_name": "logger_battery_voltage",
        "short_code": "lb",
        "standard_name": "battery_voltage",
        "units": "V",
        "physical_type": "DIAGNOSTIC",
        "resampling_method": "mean",
        "description": "Data logger battery voltage or state of charge.",
    },
    {
        "parameter": "lightning_average_distance",
        "canonical_name": "lightning_average_distance",
        "short_code": "ld",
        "standard_name": "lightning_distance",
        "units": "km",
        "physical_type": "PHYSICAL",
        "resampling_method": "mean",
        "description": "Estimated average distance to detected lightning strike events.",
    },
    {
        "parameter": "lightning_strike_count",
        "canonical_name": "lightning_strike_count",
        "short_code": "le",
        "standard_name": "number_of_lightning_discharges",
        "units": "count",
        "physical_type": "DIAGNOSTIC",
        "resampling_method": "sum",
        "description": "Number of detected lightning strike events.",
    },
    {
        "parameter": "logger_internal_pressure",
        "canonical_name": "logger_internal_pressure",
        "short_code": "lp",
        "standard_name": "air_pressure",
        "units": "Pa",
        "physical_type": "DIAGNOSTIC",
        "resampling_method": "mean",
        "description": "Barometric pressure inside logger enclosure.",
    },
    {
        "parameter": "logger_internal_temperature",
        "canonical_name": "logger_internal_temperature",
        "short_code": "lt",
        "standard_name": "temperature",
        "units": "degC",
        "physical_type": "DIAGNOSTIC",
        "resampling_method": "mean",
        "description": "Internal temperature of data logger enclosure.",
    },
    {
        "parameter": "soil_matric_potential",
        "canonical_name": "soil_matric_potential",
        "short_code": "mp",
        "standard_name": "soil_water_potential",
        "units": "kPa",
        "physical_type": "HYDROLOGICAL",
        "resampling_method": "mean",
        "description": "Soil water matric potential or suction tension.",
    },
    {
        "parameter": "precipitation_drop_count",
        "canonical_name": "precipitation_drop_count",
        "short_code": "pd",
        "standard_name": "number_of_precipitation_drops",
        "units": "count",
        "physical_type": "PRECIPITATION",
        "resampling_method": "sum",
        "description": "Optical disdrometer raindrop count.",
    },
    {
        "parameter": "total_precipitation",
        "canonical_name": "total_precipitation",
        "short_code": "pr",
        "standard_name": "precipitation_amount",
        "units": "mm",
        "physical_type": "PRECIPITATION",
        "resampling_method": "sum",
        "description": "Cumulative liquid precipitation measured by tipping bucket or optical rain gauge.",
    },
    {
        "parameter": "tipping_bucket_tip_count",
        "canonical_name": "tipping_bucket_tip_count",
        "short_code": "pt",
        "standard_name": "number_of_rain_gauge_tips",
        "units": "count",
        "physical_type": "PRECIPITATION",
        "resampling_method": "sum",
        "description": "Number of tipping bucket rain gauge tips.",
    },
    {
        "parameter": "permittivity_pore_water",
        "canonical_name": "permittivity_pore_water",
        "short_code": "pw",
        "standard_name": "relative_permittivity",
        "units": "1",
        "physical_type": "ELECTRICAL",
        "resampling_method": "mean",
        "description": "Relative dielectric permittivity of soil pore water.",
    },
    {
        "parameter": "relative_humidity",
        "canonical_name": "relative_humidity",
        "short_code": "rh",
        "standard_name": "relative_humidity",
        "units": "%",
        "physical_type": "PHYSICAL",
        "resampling_method": "mean",
        "description": "Near-surface relative humidity measured at ~2m.",
    },
    {
        "parameter": "precipitation_rate",
        "canonical_name": "precipitation_rate",
        "short_code": "rn",
        "standard_name": "rainfall_rate",
        "units": "mm h-1",
        "physical_type": "PRECIPITATION",
        "resampling_method": "mean",
        "description": "Instantaneous or step-averaged liquid precipitation rate.",
    },
    {
        "parameter": "sunshine_duration",
        "canonical_name": "sunshine_duration",
        "short_code": "sd",
        "standard_name": "duration_of_sunshine",
        "units": "s",
        "physical_type": "RADIATION",
        "resampling_method": "sum",
        "description": "Duration of sunshine exceeding direct solar irradiance threshold.",
    },
    {
        "parameter": "soil_moisture",
        "canonical_name": "soil_moisture",
        "short_code": "sm",
        "standard_name": "volume_fraction_of_water_in_soil",
        "units": "m**3 m**-3",
        "physical_type": "HYDROLOGICAL",
        "resampling_method": "mean",
        "description": "Volumetric soil water content.",
    },
    {
        "parameter": "surface_downwelling_shortwave_flux",
        "canonical_name": "surface_downwelling_shortwave_flux",
        "short_code": "sr",
        "standard_name": "surface_downwelling_shortwave_flux_in_air",
        "units": "W m**-2",
        "physical_type": "RADIATION",
        "resampling_method": "mean",
        "description": "Instantaneous or step-mean downwelling shortwave solar irradiance.",
    },
    {
        "parameter": "canopy_temperature",
        "canonical_name": "canopy_temperature",
        "short_code": "tc",
        "standard_name": "surface_temperature",
        "units": "degC",
        "physical_type": "PHYSICAL",
        "resampling_method": "mean",
        "description": "Vegetation canopy or surface radiometric temperature.",
    },
    {
        "parameter": "2m_dewpoint_temperature",
        "canonical_name": "2m_dewpoint_temperature",
        "short_code": "td",
        "standard_name": "dew_point_temperature",
        "units": "degC",
        "physical_type": "PHYSICAL",
        "resampling_method": "mean",
        "description": "Near-surface dew point temperature at ~2m elevation.",
    },
    {
        "parameter": "2m_temperature",
        "canonical_name": "2m_temperature",
        "short_code": "te",
        "standard_name": "air_temperature",
        "units": "degC",
        "physical_type": "PHYSICAL",
        "resampling_method": "mean",
        "description": "Near-surface dry bulb air temperature at ~2m elevation.",
    },
    {
        "parameter": "temperature_probe",
        "canonical_name": "temperature_probe",
        "short_code": "tp",
        "standard_name": "temperature",
        "units": "degC",
        "physical_type": "PHYSICAL",
        "resampling_method": "mean",
        "description": "Auxiliary contact-probe temperature measurement.",
    },
    {
        "parameter": "uv_index",
        "canonical_name": "uv_index",
        "short_code": "uv",
        "standard_name": "ultraviolet_index",
        "units": "1",
        "physical_type": "RADIATION",
        "resampling_method": "mean",
        "description": "Solar ultraviolet radiation index.",
    },
    {
        "parameter": "vapor_pressure",
        "canonical_name": "vapor_pressure",
        "short_code": "vp",
        "standard_name": "water_vapor_partial_pressure_in_air",
        "units": "Pa",
        "physical_type": "PHYSICAL",
        "resampling_method": "mean",
        "description": "Atmospheric water vapor partial pressure.",
    },
    {
        "parameter": "wind_direction",
        "canonical_name": "wind_direction",
        "short_code": "wd",
        "standard_name": "wind_from_direction",
        "units": "degrees",
        "physical_type": "PHYSICAL",
        "resampling_method": "mean",
        "description": "Direction from which the wind is blowing (0-360 degrees).",
    },
    {
        "parameter": "wind_speed_of_gust",
        "canonical_name": "wind_speed_of_gust",
        "short_code": "wg",
        "standard_name": "wind_speed_of_gust",
        "units": "m s**-1",
        "physical_type": "PHYSICAL",
        "resampling_method": "max",
        "description": "Peak instantaneous horizontal wind gust speed.",
    },
    {
        "parameter": "water_level",
        "canonical_name": "water_level",
        "short_code": "wl",
        "standard_name": "water_surface_height_above_reference_datum",
        "units": "m",
        "physical_type": "HYDROLOGICAL",
        "resampling_method": "mean",
        "description": "Surface water level or water table elevation.",
    },
    {
        "parameter": "water_volume_transport_in_river",
        "canonical_name": "water_volume_transport_in_river",
        "short_code": "wq",
        "standard_name": "water_volume_transport_in_river_channel",
        "units": "m**3 s**-1",
        "physical_type": "HYDROLOGICAL",
        "resampling_method": "mean",
        "description": "Volumetric stream or river water discharge.",
    },
    {
        "parameter": "wind_speed",
        "canonical_name": "wind_speed",
        "short_code": "ws",
        "standard_name": "wind_speed",
        "units": "m s**-1",
        "physical_type": "PHYSICAL",
        "resampling_method": "mean",
        "description": "Horizontal scalar wind speed at ~2m mast.",
    },
    {
        "parameter": "water_velocity",
        "canonical_name": "water_velocity",
        "short_code": "wv",
        "standard_name": "water_velocity",
        "units": "m s**-1",
        "physical_type": "HYDROLOGICAL",
        "resampling_method": "mean",
        "description": "Surface or channel water flow velocity.",
    },
]

_KNOWN_TAHMO_NAMES: Set[str] = {
    *{k.lower() for k in TAHMO_SHORT_TO_CANONICAL},
    *{k.lower() for k in TAHMO_CANONICAL_TO_SHORT},
    *{k.lower() for k in CANONICAL_UNITS},
}


def _resolve_tahmo_output_dir(
    output_dir: Optional[Union[str, Path]],
    dataset: str,
) -> Tuple[Path, Path]:
    """
    Resolve ``(base_output_dir, tiered_output_dir)`` for TAHMO extractions so
    ``controlled`` and ``raw`` feeds reside in isolated tier subdirectories.

    Mathematical docstring:
    Input: Optional ``output_dir`` path and normalized ``dataset`` in ``('controlled', 'raw')``.
    Output: Tuple ``(base_dir, target_dir)`` where ``target_dir`` ends with
            ``'controlled'`` or ``'raw'`` without duplicating the tier suffix.
    """
    base_dir = Path(output_dir) if output_dir is not None else PathResolver().obs_dir("tahmo")
    tail = base_dir.name.lower()
    if tail == dataset:
        return base_dir.parent, base_dir
    if tail in DATASETS:
        raise ValueError(
            f"output_dir tail '{base_dir.name}' conflicts with dataset='{dataset}'. "
            f"Pass the parent directory or a matching '{dataset}' subdirectory."
        )
    return base_dir, base_dir / dataset


def _split_sensor_column(col_name: str) -> Tuple[str, Optional[str]]:
    """
    Split a column name into ``(variable_name, sensor_id)`` without corrupting
    multi-word variable names such as ``uv_index`` or ``2m_temperature``.

    Mathematical docstring:
    Input: Column label string ``col_name``.
    Output: ``(var_name, sensor_id)`` where ``sensor_id`` is ``None`` when no
            sensor suffix is present.
    """
    raw = str(col_name).strip()
    if raw.lower() in _KNOWN_TAHMO_NAMES:
        return raw, None
    match = SENSOR_COL_PATTERN.match(raw)
    if match:
        return match.group("variable"), match.group("sensor")
    return raw, None


def canonicalize_tahmo_variable(var: str) -> str:
    """
    Map raw TAHMO short code, alias, or sensor-qualified column to its canonical name.

    Mathematical docstring:
    Input: Variable identifier string ``var``.
    Output: Canonical descriptive name string resolved against TAHMO registry and ``units.py``.
    """
    raw = str(var).strip()
    if raw in TAHMO_SHORT_TO_CANONICAL:
        return TAHMO_SHORT_TO_CANONICAL[raw]
    low = raw.lower()
    if low in TAHMO_SHORT_TO_CANONICAL:
        return TAHMO_SHORT_TO_CANONICAL[low]
    base, sensor = _split_sensor_column(raw)
    if sensor is not None:
        canon_base = canonicalize_tahmo_variable(base)
        return f"{canon_base}_{sensor}"
    try:
        spec = SourceRegistry.resolve_variable("tahmo", raw)
        return spec.canonical_name
    except Exception:
        return raw


def tahmo_canonical_to_short(var: str) -> str:
    """
    Map canonical descriptive name or alias to its primary 2-letter TAHMO short code.

    Mathematical docstring:
    Input: Variable identifier string ``var``.
    Output: TAHMO short code string (e.g., ``"te"``, ``"ap"``, ``"uv"``).
    """
    raw = str(var).strip()
    if raw in TAHMO_CANONICAL_TO_SHORT:
        return TAHMO_CANONICAL_TO_SHORT[raw]
    low = raw.lower()
    if low in TAHMO_CANONICAL_TO_SHORT:
        return TAHMO_CANONICAL_TO_SHORT[low]
    if low in TAHMO_SHORT_TO_CANONICAL and len(low) == 2:
        return low
    try:
        spec = SourceRegistry.resolve_variable("tahmo", raw)
        if spec.canonical_name in TAHMO_CANONICAL_TO_SHORT:
            return TAHMO_CANONICAL_TO_SHORT[spec.canonical_name]
    except Exception:
        pass
    return raw


def _to_utc_naive_series(series: pd.Series) -> pd.Series:
    """
    Parse a Series of timestamps (including mixed ISO8601 offsets and fractional
    seconds under pandas 3.0) into tz-naive UTC datetime64 values.

    Mathematical docstring:
    Input: Series of length N containing timestamps in arbitrary UTC offsets.
    Output: Series of length N with tz-naive UTC timestamps t_utc = t - Delta_tz.
    """
    try:
        parsed = pd.to_datetime(series, utc=True, format="mixed")
    except TypeError:
        parsed = pd.to_datetime(series, utc=True)
    return parsed.dt.tz_convert("UTC").dt.tz_localize(None)


def _get_tahmo_aggregation(var_name: str, *, integrate_radiation: bool = False) -> str:
    """
    Resolve the physically conservative aggregation operator for a TAHMO variable
    or sensor-qualified column name.

    Mathematical docstring:
    Input: Variable name or '<var>_<sensor>' label; integrate_radiation flag.
    Output: Aggregation operator in {'sum', 'max', 'min', 'mean', 'last', 'static'}.
            Returns 'sum' for integrated radiation ('sr' with integrate_radiation=True),
            'max' for wind gust ('wg'), 'sum' for extensive accumulations/counts
            ('pr', 'cp', 'pd', 'pt', 'le', 'sd'), and 'mean' for intensive state/rate variables.
    """
    base_var, _ = _split_sensor_column(str(var_name))
    if base_var.lower().endswith("_quality_flag"):
        return "last"
    short_code = tahmo_canonical_to_short(base_var)
    if integrate_radiation and short_code in ("sr", "ra"):
        return "sum"
    try:
        return SourceRegistry.resolve_variable("tahmo", base_var).aggregation
    except Exception:
        try:
            return SourceRegistry.resolve_variable("tahmo", short_code).aggregation
        except Exception:
            spec = resolve_variable_spec(base_var)
            if spec is not None:
                return spec.aggregation
            return "mean"


def _apply_physical_agg(grouped: Any, agg: str) -> pd.Series:
    """Apply a physically conservative aggregation operator to a pandas SeriesGroupBy."""
    if agg == "sum":
        return grouped.sum(min_count=1)
    if agg == "max":
        return grouped.max()
    if agg == "min":
        return grouped.min()
    if agg == "last":
        return grouped.last()
    return grouped.mean()


def _physical_groupby_aggregate(
    df: pd.DataFrame,
    group_cols: Sequence[str],
    value_cols: Sequence[str],
    *,
    integrate_radiation: bool = False,
) -> pd.DataFrame:
    """
    Deduplicate rows sharing identical ``group_cols`` keys using physically
    conservative per-variable aggregation operators (``sum(min_count=1)``,
    ``max``, ``min``, ``last``, or ``mean``).

    Mathematical docstring:
    Input: DataFrame of shape ``(N_rows, |group_cols| + |value_cols|)``.
    Output: Deduplicated DataFrame of shape ``(N_unique_keys, |group_cols| + |value_cols|)``
            with float32 value columns and no duplicate key tuples.
    """
    keys = list(group_cols)
    if df.empty or not value_cols:
        return df.drop_duplicates(subset=keys, keep="last").reset_index(drop=True)
    if not df.duplicated(subset=keys).any():
        return df

    gb = df.groupby(keys, sort=True, dropna=False)
    agg_cols: Dict[str, pd.Series] = {}
    for vc in value_cols:
        agg_op = _get_tahmo_aggregation(str(vc), integrate_radiation=integrate_radiation)
        agg_cols[vc] = _apply_physical_agg(gb[vc], agg_op).astype(np.float32)
    return pd.DataFrame(agg_cols).reset_index()


def _build_tahmo_source_spec() -> SourceSpec:
    """Resolve the built-in TAHMO SourceSpec from SourceRegistry."""
    SourceRegistry._ensure_builtins()
    if SourceRegistry.has("tahmo"):
        return SourceRegistry.get("tahmo")
    try:
        from .registry import _build_tahmo_variables

        fallback_vars = _build_tahmo_variables()
    except Exception:
        from .units import VariableSpec

        fallback_vars = {
            p["canonical_name"]: VariableSpec(
                canonical_name=p["canonical_name"],
                canonical_unit=p["units"],
                aggregation=p["resampling_method"],
                aliases=(p["short_code"],),
                description=p["description"],
                cf_standard_name=p["standard_name"],
                physical_type=p["physical_type"],
            )
            for p in DEFAULT_TAHMO_PARAMETERS
        }
    return SourceSpec(
        name="tahmo",
        modality="station",
        extractor_cls="masharikiweather.extract.apis.tahmo:TAHMOExtractor",
        variables=fallback_vars,
        aliases=("tahmo_station", "tahmo_stations", "tahmo_station_observations"),
        native_resolution="5min",
        default_partition_cadence="monthly",
        partition_start_date="2014-01-01",
        credential_service="tahmo",
        concurrency_key="tahmo_api",
        max_concurrency=2,
        max_workers_cap=16,
        storage_format="parquet",
        storage_subpath="obs/tahmo",
        dagster_asset_key=("obs", "tahmo"),
        supports_late_telemetry=True,
        telemetry_lag_days=14,
        description="Trans-African Hydro-Meteorological Observatory (TAHMO) ground stations.",
    )


TAHMO_SPEC: SourceSpec = _build_tahmo_source_spec()


@register_source(TAHMO_SPEC)
class TAHMOExtractor(BaseStationExtractor):
    """
    Client and extraction engine for TAHMO ground station observations.
    """

    extractor_name: str = "tahmo"
    network_name: str = "tahmo"

    def __init__(
        self,
        output_dir: Optional[Union[str, Path]] = None,
        api_key: Optional[str] = None,
        api_secret: Optional[str] = None,
        env_file: Optional[Union[str, Path]] = None,
        dataset: str = "controlled",
        request_delay: float = 0.1,
        retry_delay: float = 120.0,
        transient_retry_delay: float = 5.0,
        retries: int = 3,
        verify_ssl: bool = True,
        ca_bundle: Optional[Union[str, Path]] = None,
        max_workers: Optional[int] = 4,
        harmonize: bool = True,
        include_quality_flags: bool = False,
    ) -> None:
        """
        Initialize TAHMO ground station extraction engine with authentication and output cache.

        Parameters
        ----------
        output_dir : Optional[Union[str, Path]], default None
            Base or tier-qualified directory path where extracted station observations
            and metadata will be saved. Defaults to ``PathResolver().obs_dir("tahmo")``,
            and automatically scopes writes into ``{output_dir}/{dataset}`` unless the
            supplied path already ends with ``controlled`` or ``raw``.
        api_key : Optional[str]
            TAHMO DataHub API key.
        api_secret : Optional[str]
            TAHMO DataHub API secret.
        env_file : Optional[Union[str, Path]]
            Optional path to custom .env file for BYOK credential resolution.
        dataset : str, default "controlled"
            Dataset tier ("controlled" or "raw").
        request_delay : float, default 0.1
            Inter-request pacing delay in seconds between HTTP queries.
        retry_delay : float, default 120.0
            Fallback delay in seconds to wait before retrying HTTP 429 rate limits.
            Can also be set via the TAHMO_RETRY_DELAY environment variable.
        transient_retry_delay : float, default 5.0
            Initial exponential backoff delay in seconds for transient 5xx/network errors.
        retries : int, default 3
            Maximum number of attempts for transient HTTP requests. Can also be set
            via the TAHMO_RETRIES environment variable.
        verify_ssl : bool, default True
            Whether to enforce SSL/TLS certificate verification. Can also be overridden
            via the TAHMO_VERIFY_SSL environment variable ('false', '0', 'no').
        ca_bundle : Optional[Union[str, Path]], default None
            Optional path to a custom CA certificate bundle for TLS verification.
            Can also be set via the TAHMO_CA_BUNDLE environment variable.
        max_workers : Optional[int], default 4
            Maximum number of concurrent worker threads for batch extraction.
        harmonize : bool, default True
            Whether to convert raw TAHMO units (e.g., hPa -> Pa) to canonical units
            via ``units.py`` on ingestion.
        include_quality_flags : bool, default False
            Whether to retain per-observation quality flags in companion
            ``<variable>_quality_flag`` columns when returned by the TAHMO API.
        """
        norm_dataset = str(dataset).strip().lower()
        if norm_dataset not in DATASETS:
            raise ValueError(f"dataset must be one of {DATASETS}, received: {dataset}")
        self.dataset = norm_dataset
        self.base_output_dir, self.output_dir = _resolve_tahmo_output_dir(output_dir, self.dataset)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.credentials = CredentialsManager.get_tahmo_credentials(
            api_key=api_key, api_secret=api_secret, env_file=env_file
        )
        self.api_key = self.credentials["api_key"]
        self.api_secret = self.credentials["api_secret"]
        self.env_file = env_file
        self.auth = HTTPBasicAuth(self.credentials["api_key"], self.credentials["api_secret"])
        self.request_delay = max(0.0, float(request_delay))
        self.harmonize = bool(harmonize)
        self.include_quality_flags = bool(include_quality_flags)

        env_retry_delay = os.getenv("TAHMO_RETRY_DELAY", "").strip()
        if env_retry_delay:
            try:
                self.retry_delay = max(0.0, float(env_retry_delay))
            except ValueError:
                self.retry_delay = max(0.0, float(retry_delay))
        else:
            self.retry_delay = max(0.0, float(retry_delay))

        env_transient_delay = os.getenv("TAHMO_TRANSIENT_RETRY_DELAY", "").strip()
        if env_transient_delay:
            try:
                self.transient_retry_delay = max(0.0, float(env_transient_delay))
            except ValueError:
                self.transient_retry_delay = max(0.0, float(transient_retry_delay))
        else:
            self.transient_retry_delay = max(0.0, float(transient_retry_delay))

        env_retries = os.getenv("TAHMO_RETRIES", "").strip()
        if env_retries:
            try:
                self.retries = max(1, int(env_retries))
            except ValueError:
                self.retries = max(1, int(retries))
        else:
            self.retries = max(1, int(retries))

        env_verify = os.getenv("TAHMO_VERIFY_SSL", "").strip().lower()
        if env_verify in ("0", "false", "no"):
            self.verify_ssl = False
        elif env_verify in ("1", "true", "yes"):
            self.verify_ssl = True
        else:
            self.verify_ssl = bool(verify_ssl)

        raw_ca = ca_bundle if ca_bundle is not None else os.getenv("TAHMO_CA_BUNDLE", "").strip()
        if raw_ca:
            ca_path = Path(raw_ca).expanduser()
            self.ca_bundle: Optional[str] = str(ca_path)
            self._ssl_verify: Union[bool, str] = str(ca_path)
        else:
            self.ca_bundle = None
            self._ssl_verify = self.verify_ssl
            if not self.verify_ssl:
                logger.warning(
                    "SSL certificate verification is disabled for TAHMO DataHub; "
                    "prefer supplying ca_bundle instead."
                )

        self.max_workers = clamp_max_workers(max_workers, default=4, source="tahmo")
        self._local = threading.local()
        self._sessions_lock = threading.Lock()
        self._sessions: List[requests.Session] = []
        self._rate_limiter: Optional[RateLimiter] = (
            self.create_rate_limiter(
                requests_per_second=1.0 / self.request_delay,
                burst=max(1, self.max_workers or 1),
            )
            if self.request_delay > 0
            else None
        )
        self.failed_stations: Dict[str, str] = {}

    def _get_thread_session(self) -> requests.Session:
        """Get or create thread-local requests.Session to guarantee thread safety across concurrent workers."""
        if not hasattr(self._local, "session"):
            session = requests.Session()
            session.auth = self.auth
            session.headers.update({"User-Agent": get_default_user_agent()})
            adapter = HTTPAdapter(
                pool_connections=8,
                pool_maxsize=8,
                max_retries=False,
            )
            session.mount("https://", adapter)
            session.mount("http://", adapter)
            self._local.session = session
            with self._sessions_lock:
                self._sessions.append(session)
        return self._local.session

    def close(self) -> None:
        """Close all tracked thread-local HTTP session connection pools."""
        with self._sessions_lock:
            sessions = list(self._sessions)
            self._sessions.clear()
        closed_ids = {id(session) for session in sessions}
        for session in sessions:
            try:
                session.close()
            except Exception:
                pass
        if hasattr(self._local, "session") and id(self._local.session) in closed_ids:
            try:
                delattr(self._local, "session")
            except Exception:
                pass

    def __enter__(self) -> TAHMOExtractor:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> Literal[False]:
        self.close()
        return False

    def _request(
        self,
        endpoint: str,
        params: Optional[Dict[str, Any]] = None,
        retries: Optional[int] = None,
        rate_limiter: Optional[RateLimiter] = None,
    ) -> Dict[str, Any]:
        """
        Execute authenticated HTTP GET request with single-layer retries, RateLimiter pacing,
        UTC Retry-After parsing, InfluxDB error detection, and fail-fast on SSL/auth/4xx errors.
        """
        url = f"{API_BASE_URL.rstrip('/')}/{endpoint.lstrip('/')}"
        session = self._get_thread_session()
        max_attempts = max(1, int(retries if retries is not None else self.retries))
        active_limiter = rate_limiter if rate_limiter is not None else self._rate_limiter

        for attempt in range(1, max_attempts + 1):
            try:
                if active_limiter is not None:
                    active_limiter.acquire()
                resp = session.get(url, params=params, timeout=60, verify=self._ssl_verify)
                status_code = getattr(resp, "status_code", 200)
                if status_code == 200:
                    if orjson is not None and isinstance(resp.content, (bytes, bytearray, str)):
                        payload = orjson.loads(resp.content)
                    else:
                        payload = resp.json()
                    if isinstance(payload, dict):
                        if payload.get("error"):
                            raise RuntimeError(f"TAHMO API returned error payload: {payload['error']}")
                        for res in payload.get("results", []):
                            if isinstance(res, dict) and res.get("error"):
                                raise RuntimeError(f"TAHMO InfluxDB reported series error: {res['error']}")
                    return payload
                if status_code in (401, 403):
                    raise CredentialsError(
                        "TAHMO DataHub", f"Authentication failed (HTTP {status_code})"
                    )
                if status_code == 429:
                    http_err = requests.HTTPError(f"HTTP 429 for {url}", response=resp)
                    parsed_ra = _extract_retry_after_seconds(http_err)
                    sleep_time = parsed_ra if parsed_ra is not None else self.retry_delay
                    logger.warning(
                        "TAHMO rate limit (HTTP 429). Waiting %.1f s before retry (attempt %d/%d)",
                        sleep_time,
                        attempt,
                        max_attempts,
                    )
                    if attempt < max_attempts:
                        time.sleep(sleep_time)
                        continue
                    resp.raise_for_status()
                    raise http_err
                if isinstance(status_code, int) and 400 <= status_code < 500:
                    http_err = requests.HTTPError(f"HTTP {status_code} for {url}", response=resp)
                    resp.raise_for_status()
                    raise http_err

                logger.warning(
                    "TAHMO request %s failed with HTTP %d (attempt %d/%d)",
                    url,
                    status_code,
                    attempt,
                    max_attempts,
                )
                if attempt == max_attempts:
                    resp.raise_for_status()
                    raise requests.HTTPError(f"HTTP {status_code} for {url}", response=resp)
            except (CredentialsError, KeyboardInterrupt, requests.exceptions.SSLError, ssl.SSLError):
                raise
            except Exception as e:
                if _is_non_retryable_exception(e) or attempt == max_attempts:
                    raise
                logger.warning(
                    "Network retry on %s: %s (attempt %d/%d)",
                    url,
                    e,
                    attempt,
                    max_attempts,
                )

            if attempt < max_attempts:
                transient_sleep = min(
                    self.retry_delay,
                    self.transient_retry_delay * (3 ** (attempt - 1)),
                )
                logger.info(
                    "Waiting %.1f s before transient retry attempt %d/%d on %s",
                    transient_sleep,
                    attempt + 1,
                    max_attempts,
                    url,
                )
                time.sleep(transient_sleep)
        raise RuntimeError(f"Failed to fetch {url} after {max_attempts} attempts.")

    def get_stations(
        self,
        bbox: Optional[Union[SpatialBoundingBox, Sequence[float], Dict[str, float], str]] = None,
    ) -> pd.DataFrame:
        """
        Retrieve list of available weather stations, optionally filtered by spatial bounding box.

        Mathematical docstring:
        Output table shape: (N_stations, C_metadata)
        where columns include [
            'station_code', 'name', 'lat', 'lon', 'elevation', 'country',
            'status', 'start_date'
        ]. Unknown ``country`` defaults to ``None`` and unknown ``elevation`` to ``NaN``.
        """
        parsed_bbox = self.parse_bbox(bbox) if bbox is not None else None
        raw = self._request("services/assets/v2/stations", params={"sort": "code"})
        stations_list = raw.get("data", raw) if isinstance(raw, dict) else raw
        rows: List[Dict[str, Any]] = []
        for s in stations_list:
            if not isinstance(s, dict):
                continue
            loc = s.get("location") or {}
            lat = loc.get("latitude")
            lon = loc.get("longitude")
            elev = loc.get("elevation")
            if elev is None:
                elev = loc.get("elevationmsl")

            if lat is None or lon is None:
                continue

            lat_f = float(lat)
            lon_f = float(lon)

            if parsed_bbox is not None and not parsed_bbox.contains(lat_f, lon_f):
                continue

            country_code = loc.get("countrycode") or s.get("countrycode") or s.get("country")
            clean_country = (
                str(country_code).strip().upper()
                if country_code is not None and str(country_code).strip()
                else None
            )

            start_raw = (
                s.get("installationdate")
                or s.get("installation_date")
                or s.get("created")
                or s.get("since_date")
                or s.get("start_date")
                or loc.get("installationdate")
            )
            name_val = loc.get("name") or s.get("name") or loc.get("city") or s.get("label") or s.get("code")

            if start_raw:
                try:
                    start_dt = parse_utc_naive(start_raw)
                except Exception:
                    start_dt = pd.Timestamp("2014-01-01")
            else:
                start_dt = pd.Timestamp("2014-01-01")

            elev_f = np.nan
            if elev is not None and not pd.isna(elev):
                try:
                    elev_f = float(elev)
                except (TypeError, ValueError):
                    elev_f = np.nan

            rows.append({
                "station_code": s.get("code"),
                "name": name_val,
                "lat": lat_f,
                "lon": lon_f,
                "elevation": elev_f,
                "country": clean_country,
                "status": s.get("status"),
                "start_date": start_dt,
            })

        df = pd.DataFrame(
            rows,
            columns=[
                "station_code",
                "name",
                "lat",
                "lon",
                "elevation",
                "country",
                "status",
                "start_date",
            ],
        )
        return df.sort_values(by="station_code").reset_index(drop=True)

    def _parse_measurements_fast(
        self,
        payload: Dict[str, Any],
        variables: Optional[Sequence[str]] = None,
        *,
        include_quality_flags: Optional[bool] = None,
    ) -> pd.DataFrame:
        """
        Vectorized parser converting raw TAHMO InfluxDB JSON into a non-destructive flat DataFrame.

        Raises ``RuntimeError`` when the payload or any InfluxDB result series contains
        an ``"error"`` field so upstream failures are never silently cached as empty.

        Mathematical docstring:
        Input:
            payload: Dict[str, Any] containing InfluxDB measurement series of shape (N_raw_obs, C_fields)
                where C_fields includes ['time', 'variable', 'sensor', 'value', 'quality'].
            variables: Optional sequence of C_req requested canonical or short parameter codes.
            include_quality_flags: Optional override to emit companion ``<var>_quality_flag`` rows.
        Output:
            flat_df: pd.DataFrame of shape (N_valid_obs, 3) with columns ['time', 'col', 'value']
                where 'col' is formatted as '<variable>_<sensor>' or '<variable>' (and
                '<variable>_quality_flag[_<sensor>]' when quality flags are retained).
        """
        if not isinstance(payload, dict):
            raise ValueError(f"Invalid TAHMO measurements payload type: {type(payload).__name__}")
        if payload.get("error"):
            raise RuntimeError(f"TAHMO API returned error payload: {payload['error']}")
        if "results" not in payload:
            return pd.DataFrame(columns=["time", "col", "value"])

        effective_qf = (
            self.include_quality_flags
            if include_quality_flags is None
            else bool(include_quality_flags)
        )

        filter_codes: Optional[Set[str]] = None
        if variables:
            filter_codes = set()
            for v in variables:
                v_str = str(v).strip()
                if v_str:
                    filter_codes.add(v_str)
                    filter_codes.add(tahmo_canonical_to_short(v_str))

        frames: List[pd.DataFrame] = []
        for res in payload.get("results", []):
            if not isinstance(res, dict):
                continue
            if res.get("error"):
                raise RuntimeError(f"TAHMO InfluxDB reported series error: {res['error']}")
            for s in res.get("series", []):
                cols = s.get("columns", [])
                vals = s.get("values", [])
                if not cols or not vals:
                    continue

                raw_df = pd.DataFrame(vals, columns=cols)
                if "time" not in raw_df.columns or "value" not in raw_df.columns or "variable" not in raw_df.columns:
                    continue

                if filter_codes is not None:
                    raw_df = raw_df[raw_df["variable"].isin(filter_codes)]
                if raw_df.empty:
                    continue

                has_quality_col = "quality" in raw_df.columns
                raw_quality = (
                    pd.to_numeric(raw_df["quality"], errors="coerce").astype(np.float32)
                    if (effective_qf and has_quality_col)
                    else None
                )

                # Quality control filter: non-quality 1 values set to NaN
                if self.dataset == "controlled" and has_quality_col:
                    raw_df.loc[raw_df["quality"] != 1, "value"] = np.nan

                # Coerce values safely to numeric float32
                raw_df["value"] = pd.to_numeric(raw_df["value"], errors="coerce").astype(np.float32)

                # Defensive sensor column naming (never create 'pr_None' or 'pr_nan')
                has_sensor = None
                if "sensor" in raw_df.columns:
                    has_sensor = (
                        raw_df["sensor"].notna()
                        & (raw_df["sensor"].astype(str).str.strip() != "")
                        & (raw_df["sensor"].astype(str) != "None")
                        & (raw_df["sensor"].astype(str) != "nan")
                    )
                    raw_df["col"] = np.where(
                        has_sensor,
                        raw_df["variable"].astype(str) + "_" + raw_df["sensor"].astype(str),
                        raw_df["variable"].astype(str),
                    )
                else:
                    raw_df["col"] = raw_df["variable"].astype(str)

                frames.append(raw_df[["time", "col", "value"]])
                if raw_quality is not None:
                    if has_sensor is not None:
                        qf_col = np.where(
                            has_sensor,
                            raw_df["variable"].astype(str) + "_quality_flag_" + raw_df["sensor"].astype(str),
                            raw_df["variable"].astype(str) + "_quality_flag",
                        )
                    else:
                        qf_col = raw_df["variable"].astype(str) + "_quality_flag"
                    frames.append(
                        pd.DataFrame(
                            {
                                "time": raw_df["time"].values,
                                "col": qf_col,
                                "value": raw_quality.to_numpy(dtype=np.float32, copy=False),
                            }
                        )
                    )

        if not frames:
            return pd.DataFrame(columns=["time", "col", "value"])

        return pd.concat(frames, ignore_index=True)

    @staticmethod
    def _infer_step_seconds(index: pd.DatetimeIndex, default: float = 300.0) -> float:
        """Infer positive temporal cadence in seconds from a DatetimeIndex."""
        if len(index) < 2:
            return default
        sorted_idx = index.sort_values().unique()
        if len(sorted_idx) < 2:
            return default
        diffs = (sorted_idx[1:] - sorted_idx[:-1]).total_seconds()
        pos = diffs[diffs > 0]
        if len(pos) == 0:
            return default
        return float(np.median(pos))

    @classmethod
    def _harmonize_station_units(
        cls,
        df: pd.DataFrame,
        *,
        integrate_radiation: bool = False,
        step_seconds: Optional[float] = None,
    ) -> pd.DataFrame:
        """
        Convert raw TAHMO station columns to canonical units via ``units.py``.

        Converts ``ap`` (surface_pressure), ``lp`` / ``lp_logger`` (logger_internal_pressure),
        and ``vp`` (vapor_pressure) from ``kPa`` to ``Pa``, converts dimensionless
        ``rh`` (relative_humidity in ``[0, 1]``) to ``%``, and normalizes
        ``sr`` / ``ra`` (``W m-2``) either as intensive ``surface_downwelling_shortwave_flux``
        (``W m**-2``, ``mean``) or integrated ``surface_solar_radiation_downwards``
        (``J m**-2``, ``sum``) when ``integrate_radiation=True``.

        Mathematical docstring:
        Input: DataFrame of shape ``(T_timestamps, C_sensors)``.
        Output: Unit-harmonized DataFrame of shape ``(T_timestamps, C_sensors)``.
        """
        if df.empty:
            return df

        out = df.copy()
        dt_sec: Optional[float] = step_seconds
        for col in list(out.columns):
            base_var, _ = _split_sensor_column(str(col))
            base_low = base_var.lower()
            short_code = tahmo_canonical_to_short(base_low)

            if short_code in ("ap", "lp", "vp") or base_low == "lp_logger":
                if base_low == "lp_logger":
                    canon_name = "logger_internal_pressure"
                else:
                    try:
                        spec = SourceRegistry.resolve_variable("tahmo", short_code)
                        canon_name = spec.canonical_name
                    except Exception:
                        canon_name = canonicalize_tahmo_variable(short_code)
                converted = convert_series_units(out[col], canon_name, source_unit="kPa")
                out[col] = pd.to_numeric(converted, errors="coerce").astype(np.float32)
                out[col].attrs = dict(converted.attrs)
            elif short_code == "rh":
                converted = convert_series_units(out[col], "relative_humidity", source_unit="1")
                out[col] = pd.to_numeric(converted, errors="coerce").astype(np.float32)
                out[col].attrs = dict(converted.attrs)
            elif short_code in ("sr", "ra"):
                if integrate_radiation:
                    if dt_sec is None and isinstance(out.index, pd.DatetimeIndex):
                        dt_sec = cls._infer_step_seconds(out.index, default=300.0)
                    converted = convert_series_units(
                        out[col],
                        "surface_solar_radiation_downwards",
                        source_unit="W m-2",
                        step_seconds=dt_sec or 300.0,
                    )
                else:
                    converted = convert_series_units(
                        out[col],
                        "surface_downwelling_shortwave_flux",
                        source_unit="W m-2",
                    )
                out[col] = pd.to_numeric(converted, errors="coerce").astype(np.float32)
                out[col].attrs = dict(converted.attrs)

        return out

    def _extract_station(
        self,
        station_code: str,
        start_date: Union[str, date, datetime, pd.Timestamp],
        end_date: Union[str, date, datetime, pd.Timestamp],
        variables: Optional[Union[str, Sequence[str]]] = None,
        *,
        harmonize: Optional[bool] = None,
        integrate_radiation: bool = False,
        include_quality_flags: Optional[bool] = None,
        rate_limiter: Optional[RateLimiter] = None,
    ) -> pd.DataFrame:
        """
        Download measurements for a single station with non-destructive sensor preservation.

        Mathematical docstring:
        Input: Temporal bounds [start_date, end_date] parsed as inclusive UTC-naive timestamps.
        Output table shape: (T_timestamps, C_sensors)
        where index is tz-naive UTC DatetimeIndex named 'time' and column headers
        are '<variable>_<sensor_id>' or '<variable>'.
        """
        s_date, e_date = parse_date_bounds(start_date, end_date, inclusive_date_only=True)
        if s_date > e_date:
            raise ValueError(f"start_date ({s_date}) must not exceed end_date ({e_date})")

        endpoint = f"services/measurements/v2/stations/{station_code}/measurements/{self.dataset}"
        flat_frames: List[pd.DataFrame] = []

        if variables is None or variables == "all":
            filter_vars: Optional[List[str]] = None
        elif isinstance(variables, str):
            filter_vars = [tahmo_canonical_to_short(variables)]
        else:
            raw_list = [str(v).strip() for v in variables if str(v).strip()]
            if not raw_list or any(v.lower() == "all" for v in raw_list):
                filter_vars = None
            else:
                filter_vars = [tahmo_canonical_to_short(v) for v in raw_list]

        cur = s_date
        while cur <= e_date:
            next_step = min(cur + timedelta(days=MAX_REQUEST_DAYS), e_date)
            params: Dict[str, Any] = {
                "start": cur.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "end": next_step.strftime("%Y-%m-%dT%H:%M:%SZ"),
            }
            if filter_vars and len(filter_vars) == 1:
                params["variable"] = filter_vars[0]

            resp_json = self._request(endpoint, params=params, rate_limiter=rate_limiter)
            chunk_df = self._parse_measurements_fast(
                resp_json,
                filter_vars,
                include_quality_flags=include_quality_flags,
            )
            if not chunk_df.empty:
                flat_frames.append(chunk_df)
            if next_step >= e_date:
                break
            cur = next_step

        if not flat_frames:
            return pd.DataFrame()

        combined = pd.concat(flat_frames, ignore_index=True)
        combined["time"] = _to_utc_naive_series(combined["time"])
        if combined.duplicated(subset=["time", "col"]).any():
            agg_parts: List[pd.DataFrame] = []
            for col_name, grp in combined.groupby("col", sort=False):
                agg_op = _get_tahmo_aggregation(str(col_name), integrate_radiation=False)
                series_agg = _apply_physical_agg(grp.groupby("time", sort=False)["value"], agg_op)
                agg_parts.append(
                    pd.DataFrame(
                        {
                            "time": series_agg.index,
                            "col": col_name,
                            "value": series_agg.to_numpy(dtype=np.float32),
                        }
                    )
                )
            combined = pd.concat(agg_parts, ignore_index=True)
        pivoted = combined.pivot(index="time", columns="col", values="value").astype(np.float32)
        pivoted.index.name = "time"
        pivoted = pivoted.sort_index()
        pivoted = pivoted[(pivoted.index >= s_date) & (pivoted.index <= e_date)]

        do_harmonize = self.harmonize if harmonize is None else bool(harmonize)
        if do_harmonize and not pivoted.empty:
            pivoted = self._harmonize_station_units(
                pivoted,
                integrate_radiation=integrate_radiation,
            )

        return pivoted

    def generate_metadata_catalogs(
        self,
        stations_df: Optional[pd.DataFrame] = None,
        output_dir: Optional[Union[str, Path]] = None,
    ) -> Tuple[Path, Path]:
        """
        Generate standardized metadata catalogs atomically via ``MetadataCatalogWriter``:
        - installation.parquet: Station inventory (station_id, station_name, latitude, longitude, elevation, etc.)
        - parameters.parquet: Meteorological parameters inventory (33 TAHMO variables)

        Unknown ``country`` values remain ``None`` (never defaulted to ``"KE"``) and
        unknown ``elevation`` values remain ``NaN`` (never defaulted to ``0.0``).

        Mathematical docstring:
        Output catalogs:
          installation: (N_stations, C_metadata) -> {meta_dir}/installation.parquet
          parameters: (N_parameters, C_param_info) -> {meta_dir}/parameters.parquet

        Parameters
        ----------
        stations_df : Optional[pd.DataFrame]
            Pre-queried station metadata DataFrame. If None, queries get_stations().
        output_dir : Optional[Union[str, Path]]
            Directory to save metadata catalogs. Defaults to ``self.output_dir / "metadata"``.

        Returns
        -------
        Tuple[Path, Path]
            Paths to (installation.parquet, parameters.parquet).
        """
        meta_dir = Path(output_dir) if output_dir is not None else (self.output_dir / "metadata")
        meta_dir.mkdir(parents=True, exist_ok=True)

        df_st = stations_df.copy() if stations_df is not None else self.get_stations()
        if not df_st.empty:
            df_st = df_st.drop(columns=["end_date", "sensor_count"], errors="ignore")
            if "start_date" not in df_st.columns:
                df_st["start_date"] = pd.Timestamp("2014-01-01")
            else:
                def _norm_start(val: Any) -> pd.Timestamp:
                    if val is None or pd.isna(val):
                        return pd.Timestamp("2014-01-01")
                    try:
                        return parse_utc_naive(val)
                    except Exception:
                        return pd.Timestamp("2014-01-01")

                df_st["start_date"] = df_st["start_date"].map(_norm_start)

        param_df = pd.DataFrame(DEFAULT_TAHMO_PARAMETERS).drop(columns=["canonical_name"], errors="ignore")
        param_df["network"] = "tahmo"
        param_df["source"] = "tahmo"

        writer = MetadataCatalogWriter(root_dir=meta_dir.parent)
        install_path, param_path = writer.write_catalogs(
            source_key="tahmo",
            stations_df=df_st,
            parameters_df=param_df,
            network="tahmo",
            merge=True,
            output_dir=meta_dir,
        )

        logger.info(
            "Generated metadata catalogs at %s: installation.parquet, parameters.parquet (%d variables)",
            meta_dir,
            len(param_df),
        )
        return install_path, param_path

    def open_zarr(
        self,
        zarr_path: Union[str, Path],
        **kwargs: Any,
    ) -> Any:
        """
        Lazily open a TAHMO Zarr dataset from disk (Zarr v3 first, v2 fallback).

        Parameters
        ----------
        zarr_path : Union[str, Path]
            Path to existing TAHMO Zarr store.

        Returns
        -------
        xr.Dataset
            Lazy xarray Dataset.
        """
        import xarray as xr

        zp = Path(zarr_path)
        open_kwargs = dict(kwargs)
        open_kwargs.setdefault("chunks", {})
        if (zp / "zarr.json").is_file():
            open_kwargs.setdefault("consolidated", False)
            return xr.open_zarr(str(zp), **open_kwargs)
        try:
            return xr.open_zarr(str(zp), consolidated=False, **open_kwargs)
        except Exception:
            return xr.open_zarr(str(zp), **open_kwargs)

    @staticmethod
    def _split_date_range_by_year(
        start_dt: Union[str, date, datetime, pd.Timestamp],
        end_dt: Union[str, date, datetime, pd.Timestamp],
    ) -> List[Tuple[int, pd.Timestamp, pd.Timestamp]]:
        """
        Partition a temporal range [start_dt, end_dt] into calendar-year slices
        normalized to UTC-naive timestamps.

        Mathematical docstring:
        Input: [t_start, t_end]
        Output: List of (year, t_y_start, t_y_end) where t_y_start <= t_y_end.
        """
        s_cmp = parse_utc_naive(start_dt)
        e_cmp = parse_utc_naive(end_dt)
        slices: List[Tuple[int, pd.Timestamp, pd.Timestamp]] = []
        for year in range(s_cmp.year, e_cmp.year + 1):
            y_start = max(s_cmp, pd.Timestamp(year=year, month=1, day=1))
            y_end = min(
                e_cmp,
                pd.Timestamp(year=year, month=12, day=31, hour=23, minute=59, second=59, microsecond=999999),
            )
            if y_start <= y_end:
                slices.append((year, y_start, y_end))
        return slices

    @staticmethod
    def _station_df_to_semi_wide(
        df: pd.DataFrame,
        station_code: str,
        *,
        integrate_radiation: bool = False,
    ) -> pd.DataFrame:
        """
        Convert a single station DataFrame into O(1)-width semi-wide format with tz-naive UTC time
        and physically conservative deduplication on ``(time, station_id, sensor_id)``.

        Mathematical docstring:
        Input: DataFrame indexed by time with sensor-qualified columns (e.g. 'te_S001402')
               or plain variable columns (e.g. 'te', 'uv_index').
        Output: Semi-wide DataFrame with columns ['time', 'station_id', 'sensor_id', ...vars...]
                where plain columns without a sensor suffix receive sensor_id='primary'.
        """
        if df.empty:
            return pd.DataFrame(columns=["time", "station_id", "sensor_id"])

        work = df.copy()
        if "time" not in work.columns:
            if "index" in work.columns:
                work = work.rename(columns={"index": "time"})
            else:
                work = work.rename_axis("time").reset_index()
        work["time"] = _to_utc_naive_series(work["time"])

        if "sensor_id" in work.columns:
            if "station_id" not in work.columns:
                work["station_id"] = station_code
            var_cols = [c for c in work.columns if c not in ("time", "station_id", "sensor_id")]
            for vc in var_cols:
                work[vc] = pd.to_numeric(work[vc], errors="coerce").astype(np.float32)
            work = _physical_groupby_aggregate(
                work,
                ["time", "station_id", "sensor_id"],
                var_cols,
                integrate_radiation=integrate_radiation,
            )
            return work.sort_values(by=["time", "sensor_id"]).reset_index(drop=True)

        # Group columns by sensor_id without splitting multi-word variable names like uv_index
        sensor_groups: Dict[str, Dict[str, str]] = {}
        for col in work.columns:
            if col in ("time", "station_id", "station"):
                continue
            var_name, sid = _split_sensor_column(str(col))
            resolved_sid = sid if sid is not None else "primary"
            sensor_groups.setdefault(resolved_sid, {})[col] = var_name

        if not sensor_groups:
            return pd.DataFrame(columns=["time", "station_id", "sensor_id"])

        parts: List[pd.DataFrame] = []
        for sid in sorted(sensor_groups.keys()):
            col_map = sensor_groups[sid]
            sub_cols = list(col_map.keys())
            sub = work[["time"] + sub_cols].rename(columns=col_map)
            var_cols = list(col_map.values())
            sub = sub.dropna(subset=var_cols, how="all")
            if sub.empty:
                continue
            sub["station_id"] = station_code
            sub["sensor_id"] = sid
            for vc in var_cols:
                sub[vc] = pd.to_numeric(sub[vc], errors="coerce").astype(np.float32)
            parts.append(sub)

        if not parts:
            return pd.DataFrame(columns=["time", "station_id", "sensor_id"])

        combined = pd.concat(parts, axis=0, ignore_index=True, sort=False)
        all_var_cols = [c for c in combined.columns if c not in ("time", "station_id", "sensor_id")]
        combined = _physical_groupby_aggregate(
            combined,
            ["time", "station_id", "sensor_id"],
            all_var_cols,
            integrate_radiation=integrate_radiation,
        )
        combined = combined.sort_values(by=["time", "sensor_id"]).reset_index(drop=True)
        return combined

    @staticmethod
    def _restore_station_time_index(df: pd.DataFrame) -> pd.DataFrame:
        """
        Restore a sorted tz-naive UTC ``DatetimeIndex`` named ``"time"`` from a
        cached single-station DataFrame so ``save_parquet=False`` cache hits match
        fresh ``_extract_station`` outputs identically.
        """
        if df.empty:
            return df
        out = df.copy()
        if "time" in out.columns:
            out["time"] = _to_utc_naive_series(out["time"])
            out = out.set_index("time")
        elif "index" in out.columns:
            out["index"] = _to_utc_naive_series(out["index"])
            out = out.set_index("index")
        else:
            out.index = pd.DatetimeIndex(_to_utc_naive_series(pd.Series(out.index)))
        out.index.name = "time"
        return out.sort_index()

    @staticmethod
    def _is_compatible_legacy_station_parquet(
        parquet_path: Path,
        *,
        expected_dataset: str,
        expected_harmonize: bool,
        expected_integrate_radiation: bool,
        expected_include_quality_flags: bool = False,
        req_vars: Optional[Sequence[str]] = None,
    ) -> bool:
        """
        Validate that a legacy per-station cache Parquet is readable and compatible
        with requested dataset tier, harmonization, radiation integration, quality flags,
        and variables.
        """
        try:
            import pyarrow.parquet as pq

            schema = pq.read_schema(parquet_path)
            meta = schema.metadata or {}

            if b"mw_dataset" in meta:
                if meta[b"mw_dataset"].decode("utf-8", errors="ignore") != expected_dataset:
                    return False
            elif expected_dataset != "controlled":
                return False

            if b"mw_harmonize" in meta:
                if meta[b"mw_harmonize"].decode("utf-8", errors="ignore") != str(bool(expected_harmonize)):
                    return False
            elif not expected_harmonize:
                return False

            if b"mw_integrate_radiation" in meta:
                if meta[b"mw_integrate_radiation"].decode("utf-8", errors="ignore") != str(
                    bool(expected_integrate_radiation)
                ):
                    return False
            elif expected_integrate_radiation:
                return False

            if b"mw_include_quality_flags" in meta:
                if meta[b"mw_include_quality_flags"].decode("utf-8", errors="ignore") != str(
                    bool(expected_include_quality_flags)
                ):
                    return False
            elif expected_include_quality_flags:
                return False

            if req_vars:
                ex_base_vars: Set[str] = set()
                for c in schema.names:
                    if c in ("time", "station_id", "station", "sensor_id", "index"):
                        continue
                    base_c, _ = _split_sensor_column(str(c))
                    ex_base_vars.add(base_c)
                    ex_base_vars.add(base_c.lower())
                    ex_base_vars.add(tahmo_canonical_to_short(base_c))
                for v in req_vars:
                    v_str = str(v)
                    v_short = tahmo_canonical_to_short(v_str)
                    if (
                        v_str not in ex_base_vars
                        and v_str.lower() not in ex_base_vars
                        and v_short not in ex_base_vars
                    ):
                        return False
            return True
        except Exception:
            return False

    @staticmethod
    def _is_readable_parquet(parquet_path: Path) -> bool:
        """Return True if ``parquet_path`` has a readable Parquet schema footer."""
        try:
            import pyarrow.parquet as pq

            pq.read_schema(parquet_path)
            return True
        except Exception:
            return False

    @staticmethod
    def _validate_yearly_parquet_provenance(
        yearly_path: Path,
        *,
        expected_dataset: Optional[str] = None,
        expected_harmonize: Optional[bool] = None,
        expected_integrate_radiation: Optional[bool] = None,
        expected_include_quality_flags: Optional[bool] = None,
    ) -> bool:
        """
        Validate schema columns and provenance metadata of an existing yearly TAHMO
        Parquet without loading data rows.

        Mathematical docstring:
        Input: Path to yearly Parquet and expected provenance flags.
        Output: ``True`` if schema contains ``("time", "station_id")`` and matching
                ``mw_*`` metadata tags, ``False`` otherwise.
        """
        try:
            import pyarrow.parquet as pq

            schema = pq.read_schema(yearly_path)
            schema_cols = set(schema.names)
            if "time" not in schema_cols or "station_id" not in schema_cols:
                return False
            meta = schema.metadata or {}
            if expected_dataset is not None:
                if b"mw_dataset" in meta:
                    recorded_ds = meta[b"mw_dataset"].decode("utf-8", errors="ignore")
                    if recorded_ds != expected_dataset:
                        return False
                elif expected_dataset != "controlled":
                    return False
            if expected_harmonize is not None:
                if b"mw_harmonize" in meta:
                    recorded_harm = meta[b"mw_harmonize"].decode("utf-8", errors="ignore")
                    if recorded_harm != str(bool(expected_harmonize)):
                        return False
                elif not expected_harmonize:
                    return False
            if expected_integrate_radiation is not None:
                if b"mw_integrate_radiation" in meta:
                    recorded_ir = meta[b"mw_integrate_radiation"].decode("utf-8", errors="ignore")
                    if recorded_ir != str(bool(expected_integrate_radiation)):
                        return False
                elif expected_integrate_radiation:
                    return False
            if expected_include_quality_flags is not None:
                if b"mw_include_quality_flags" in meta:
                    recorded_qf = meta[b"mw_include_quality_flags"].decode("utf-8", errors="ignore")
                    if recorded_qf != str(bool(expected_include_quality_flags)):
                        return False
                elif expected_include_quality_flags:
                    return False
            return True
        except Exception:
            return False

    @classmethod
    def _inspect_existing_yearly_parquet(
        cls,
        yearly_path: Path,
        *,
        expected_dataset: Optional[str] = None,
        expected_harmonize: Optional[bool] = None,
        expected_integrate_radiation: Optional[bool] = None,
        expected_include_quality_flags: Optional[bool] = None,
    ) -> Optional[
        Tuple[
            pd.Timestamp,
            pd.Timestamp,
            Set[str],
            Set[str],
            Dict[str, Tuple[pd.Timestamp, pd.Timestamp]],
        ]
    ]:
        """
        Inspect an existing yearly TAHMO Parquet for global and per-station temporal coverage.

        Returns ``None`` if the file is corrupt, unreadable, empty, lacks required columns,
        or has mismatched dataset/harmonize/integrate_radiation provenance metadata so the
        caller rebuilds it cleanly.

        Mathematical docstring:
        Output: ``(min_day, max_day, stations_set, schema_cols, per_station_bounds)`` where
                ``per_station_bounds[station_id] = (st_min_day, st_max_day)``.
        """
        try:
            import pyarrow.parquet as pq

            if not cls._validate_yearly_parquet_provenance(
                yearly_path,
                expected_dataset=expected_dataset,
                expected_harmonize=expected_harmonize,
                expected_integrate_radiation=expected_integrate_radiation,
                expected_include_quality_flags=expected_include_quality_flags,
            ):
                return None

            schema = pq.read_schema(yearly_path)
            schema_cols = set(schema.names)
            meta_df = pd.read_parquet(yearly_path, columns=["time", "station_id"])
            if meta_df.empty:
                return None

            meta_df["time"] = _to_utc_naive_series(meta_df["time"])
            meta_df = meta_df.dropna(subset=["time", "station_id"])
            if meta_df.empty:
                return None

            meta_df["station_id"] = meta_df["station_id"].astype(str)
            min_ts = pd.Timestamp(meta_df["time"].min())
            max_ts = pd.Timestamp(meta_df["time"].max())

            grouped = meta_df.groupby("station_id", sort=False)["time"].agg(["min", "max"])
            per_station_bounds: Dict[str, Tuple[pd.Timestamp, pd.Timestamp]] = {}
            for st_id, row in grouped.iterrows():
                st_min = pd.Timestamp(row["min"])
                st_max = pd.Timestamp(row["max"])
                per_station_bounds[str(st_id)] = (st_min, st_max)

            stations_set = set(per_station_bounds.keys())
            return min_ts, max_ts, stations_set, schema_cols, per_station_bounds
        except Exception:
            return None

    @staticmethod
    def _next_window_start(ts: pd.Timestamp) -> pd.Timestamp:
        """
        Return the immediate next timestamp after ``ts`` for contiguous window arithmetic.

        Mathematical docstring:
        Input: Timestamp ``ts``.
        Output: ``ts + 1us`` when ``ts.microsecond == 999999``, else ``ts + 1s``.
        """
        t = parse_utc_naive(ts)
        if t.microsecond == 999999:
            return t + pd.Timedelta(microseconds=1)
        return t + pd.Timedelta(seconds=1)

    @classmethod
    def _normalize_and_merge_windows(
        cls,
        windows: Sequence[
            Tuple[
                Union[str, date, datetime, pd.Timestamp],
                Union[str, date, datetime, pd.Timestamp],
            ]
        ],
    ) -> List[Tuple[pd.Timestamp, pd.Timestamp]]:
        """
        Parse, sort, and coalesce overlapping or contiguous ``(start, end)`` windows.

        Mathematical docstring:
        Input: Sequence of ``K`` interval pairs ``[(s_i, e_i)]``.
        Output: Sorted, disjoint list of ``M <= K`` merged ``(start, end)`` pairs.
        """
        parsed: List[Tuple[pd.Timestamp, pd.Timestamp]] = []
        for s_val, e_val in windows:
            s_ts = parse_utc_naive(s_val)
            e_ts = parse_utc_naive(e_val)
            if s_ts <= e_ts:
                parsed.append((s_ts, e_ts))
        if not parsed:
            return []
        parsed.sort(key=lambda pair: (pair[0], pair[1]))
        merged: List[Tuple[pd.Timestamp, pd.Timestamp]] = [parsed[0]]
        for next_s, next_e in parsed[1:]:
            cur_s, cur_e = merged[-1]
            if next_s <= cls._next_window_start(cur_e):
                merged[-1] = (cur_s, max(cur_e, next_e))
            else:
                merged.append((next_s, next_e))
        return merged

    @classmethod
    def _windows_match(
        cls,
        lhs: Sequence[Tuple[pd.Timestamp, pd.Timestamp]],
        rhs: Sequence[Tuple[pd.Timestamp, pd.Timestamp]],
    ) -> bool:
        """
        Return ``True`` if two interval collections represent identical coverage up to
        second-level end-of-day precision (treating ``23:59:59`` and ``23:59:59.999999``
        as equivalent).
        """
        norm_lhs = cls._normalize_and_merge_windows(lhs)
        norm_rhs = cls._normalize_and_merge_windows(rhs)
        if len(norm_lhs) != len(norm_rhs):
            return False
        for (s1, e1), (s2, e2) in zip(norm_lhs, norm_rhs):
            if s1.floor("s") != s2.floor("s") or e1.floor("s") != e2.floor("s"):
                return False
        return True

    @classmethod
    def _subtract_covered_windows(
        cls,
        req_start: Union[str, date, datetime, pd.Timestamp],
        req_end: Union[str, date, datetime, pd.Timestamp],
        covered_windows: Sequence[Tuple[pd.Timestamp, pd.Timestamp]],
    ) -> List[Tuple[pd.Timestamp, pd.Timestamp]]:
        """
        Subtract known covered intervals from ``[req_start, req_end]``.

        Mathematical docstring:
        Input: Requested bounds ``(req_start, req_end)`` and covered intervals ``C``.
        Output: Sorted disjoint uncovered intervals ``[req_start, req_end] \\ union(C)``.
        """
        s_ts = parse_utc_naive(req_start)
        e_ts = parse_utc_naive(req_end)
        if s_ts > e_ts:
            return []
        merged = cls._normalize_and_merge_windows(covered_windows)
        remaining: List[Tuple[pd.Timestamp, pd.Timestamp]] = [(s_ts, e_ts)]
        for cov_s, cov_e in merged:
            next_remaining: List[Tuple[pd.Timestamp, pd.Timestamp]] = []
            for r_s, r_e in remaining:
                if cov_e < r_s or cov_s > r_e:
                    next_remaining.append((r_s, r_e))
                    continue
                if r_s < cov_s:
                    left_e = cov_s - pd.Timedelta(microseconds=1)
                    if r_s <= left_e:
                        next_remaining.append((r_s, left_e))
                if cov_e.floor("s") < r_e.floor("s"):
                    right_s = cls._next_window_start(cov_e)
                    if right_s <= r_e:
                        next_remaining.append((right_s, r_e))
            remaining = next_remaining
        return remaining

    @staticmethod
    def _build_station_window_cache_key(
        year: int,
        station_code: str,
        w_start: Union[str, date, datetime, pd.Timestamp],
        w_end: Union[str, date, datetime, pd.Timestamp],
    ) -> str:
        """
        Build a collision-free cache partition key encoding the station and exact window.

        Full calendar years use ``"{year}/{station_code}"``; partial-year or delta
        windows append ``"/{start}_{end}"`` so partial pulls never masquerade as full years.
        """
        s_ts = parse_utc_naive(w_start)
        e_ts = parse_utc_naive(w_end)
        is_full_year = (
            s_ts == pd.Timestamp(int(year), 1, 1, 0, 0, 0)
            and e_ts.year == int(year)
            and e_ts.month == 12
            and e_ts.day == 31
            and e_ts.hour == 23
            and e_ts.minute == 59
            and e_ts.second == 59
        )
        if is_full_year:
            return f"{int(year)}/{station_code}"
        return (
            f"{int(year)}/{station_code}/"
            f"{s_ts.strftime('%Y%m%dT%H%M%S')}_{e_ts.strftime('%Y%m%dT%H%M%S')}"
        )

    @staticmethod
    def _yearly_parquet_has_variables(
        yearly_path: Path,
        req_vars: Optional[Sequence[str]],
    ) -> bool:
        """Return True if ``yearly_path`` schema covers all requested variables."""
        if not req_vars:
            return True
        try:
            import pyarrow.parquet as pq

            schema_cols = set(pq.read_schema(yearly_path).names)
            ex_base_vars: Set[str] = set()
            for c in schema_cols:
                if c in ("time", "station_id", "station", "sensor_id", "index"):
                    continue
                base_c, _ = _split_sensor_column(str(c))
                ex_base_vars.add(base_c)
                ex_base_vars.add(base_c.lower())
                ex_base_vars.add(tahmo_canonical_to_short(base_c))
            for v in req_vars:
                v_str = str(v)
                v_short = tahmo_canonical_to_short(v_str)
                if (
                    v_str not in ex_base_vars
                    and v_str.lower() not in ex_base_vars
                    and v_short not in ex_base_vars
                ):
                    return False
            return True
        except Exception:
            return False

    @staticmethod
    def _compute_missing_date_windows(
        req_start: Union[str, date, datetime, pd.Timestamp],
        req_end: Union[str, date, datetime, pd.Timestamp],
        existing_min_day: pd.Timestamp,
        existing_max_day: pd.Timestamp,
    ) -> List[Tuple[pd.Timestamp, pd.Timestamp]]:
        """Return uncovered (start, end) intervals outside [existing_min, existing_max] at sub-daily precision."""
        s_ts = parse_utc_naive(req_start)
        e_ts = parse_utc_naive(req_end)
        ex_min = parse_utc_naive(existing_min_day)
        ex_max = parse_utc_naive(existing_max_day)

        deltas: List[Tuple[pd.Timestamp, pd.Timestamp]] = []
        if s_ts < ex_min:
            left_end = min(e_ts, ex_min - pd.Timedelta(microseconds=1))
            if s_ts <= left_end:
                deltas.append((s_ts, left_end))
        if e_ts > ex_max:
            is_end_of_day = e_ts.hour == 23 and e_ts.minute == 59 and e_ts.second == 59
            ex_max_is_midnight = ex_max == ex_max.floor("D")
            if ex_max_is_midnight and is_end_of_day:
                # Date-aligned coverage ending at 00:00 covers the whole calendar date
                if e_ts.floor("D") > ex_max.floor("D"):
                    right_start = max(s_ts, ex_max.floor("D") + pd.Timedelta(days=1))
                    if right_start <= e_ts:
                        deltas.append((right_start, e_ts))
            else:
                # Treat end-of-day requests ending <= 1h after the last same-day observation as complete
                same_day_tail_complete = (
                    is_end_of_day
                    and ex_max.floor("D") == e_ts.floor("D")
                    and (e_ts - ex_max) <= pd.Timedelta(hours=1)
                )
                if not same_day_tail_complete:
                    right_start = max(s_ts, ex_max + pd.Timedelta(seconds=1))
                    if right_start <= e_ts:
                        deltas.append((right_start, e_ts))
        return deltas

    @classmethod
    def _write_yearly_parquet_streaming(
        cls,
        station_files: Sequence[Tuple[str, Path]],
        dest_path: Path,
        compression: str = "snappy",
        *,
        dataset_tier: Optional[str] = None,
        harmonize: Optional[bool] = None,
        integrate_radiation: Optional[bool] = None,
        include_quality_flags: Optional[bool] = None,
    ) -> Optional[Path]:
        """
        Atomically stream semi-wide per-station Parquet files into a single yearly Parquet
        in O(1 station) RAM via a sibling UUID temporary file and ``os.replace``.

        Mathematical docstring:
        Input: Sequence of (station_id, Path) in semi-wide format.
        Output: Single Parquet at dest_path with O(1) schema width:
                ['time', 'station_id', 'sensor_id', ...sorted variable shortcodes...].
        """
        if not station_files:
            return None

        import pyarrow as pa
        import pyarrow.parquet as pq

        # Pass 1: inspect schemas only (zero data rows loaded) to build O(1)-width variable set
        param_cols_set: Set[str] = set()
        valid_files: List[Tuple[str, Path]] = []
        for code, pf in station_files:
            if not pf.exists():
                continue
            try:
                sc = pq.read_schema(pf)
            except Exception as err:
                logger.warning("Skipping unreadable station cache %s: %s", pf, err)
                continue
            for name in sc.names:
                if name in ("time", "index", "station_id", "station", "sensor_id"):
                    continue
                var_name, _ = _split_sensor_column(name)
                param_cols_set.add(var_name)
            valid_files.append((code, pf))

        if not valid_files:
            return None

        param_cols = sorted(param_cols_set)
        time_type = pa.timestamp("us")
        fields: List[pa.Field] = [
            pa.field("time", time_type),
            pa.field("station_id", pa.string()),
            pa.field("sensor_id", pa.string()),
        ] + [pa.field(col, pa.float32()) for col in param_cols]

        schema_meta: Dict[bytes, bytes] = {}
        if dataset_tier is not None:
            schema_meta[b"mw_dataset"] = str(dataset_tier).encode("utf-8")
        if harmonize is not None:
            schema_meta[b"mw_harmonize"] = str(bool(harmonize)).encode("utf-8")
        if integrate_radiation is not None:
            schema_meta[b"mw_integrate_radiation"] = str(bool(integrate_radiation)).encode("utf-8")
        if include_quality_flags is not None:
            schema_meta[b"mw_include_quality_flags"] = str(bool(include_quality_flags)).encode("utf-8")
        unified_schema = pa.schema(fields, metadata=schema_meta if schema_meta else None)

        dest_path = Path(dest_path)
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = dest_path.parent / f"{dest_path.name}.{uuid.uuid4().hex}.tmp"

        # Pass 2: stream one station at a time into ParquetWriter (O(1 station) memory)
        writer: Optional[pq.ParquetWriter] = None
        try:
            writer = pq.ParquetWriter(str(tmp_path), unified_schema, compression=compression)
            for idx, (code, pf) in enumerate(valid_files, start=1):
                df = pd.read_parquet(pf)
                if df.empty:
                    del df
                    continue
                if "sensor_id" not in df.columns:
                    df = cls._station_df_to_semi_wide(
                        df, code, integrate_radiation=bool(integrate_radiation)
                    )
                    if df.empty:
                        del df
                        continue
                else:
                    if "time" not in df.columns:
                        df = df.reset_index()
                    df["time"] = _to_utc_naive_series(df["time"])

                n_rows = len(df)
                arrays: List[pa.Array] = [
                    pa.array(df["time"], type=time_type),
                    pa.array([code] * n_rows, type=pa.string()),
                    pa.array(df["sensor_id"].astype(str).tolist(), type=pa.string()),
                ]
                for col in param_cols:
                    if col in df.columns:
                        arrays.append(pa.array(df[col].to_numpy(dtype=np.float32, copy=False), type=pa.float32()))
                    else:
                        arrays.append(pa.nulls(n_rows, type=pa.float32()))

                table = pa.Table.from_arrays(arrays, schema=unified_schema)
                writer.write_table(table)
                del df, table, arrays
                pa.default_memory_pool().release_unused()
                if idx % 20 == 0:
                    gc.collect()
            writer.close()
            writer = None
            os.replace(tmp_path, dest_path)
        except BaseException:
            if writer is not None:
                try:
                    writer.close()
                except Exception:
                    pass
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
            raise
        finally:
            gc.collect()

        return dest_path

    @staticmethod
    def _write_zarr_ordinal_slots(
        zarr_path: Path,
        station_files: Optional[Sequence[Tuple[str, Path]]] = None,
        dataframes: Optional[Dict[str, pd.DataFrame]] = None,
        *,
        integrate_radiation: bool = False,
        dataset_tier: str = "controlled",
        include_quality_flags: bool = False,
    ) -> Optional[Path]:
        """
        Atomically write a multi-station Zarr store using ordinal sensor slots and incremental
        per-variable writes.

        Schema preserved:
        - Root dataset attributes: ``source="tahmo"``, ``layout="ordinal_slots"``,
          ``schema_version=1``, ``dataset=dataset_tier``.
        - Single-sensor variables without sensor IDs: ``(time, station)``
        - Multi-sensor / sensor-qualified variables:
          ``(time, station, {var}_slot)`` + ``{var}_sensor_id(station, {var}_slot)``
          with per-variable ``slot_dim`` and ``sensor_id_var`` attributes.

        Deduplicates overlapping timestamps using physically conservative per-variable
        aggregation and stages into a sibling UUID ``.tmp.zarr`` directory,
        swapping atomically via ``os.replace`` with automatic backup rollback on failure.
        """
        import xarray as xr

        frames_by_station: Dict[str, pd.DataFrame] = {}
        if station_files:
            for code, pf in station_files:
                if pf.exists():
                    df_st = pd.read_parquet(pf)
                    if not df_st.empty:
                        if code in frames_by_station:
                            frames_by_station[code] = pd.concat(
                                [frames_by_station[code], df_st], ignore_index=True, sort=False
                            )
                        else:
                            frames_by_station[code] = df_st
        elif dataframes:
            for code, df_st in dataframes.items():
                if df_st is not None and not df_st.empty:
                    frames_by_station[code] = df_st

        if not frames_by_station:
            return None

        station_codes = sorted(frames_by_station.keys())
        master_time = pd.DatetimeIndex([])
        sensor_table: Dict[str, Dict[str, List[str]]] = {}

        norm_frames: Dict[str, pd.DataFrame] = {}
        for code in station_codes:
            df_st = frames_by_station[code].copy()
            if "time" in df_st.columns:
                df_st["time"] = _to_utc_naive_series(df_st["time"])
            else:
                df_st = df_st.rename_axis("time").reset_index()
                df_st["time"] = _to_utc_naive_series(df_st["time"])

            if "sensor_id" in df_st.columns:
                master_time = master_time.union(pd.DatetimeIndex(df_st["time"].unique()))
                var_cols = [c for c in df_st.columns if c not in ("time", "station_id", "station", "sensor_id")]
                sids = sorted(df_st["sensor_id"].astype(str).unique().tolist())
                for v in var_cols:
                    for sid in sids:
                        if df_st.loc[df_st["sensor_id"].astype(str) == sid, v].notna().any():
                            norm_sid = "" if sid == "primary" else sid
                            sensor_table.setdefault(v, {}).setdefault(code, [])
                            if norm_sid not in sensor_table[v][code]:
                                sensor_table[v][code].append(norm_sid)
                norm_frames[code] = df_st
            else:
                val_cols = [c for c in df_st.columns if c not in ("time", "station_id", "station")]
                if df_st["time"].duplicated().any():
                    for vc in val_cols:
                        df_st[vc] = pd.to_numeric(df_st[vc], errors="coerce").astype(np.float32)
                    df_st = _physical_groupby_aggregate(
                        df_st[["time"] + val_cols],
                        ["time"],
                        val_cols,
                        integrate_radiation=integrate_radiation,
                    )
                df_st = df_st.set_index("time").sort_index()
                master_time = master_time.union(df_st.index)
                for col in df_st.columns:
                    var_name, sid_opt = _split_sensor_column(str(col))
                    sid = sid_opt if sid_opt is not None else ""
                    sensor_table.setdefault(var_name, {}).setdefault(code, [])
                    if sid not in sensor_table[var_name][code]:
                        sensor_table[var_name][code].append(sid)
                norm_frames[code] = df_st

        master_time = master_time.sort_values()
        master_time_naive = master_time.tz_localize(None) if master_time.tz is not None else master_time
        for v in sensor_table:
            for code in sensor_table[v]:
                sensor_table[v][code].sort()

        if not sensor_table or len(master_time_naive) == 0:
            return None

        target_zarr = Path(zarr_path)
        target_zarr.parent.mkdir(parents=True, exist_ok=True)
        tmp_zarr = target_zarr.parent / f"{target_zarr.name}.{uuid.uuid4().hex}.tmp.zarr"
        param_meta_by_code = {p["short_code"]: p for p in DEFAULT_TAHMO_PARAMETERS}
        root_attrs: Dict[str, Any] = {
            "source": "tahmo",
            "layout": "ordinal_slots",
            "schema_version": 1,
            "dataset": str(dataset_tier),
            "quality_control_applied": str(dataset_tier) == "controlled",
            "include_quality_flags": bool(include_quality_flags),
        }

        backup_zarr: Optional[Path] = None
        try:
            first_write = True
            for var in sorted(sensor_table.keys()):
                var_table = sensor_table[var]
                max_slots = max(len(sids) for sids in var_table.values())
                only_plain = all(sids == [""] for sids in var_table.values())
                is_2d = only_plain and (max_slots == 1)

                n_t = len(master_time_naive)
                n_s = len(station_codes)

                var_attrs: Dict[str, Any] = {}
                if var.lower().endswith("_quality_flag"):
                    var_attrs["resampling_method"] = "last"
                    var_attrs["description"] = "TAHMO observation quality control flag."
                else:
                    short_code = tahmo_canonical_to_short(var)
                    resolved_spec = None
                    if integrate_radiation and short_code in ("sr", "ra"):
                        try:
                            resolved_spec = SourceRegistry.resolve_variable(
                                "tahmo", "surface_solar_radiation_downwards"
                            )
                        except Exception:
                            resolved_spec = resolve_variable_spec("surface_solar_radiation_downwards")
                    else:
                        try:
                            resolved_spec = SourceRegistry.resolve_variable("tahmo", var)
                        except Exception:
                            try:
                                resolved_spec = SourceRegistry.resolve_variable("tahmo", short_code)
                            except Exception:
                                resolved_spec = resolve_variable_spec(var)

                    if resolved_spec is not None:
                        var_attrs["canonical_name"] = resolved_spec.canonical_name
                        var_attrs["units"] = resolved_spec.canonical_unit
                        if resolved_spec.cf_standard_name:
                            var_attrs["standard_name"] = resolved_spec.cf_standard_name
                        var_attrs["resampling_method"] = resolved_spec.aggregation
                    else:
                        p_meta = param_meta_by_code.get(short_code)
                        if p_meta is not None:
                            var_attrs["canonical_name"] = p_meta["canonical_name"]
                            var_attrs["units"] = p_meta["units"]
                            var_attrs["standard_name"] = p_meta["standard_name"]
                            var_attrs["resampling_method"] = p_meta["resampling_method"]

                if is_2d:
                    matrix = np.full((n_t, n_s), np.nan, dtype=np.float32)
                    for s_idx, code in enumerate(station_codes):
                        f_st = norm_frames[code]
                        if "sensor_id" in f_st.columns:
                            if var in f_st.columns:
                                sub = f_st.loc[f_st[var].notna(), ["time", var]]
                                if not sub.empty:
                                    if sub["time"].duplicated().any():
                                        sub = _physical_groupby_aggregate(
                                            sub,
                                            ["time"],
                                            [var],
                                            integrate_radiation=integrate_radiation,
                                        )
                                    locs = master_time_naive.get_indexer(pd.DatetimeIndex(sub["time"]))
                                    valid = locs >= 0
                                    matrix[locs[valid], s_idx] = sub[var].to_numpy(dtype=np.float32)[valid]
                        elif var in f_st.columns:
                            locs = master_time_naive.get_indexer(f_st.index)
                            valid = locs >= 0
                            matrix[locs[valid], s_idx] = f_st[var].to_numpy(dtype=np.float32)[valid]
                    ds_var = xr.Dataset(
                        data_vars={var: (("time", "station"), matrix, var_attrs)},
                        coords={"time": master_time_naive, "station": station_codes},
                        attrs=root_attrs,
                    )
                else:
                    slot_dim = f"{var}_slot"
                    sensor_id_var = f"{var}_sensor_id"
                    var_attrs["slot_dim"] = slot_dim
                    var_attrs["sensor_id_var"] = sensor_id_var
                    matrix = np.full((n_t, n_s, max_slots), np.nan, dtype=np.float32)
                    sensor_ids = np.full((n_s, max_slots), "", dtype="<U32")
                    for s_idx, code in enumerate(station_codes):
                        f_st = norm_frames[code]
                        for slot_idx, sid in enumerate(var_table.get(code, [])):
                            sensor_ids[s_idx, slot_idx] = sid if sid else "primary"
                            if "sensor_id" in f_st.columns:
                                target_sid = sid if sid else "primary"
                                if var in f_st.columns:
                                    sub = f_st.loc[
                                        f_st["sensor_id"].astype(str) == target_sid,
                                        ["time", var],
                                    ]
                                    if not sub.empty:
                                        if sub["time"].duplicated().any():
                                            sub = _physical_groupby_aggregate(
                                                sub,
                                                ["time"],
                                                [var],
                                                integrate_radiation=integrate_radiation,
                                            )
                                        locs = master_time_naive.get_indexer(pd.DatetimeIndex(sub["time"]))
                                        valid = locs >= 0
                                        matrix[locs[valid], s_idx, slot_idx] = sub[var].to_numpy(dtype=np.float32)[valid]
                            else:
                                col = f"{var}_{sid}" if sid else var
                                if col in f_st.columns:
                                    locs = master_time_naive.get_indexer(f_st.index)
                                    valid = locs >= 0
                                    matrix[locs[valid], s_idx, slot_idx] = f_st[col].to_numpy(dtype=np.float32)[valid]

                    ds_var = xr.Dataset(
                        data_vars={
                            var: (("time", "station", slot_dim), matrix, var_attrs),
                            sensor_id_var: (("station", slot_dim), sensor_ids),
                        },
                        coords={"time": master_time_naive, "station": station_codes, slot_dim: list(range(max_slots))},
                        attrs=root_attrs,
                    )

                if first_write:
                    ds_var.to_zarr(str(tmp_zarr), mode="w", zarr_format=3, consolidated=False)
                    first_write = False
                else:
                    ds_var.to_zarr(str(tmp_zarr), mode="a", consolidated=False)
                del ds_var, matrix
                gc.collect()

            if target_zarr.exists():
                backup_zarr = target_zarr.parent / f"{target_zarr.name}.{uuid.uuid4().hex}.bak.zarr"
                os.replace(target_zarr, backup_zarr)
            try:
                os.replace(tmp_zarr, target_zarr)
            except BaseException:
                if backup_zarr is not None and backup_zarr.exists() and not target_zarr.exists():
                    try:
                        os.replace(backup_zarr, target_zarr)
                    except OSError:
                        pass
                raise
            if backup_zarr is not None and backup_zarr.exists():
                shutil.rmtree(backup_zarr, ignore_errors=True)
        except BaseException:
            if tmp_zarr.exists():
                shutil.rmtree(tmp_zarr, ignore_errors=True)
            raise

        return target_zarr

    def _load_yearly_coverage_entry(self, filename: str) -> Optional[Dict[str, Any]]:
        """Read ``yearly_coverage[filename]`` from ``{self.output_dir}/manifest.json`` if present."""
        manifest_path = self.output_dir / "manifest.json"
        if not manifest_path.is_file():
            return None
        try:
            loaded = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        if not isinstance(loaded, dict):
            return None
        yc = loaded.get("yearly_coverage")
        if not isinstance(yc, dict):
            return None
        entry = yc.get(str(filename))
        return entry if isinstance(entry, dict) else None

    @staticmethod
    def _coverage_scope_matches(
        cov_entry: Dict[str, Any],
        *,
        dataset: str,
        harmonize: bool,
        integrate_radiation: bool,
        include_quality_flags: bool,
        bbox: Optional[SpatialBoundingBox],
        variables: Optional[Sequence[str]],
    ) -> bool:
        """Return True when a manifest ``yearly_coverage`` entry matches the active data scope."""
        scope = cov_entry.get("scope")
        if not isinstance(scope, dict):
            return False
        expected_bbox = bbox.to_dict() if bbox is not None else None
        expected_vars = (
            sorted({tahmo_canonical_to_short(v) for v in variables})
            if variables is not None
            else None
        )
        return (
            scope.get("dataset") == dataset
            and bool(scope.get("harmonize")) is bool(harmonize)
            and bool(scope.get("integrate_radiation")) is bool(integrate_radiation)
            and bool(scope.get("include_quality_flags")) is bool(include_quality_flags)
            and scope.get("bbox") == expected_bbox
            and scope.get("variables") == expected_vars
        )

    @classmethod
    def _get_station_covered_windows(
        cls,
        cov_entry: Dict[str, Any],
        station_code: str,
    ) -> List[Tuple[pd.Timestamp, pd.Timestamp]]:
        """Return the covered ``(start, end)`` windows recorded for ``station_code``."""
        st_windows_map = cov_entry.get("station_windows")
        if isinstance(st_windows_map, dict) and station_code in st_windows_map:
            raw_pairs = st_windows_map.get(station_code)
            if isinstance(raw_pairs, list):
                parsed = [
                    (parse_utc_naive(pair[0]), parse_utc_naive(pair[1]))
                    for pair in raw_pairs
                    if isinstance(pair, (list, tuple)) and len(pair) == 2
                ]
                return cls._normalize_and_merge_windows(parsed)

        completed = set(str(s) for s in (cov_entry.get("completed_stations") or []))
        empty = set(str(s) for s in (cov_entry.get("empty_stations") or []))
        if station_code in completed or station_code in empty:
            default_win = cov_entry.get("default_window")
            if isinstance(default_win, (list, tuple)) and len(default_win) == 2:
                return cls._normalize_and_merge_windows(
                    [(parse_utc_naive(default_win[0]), parse_utc_naive(default_win[1]))]
                )
        return []

    @classmethod
    def _build_yearly_coverage_entry(
        cls,
        *,
        year: int,
        dataset: str,
        harmonize: bool,
        integrate_radiation: bool,
        include_quality_flags: bool,
        bbox: Optional[SpatialBoundingBox],
        variables: Optional[Sequence[str]],
        default_window: Tuple[pd.Timestamp, pd.Timestamp],
        completed_windows: Dict[str, List[Tuple[pd.Timestamp, pd.Timestamp]]],
        empty_windows: Dict[str, List[Tuple[pd.Timestamp, pd.Timestamp]]],
        failed_stations: Sequence[str],
        prior_entry: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Construct an authoritative ``yearly_coverage`` manifest record for one yearly Parquet.

        When ``prior_entry`` is supplied (incremental top-up), newly queried windows are merged
        with prior per-station coverage; otherwise the record reflects only the new build.
        """
        prior_completed: Set[str] = set()
        prior_empty: Set[str] = set()
        prior_failed: Set[str] = set()
        station_win_accum: Dict[str, List[Tuple[pd.Timestamp, pd.Timestamp]]] = {}

        if isinstance(prior_entry, dict):
            prior_completed = {str(s) for s in (prior_entry.get("completed_stations") or [])}
            prior_empty = {str(s) for s in (prior_entry.get("empty_stations") or [])}
            prior_failed = {str(s) for s in (prior_entry.get("failed_stations") or [])}
            for code in prior_completed | prior_empty:
                wins = cls._get_station_covered_windows(prior_entry, code)
                if wins:
                    station_win_accum[code] = list(wins)

        for code, wins in completed_windows.items():
            station_win_accum.setdefault(code, []).extend(wins)
        for code, wins in empty_windows.items():
            station_win_accum.setdefault(code, []).extend(wins)

        all_failed = set(str(s) for s in failed_stations)
        resolved_codes = (set(completed_windows.keys()) | set(empty_windows.keys())) - all_failed
        final_failed = sorted((prior_failed - resolved_codes) | all_failed)

        final_completed: List[str] = []
        final_empty: List[str] = []
        custom_station_windows: Dict[str, List[List[str]]] = {}

        norm_default = cls._normalize_and_merge_windows([default_window])
        default_pair = norm_default[0] if norm_default else (
            parse_utc_naive(default_window[0]),
            parse_utc_naive(default_window[1]),
        )

        for code in sorted(station_win_accum.keys()):
            merged_wins = cls._normalize_and_merge_windows(station_win_accum[code])
            if not merged_wins:
                continue
            has_data = code in completed_windows or code in prior_completed
            if has_data:
                final_completed.append(code)
            elif code in empty_windows or code in prior_empty:
                final_empty.append(code)
            else:
                continue

            if not cls._windows_match(merged_wins, [default_pair]):
                custom_station_windows[code] = [
                    [ws.isoformat(), we.isoformat()] for ws, we in merged_wins
                ]

        norm_short_vars = (
            sorted({tahmo_canonical_to_short(v) for v in variables})
            if variables is not None
            else None
        )
        return {
            "year": int(year),
            "scope": {
                "dataset": str(dataset),
                "harmonize": bool(harmonize),
                "integrate_radiation": bool(integrate_radiation),
                "include_quality_flags": bool(include_quality_flags),
                "bbox": bbox.to_dict() if bbox is not None else None,
                "variables": norm_short_vars,
            },
            "default_window": [default_pair[0].isoformat(), default_pair[1].isoformat()],
            "completed_stations": final_completed,
            "empty_stations": final_empty,
            "failed_stations": final_failed,
            "station_windows": custom_station_windows,
        }

    def _promote_legacy_year_cache_entries(
        self,
        *,
        year_cache: Any,
        year: int,
        y_start: pd.Timestamp,
        y_end: pd.Timestamp,
        target_codes: Sequence[str],
        station_windows: Dict[str, List[Tuple[pd.Timestamp, pd.Timestamp]]],
        effective_harmonize: bool,
        integrate_radiation: bool,
        effective_include_qf: bool,
        norm_short_vars: Optional[List[str]],
    ) -> int:
        """
        Promote compatible completed and empty partitions from legacy request-scoped
        ``.extract_cache/tahmo/<hash>`` manifests into ``year_cache``.

        Only promotes entries whose data-shaping scope (``dataset``, ``harmonize``,
        ``integrate_radiation``, ``include_quality_flags``, normalized short ``variables``)
        and calendar-year slice match ``(y_start, y_end)``. Never promotes ``"failed"`` entries.
        """
        cache_root = self.output_dir / ".extract_cache" / "tahmo"
        if not cache_root.is_dir():
            return 0

        eligible_codes: List[Tuple[str, str]] = []
        for code in target_codes:
            wins = station_windows.get(code, [(y_start, y_end)])
            if len(wins) != 1 or not self._windows_match(wins, [(y_start, y_end)]):
                continue
            target_key = self._build_station_window_cache_key(year, code, wins[0][0], wins[0][1])
            if not year_cache.is_done(target_key):
                eligible_codes.append((code, target_key))

        if not eligible_codes:
            return 0

        promoted_completed = 0
        promoted_empty = 0
        for peer_dir in sorted(cache_root.iterdir()):
            if not peer_dir.is_dir() or peer_dir.name == year_cache.request_hash:
                continue
            peer_manifest_path = peer_dir / "manifest.json"
            if not peer_manifest_path.is_file():
                continue
            try:
                peer_manifest = json.loads(peer_manifest_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if not isinstance(peer_manifest, dict):
                continue
            ver = peer_manifest.get("schema_version", 1)
            if not isinstance(ver, int) or isinstance(ver, bool) or ver < 2:
                continue

            lp = peer_manifest.get("request_params")
            if not isinstance(lp, dict):
                continue
            if lp.get("parquet_layout") not in ("yearly", "both"):
                continue
            if lp.get("dataset") != self.dataset:
                continue
            if bool(lp.get("harmonize", True)) is not bool(effective_harmonize):
                continue
            if bool(lp.get("integrate_radiation", False)) is not bool(integrate_radiation):
                continue
            if bool(lp.get("include_quality_flags", False)) is not bool(effective_include_qf):
                continue

            legacy_vars_raw = lp.get("variables")
            if isinstance(legacy_vars_raw, list):
                legacy_short_vars: Optional[List[str]] = sorted(
                    {tahmo_canonical_to_short(str(v)) for v in legacy_vars_raw if str(v).strip()}
                )
            else:
                legacy_short_vars = None
            if legacy_short_vars != norm_short_vars:
                continue

            raw_s = lp.get("start_date")
            raw_e = lp.get("end_date")
            if not raw_s or not raw_e:
                continue
            try:
                leg_slices = self._split_date_range_by_year(raw_s, raw_e)
            except Exception:
                continue
            leg_match = [pair for yr_i, leg_s, leg_e in leg_slices if yr_i == int(year) for pair in [(leg_s, leg_e)]]
            if not leg_match or not self._windows_match(leg_match, [(y_start, y_end)]):
                continue

            partitions = peer_manifest.get("partitions")
            if not isinstance(partitions, dict):
                continue

            remaining_codes: List[Tuple[str, str]] = []
            for code, target_key in eligible_codes:
                legacy_key = f"{int(year)}/{code}"
                entry = partitions.get(legacy_key)
                if entry is None and target_key != legacy_key:
                    entry = partitions.get(target_key)
                if not isinstance(entry, dict):
                    remaining_codes.append((code, target_key))
                    continue

                status = entry.get("status")
                if status == "completed":
                    rel_path = entry.get("path")
                    src_file = (peer_dir / rel_path) if rel_path else None
                    if src_file is not None and src_file.is_file() and src_file.stat().st_size > 0:
                        year_cache.import_parquet(target_key, src_file)
                        promoted_completed += 1
                    else:
                        remaining_codes.append((code, target_key))
                elif status == "empty":
                    year_cache.mark_empty(target_key)
                    promoted_empty += 1
                else:
                    remaining_codes.append((code, target_key))
            eligible_codes = remaining_codes
            if not eligible_codes:
                break

        total_promoted = promoted_completed + promoted_empty
        if total_promoted > 0:
            logger.info(
                "Promoted %d legacy cache partition(s) for TAHMO %d (%d completed, %d empty).",
                total_promoted,
                year,
                promoted_completed,
                promoted_empty,
            )
        return total_promoted

    def _update_extraction_manifest(
        self,
        *,
        artifacts: Dict[str, Path],
        start_date: pd.Timestamp,
        end_date: pd.Timestamp,
        variables: Optional[Sequence[str]],
        stations: Optional[Sequence[str]],
        harmonize: bool,
        integrate_radiation: bool,
        include_quality_flags: bool,
        yearly_coverage: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> Optional[Path]:
        """
        Atomically update ``{self.output_dir}/manifest.json`` with dataset tier,
        artifact provenance metadata, and per-year coverage records using relative filenames.
        """
        if not artifacts and not yearly_coverage:
            return None

        manifest_path = self.output_dir / "manifest.json"
        now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

        existing: Dict[str, Any] = {}
        if manifest_path.is_file():
            try:
                loaded = json.loads(manifest_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    existing = loaded
            except (OSError, json.JSONDecodeError):
                existing = {}

        merged_artifacts: Dict[str, Any] = {}
        if isinstance(existing.get("artifacts"), dict):
            merged_artifacts.update(existing["artifacts"])

        merged_yearly_coverage: Dict[str, Any] = {}
        if isinstance(existing.get("yearly_coverage"), dict):
            merged_yearly_coverage.update(existing["yearly_coverage"])
        if yearly_coverage:
            for fname, cov in yearly_coverage.items():
                merged_yearly_coverage[str(fname)] = cov

        qc_applied = self.dataset == "controlled"
        vars_list = sorted(str(v) for v in variables) if variables is not None else None
        st_list = sorted(str(s) for s in stations) if stations is not None else None

        for key, path_val in artifacts.items():
            p = Path(path_val)
            fmt = "zarr" if (key == "_zarr" or p.suffix.lower() == ".zarr") else "parquet"
            merged_artifacts[str(key)] = {
                "filename": p.name,
                "format": fmt,
                "dataset": self.dataset,
                "quality_control_applied": qc_applied,
                "include_quality_flags": bool(include_quality_flags),
                "harmonize": bool(harmonize),
                "integrate_radiation": bool(integrate_radiation),
                "start_date": start_date.isoformat(),
                "end_date": end_date.isoformat(),
                "variables": vars_list,
                "stations": st_list,
                "updated_at": now_iso,
            }

        manifest_doc: Dict[str, Any] = {
            "schema_version": 1,
            "source": "tahmo",
            "dataset": self.dataset,
            "quality_control_applied": qc_applied,
            "include_quality_flags": bool(include_quality_flags),
            "harmonize": bool(harmonize),
            "integrate_radiation": bool(integrate_radiation),
            "updated_at": now_iso,
            "artifacts": merged_artifacts,
        }
        if merged_yearly_coverage:
            manifest_doc["yearly_coverage"] = merged_yearly_coverage
        atomic_write_file(json.dumps(manifest_doc, indent=2, sort_keys=True), manifest_path)
        return manifest_path

    def extract(
        self,
        start_date: Union[str, date, datetime, pd.Timestamp],
        end_date: Union[str, date, datetime, pd.Timestamp],
        stations: Optional[Union[str, Sequence[str]]] = None,
        bbox: Optional[Union[SpatialBoundingBox, Sequence[float], Dict[str, float], str]] = None,
        variables: Optional[Union[str, Sequence[str]]] = None,
        save_parquet: bool = True,
        save_zarr: bool = False,
        zarr_name: Optional[str] = None,
        generate_metadata: bool = True,
        max_workers: Optional[int] = None,
        parquet_layout: Literal["yearly", "station", "both"] = "yearly",
        keep_station_cache: bool = False,
        show_progress: bool = True,
        resume: bool = True,
        overwrite: bool = False,
        keep_cache: Optional[bool] = None,
        dry_run: bool = False,
        harmonize: Optional[bool] = None,
        integrate_radiation: bool = False,
        include_quality_flags: Optional[bool] = None,
        incremental: bool = False,
    ) -> Union[Dict[str, Union[pd.DataFrame, Path]], ExtractionEstimate]:
        """
        Execute batch station extraction with legacy-server-respecting concurrency.

        Mathematical docstring:
        Input:
            start_date, end_date: Temporal boundaries normalized to inclusive UTC-naive timestamps
            stations: Sequence of N_target station codes or None
            bbox: Optional spatial filter enforced both when ``stations is None`` and when ``stations`` is supplied
        Output:
            results: Dict[str, Union[pd.DataFrame, Path]] mapping year (when parquet_layout='yearly')
                     or station_code (when parquet_layout='station' or save_parquet=False) -> Path or DataFrame,
                     or ExtractionEstimate when dry_run=True.

        Parameters
        ----------
        start_date : Union[str, date, datetime, pd.Timestamp]
            Initial observation timestamp.
        end_date : Union[str, date, datetime, pd.Timestamp]
            Terminal observation timestamp.
        stations : Optional[Union[str, Sequence[str]]]
            Specific station codes to extract.
        bbox : Optional[Union[SpatialBoundingBox, Sequence[float], Dict[str, float], str]]
            Spatial bounding box filter. Enforced even when ``stations`` is explicitly supplied.
        variables : Optional[Union[str, Sequence[str]]]
            Variable name(s) to extract, or ``"all"`` / ``None``.
        save_parquet : bool, default True
            Whether to write extracted observations to local Parquet files.
        save_zarr : bool, default False
            Whether to compile extracted stations into a unified multi-station Zarr store.
        zarr_name : Optional[str]
            Optional filename for compiled Zarr store.
        generate_metadata : bool, default True
            Whether to generate installation.parquet and parameters.parquet catalogs.
        max_workers : Optional[int], default None
            Maximum number of concurrent worker threads.
        parquet_layout : Literal["yearly", "station", "both"], default "yearly"
            Output Parquet layout when ``save_parquet=True``.
        keep_station_cache : bool, default False
            Deprecated alias for ``keep_cache``.
        show_progress : bool, default True
            If True, displays a station-level progress bar during extraction.
        resume : bool, default True
            If True, resumes interrupted runs from manifest-backed cache partitions and
            reuses finalized yearly Parquet files only when ``manifest.json`` confirms an
            exact station and date-window match.
        overwrite : bool, default False
            If True, ignores cached partitions and re-fetches all stations.
        keep_cache : Optional[bool], default None
            Whether to retain cache partitions after successful extraction.
        dry_run : bool, default False
            If True, returns an ExtractionEstimate without making any remote API calls.
        harmonize : Optional[bool], default None
            Override instance ``harmonize`` setting for canonical unit conversion.
        integrate_radiation : bool, default False
            If True, integrate ``sr`` (``W m-2``) over step width into ``J m**-2``.
        include_quality_flags : Optional[bool], default None
            Override instance ``include_quality_flags`` setting.
        incremental : bool, default False
            If True, extends existing yearly Parquet files with only uncovered stations
            or date deltas (using ``manifest.json`` coverage records, with Parquet
            timestamp inspection fallback for legacy pre-manifest files).

        Returns
        -------
        Union[Dict[str, Union[pd.DataFrame, Path]], ExtractionEstimate]
            Dictionary mapping year (or station code) to DataFrame or Parquet Path,
            or ExtractionEstimate if ``dry_run=True``.
        """
        t_range = self.validate_temporal_range(start_date, end_date)
        parsed_bbox = self.parse_bbox(bbox) if bbox is not None else None

        norm_stations: Optional[List[str]] = None
        if stations is not None:
            if isinstance(stations, str):
                norm_stations = [stations.strip()] if stations.strip() else []
            else:
                norm_stations = [str(s).strip() for s in stations if str(s).strip()]
            self.validate_stations(norm_stations, strict=True)

        norm_req_vars: Optional[List[str]] = None
        if variables is not None and variables != "all":
            if isinstance(variables, str):
                cleaned_v = variables.strip()
                norm_req_vars = None if cleaned_v.lower() == "all" else [cleaned_v]
            else:
                raw_vars = [str(v).strip() for v in variables if str(v).strip()]
                if raw_vars and not any(v.lower() == "all" for v in raw_vars):
                    norm_req_vars = raw_vars
        if norm_req_vars is not None:
            self.validate_variables(norm_req_vars, strict=True)

        self.validate_temporal_bounds(t_range, strict=False)

        if parquet_layout not in ("yearly", "station", "both"):
            raise ValueError(f"parquet_layout must be 'yearly', 'station', or 'both', received: {parquet_layout}")

        if dry_run:
            return self.estimate_extraction(
                start_date=start_date,
                end_date=end_date,
                bbox=parsed_bbox or AFRICA_BBOX,
                variables=norm_req_vars,
                stations=norm_stations,
            )

        effective_keep_cache = keep_cache if keep_cache is not None else keep_station_cache
        effective_harmonize = self.harmonize if harmonize is None else bool(harmonize)
        effective_include_qf = (
            self.include_quality_flags
            if include_quality_flags is None
            else bool(include_quality_flags)
        )

        stations_df: Optional[pd.DataFrame] = None
        if norm_stations is None:
            stations_df = self.get_stations(bbox=parsed_bbox or AFRICA_BBOX)
            target_codes = stations_df["station_code"].tolist() if stations_df is not None else []
        else:
            target_codes = list(norm_stations)
            if parsed_bbox is not None:
                bbox_stations_df = self.get_stations(bbox=parsed_bbox)
                allowed_codes = set(bbox_stations_df["station_code"].astype(str).tolist())
                filtered_codes = [c for c in target_codes if c in allowed_codes]
                if len(filtered_codes) < len(target_codes):
                    dropped = [c for c in target_codes if c not in allowed_codes]
                    logger.info(
                        "Excluded %d station(s) outside requested bbox %s: %s",
                        len(dropped),
                        parsed_bbox,
                        dropped,
                    )
                target_codes = filtered_codes
                stations_df = bbox_stations_df[bbox_stations_df["station_code"].isin(target_codes)].copy()

        if generate_metadata:
            self.generate_metadata_catalogs(stations_df=stations_df)

        effective_workers = (
            self.max_workers
            if max_workers is None
            else clamp_max_workers(max_workers, default=self.max_workers, source="tahmo")
        )
        logger.info("Extracting TAHMO observations for %d stations (max_workers=%s)...", len(target_codes), effective_workers)
        results: Dict[str, Union[pd.DataFrame, Path]] = {}

        s_dt, e_dt = parse_date_bounds(start_date, end_date, inclusive_date_only=True)
        s_str = s_dt.strftime("%Y%m%d")
        e_str = e_dt.strftime("%Y%m%d")

        rate_limiter = (
            self.create_rate_limiter(
                requests_per_second=1.0 / self.request_delay,
                burst=max(1, effective_workers or 1),
            )
            if self.request_delay > 0
            else None
        )
        req_params: Dict[str, Any] = {
            "start_date": s_dt.isoformat(),
            "end_date": e_dt.isoformat(),
            "bbox": parsed_bbox or (AFRICA_BBOX if norm_stations is None else None),
            "variables": sorted(norm_req_vars) if norm_req_vars is not None else None,
            "parquet_layout": parquet_layout,
            "stations": sorted(target_codes) if norm_stations is not None else None,
            "dataset": self.dataset,
            "save_zarr": save_zarr,
            "harmonize": effective_harmonize,
            "integrate_radiation": integrate_radiation,
            "include_quality_flags": effective_include_qf,
        }
        req_hash = compute_parameter_hash(req_params, length=8)
        is_default_parquet_scope = (
            effective_harmonize is True
            and integrate_radiation is False
            and effective_include_qf is False
            and parsed_bbox is None
            and norm_req_vars is None
        )
        if is_default_parquet_scope:
            parquet_scope_suffix = ""
        else:
            parquet_scope_params: Dict[str, Any] = {
                "dataset": self.dataset,
                "harmonize": effective_harmonize,
                "integrate_radiation": integrate_radiation,
                "include_quality_flags": effective_include_qf,
                "bbox": parsed_bbox.to_dict() if parsed_bbox is not None else None,
                "variables": (
                    sorted({tahmo_canonical_to_short(v) for v in norm_req_vars})
                    if norm_req_vars is not None
                    else None
                ),
            }
            parquet_scope_suffix = f"_{compute_parameter_hash(parquet_scope_params, length=8)}"

        dataframes: Dict[str, pd.DataFrame] = {}
        all_station_files: List[Tuple[str, Path]] = []
        norm_short_vars = (
            sorted({tahmo_canonical_to_short(v) for v in norm_req_vars})
            if norm_req_vars is not None
            else None
        )

        try:
            if save_parquet and parquet_layout in ("yearly", "both"):
                year_slices = self._split_date_range_by_year(s_dt, e_dt)
                deferred_year_caches: List[Any] = []
                zarr_written_path: Optional[Path] = None

                for year, y_start, y_end in year_slices:
                    yearly_path = self.output_dir / f"{year}{parquet_scope_suffix}.parquet"
                    station_windows: Dict[str, List[Tuple[pd.Timestamp, pd.Timestamp]]] = {}
                    existing_prev_path: Optional[Path] = None
                    new_tmp_path: Optional[Path] = None
                    is_incremental_delta = False
                    prior_cov_entry: Optional[Dict[str, Any]] = None

                    if (
                        not overwrite
                        and yearly_path.exists()
                        and parquet_layout == "yearly"
                        and not save_zarr
                    ):
                        if not self._is_readable_parquet(yearly_path):
                            logger.warning(
                                "Existing yearly TAHMO Parquet %s is corrupt or unreadable; rebuilding cleanly.",
                                yearly_path,
                            )
                            station_windows = {code: [(y_start, y_end)] for code in target_codes}
                        else:
                            cov_entry = self._load_yearly_coverage_entry(yearly_path.name)
                            scope_and_prov_ok = (
                                cov_entry is not None
                                and self._coverage_scope_matches(
                                    cov_entry,
                                    dataset=self.dataset,
                                    harmonize=effective_harmonize,
                                    integrate_radiation=integrate_radiation,
                                    include_quality_flags=effective_include_qf,
                                    bbox=parsed_bbox,
                                    variables=norm_req_vars,
                                )
                                and self._validate_yearly_parquet_provenance(
                                    yearly_path,
                                    expected_dataset=self.dataset,
                                    expected_harmonize=effective_harmonize,
                                    expected_integrate_radiation=integrate_radiation,
                                    expected_include_quality_flags=effective_include_qf,
                                )
                            )
                            if not incremental:
                                if scope_and_prov_ok and cov_entry is not None:
                                    covered_set = set(str(s) for s in (cov_entry.get("completed_stations") or [])) | set(
                                        str(s) for s in (cov_entry.get("empty_stations") or [])
                                    )
                                    failed_set = set(str(s) for s in (cov_entry.get("failed_stations") or []))
                                    exact_covered = covered_set == set(target_codes) and all(
                                        self._windows_match(
                                            self._get_station_covered_windows(cov_entry, code),
                                            [(y_start, y_end)],
                                        )
                                        for code in target_codes
                                    )
                                    if resume and not failed_set and exact_covered:
                                        logger.info(
                                            "Yearly TAHMO Parquet already matches requested stations and dates in manifest: %s",
                                            yearly_path,
                                        )
                                        results[str(year)] = yearly_path
                                        continue
                                    same_request_resume = (
                                        resume
                                        and bool(failed_set)
                                        and (covered_set | failed_set) == set(target_codes)
                                        and all(
                                            self._windows_match(
                                                self._get_station_covered_windows(cov_entry, code),
                                                [(y_start, y_end)],
                                            )
                                            for code in covered_set
                                        )
                                    )
                                    if same_request_resume:
                                        station_windows = {code: [(y_start, y_end)] for code in target_codes}
                                    else:
                                        raise FileExistsError(
                                            f"Yearly TAHMO Parquet already exists at {yearly_path} with different "
                                            "stations or date coverage than requested. Pass overwrite=True to replace it, "
                                            "incremental=True to top up missing deltas, or use a separate output_dir."
                                        )
                                else:
                                    raise FileExistsError(
                                        f"Yearly TAHMO Parquet already exists at {yearly_path} without matching "
                                        "manifest coverage/provenance. Pass overwrite=True to replace it, "
                                        "incremental=True to inspect and top up, or use a separate output_dir."
                                    )
                            elif scope_and_prov_ok and cov_entry is not None:
                                any_missing = False
                                for code in target_codes:
                                    cov_wins = self._get_station_covered_windows(cov_entry, code)
                                    if cov_wins:
                                        deltas = self._subtract_covered_windows(y_start, y_end, cov_wins)
                                    else:
                                        deltas = [(y_start, y_end)]
                                    station_windows[code] = deltas
                                    if deltas:
                                        any_missing = True

                                if not any_missing:
                                    logger.info(
                                        "Yearly TAHMO Parquet already covers requested dates and stations: %s",
                                        yearly_path,
                                    )
                                    results[str(year)] = yearly_path
                                    continue

                                is_incremental_delta = True
                                prior_cov_entry = cov_entry
                                existing_prev_path = yearly_path.with_name(
                                    f"{yearly_path.name}.{uuid.uuid4().hex}.prev"
                                )
                                shutil.copy2(yearly_path, existing_prev_path)
                            elif cov_entry is None:
                                logger.info(
                                    "No yearly_coverage manifest entry for %s; falling back to Parquet timestamp inspection.",
                                    yearly_path,
                                )
                                inspected = self._inspect_existing_yearly_parquet(
                                    yearly_path,
                                    expected_dataset=self.dataset,
                                    expected_harmonize=effective_harmonize,
                                    expected_integrate_radiation=integrate_radiation,
                                    expected_include_quality_flags=effective_include_qf,
                                )
                                if inspected is not None and self._yearly_parquet_has_variables(yearly_path, norm_req_vars):
                                    _, _, _, _, per_station_bounds = inspected
                                    any_missing = False
                                    for code in target_codes:
                                        if code in per_station_bounds:
                                            st_min, st_max = per_station_bounds[code]
                                            deltas = self._compute_missing_date_windows(y_start, y_end, st_min, st_max)
                                            station_windows[code] = deltas
                                            if deltas:
                                                any_missing = True
                                        else:
                                            station_windows[code] = [(y_start, y_end)]
                                            any_missing = True

                                    if not any_missing:
                                        logger.info(
                                            "Yearly TAHMO Parquet already covers requested dates and stations: %s",
                                            yearly_path,
                                        )
                                        results[str(year)] = yearly_path
                                        continue

                                    is_incremental_delta = True
                                    prior_cov_entry = self._build_yearly_coverage_entry(
                                        year=year,
                                        dataset=self.dataset,
                                        harmonize=effective_harmonize,
                                        integrate_radiation=integrate_radiation,
                                        include_quality_flags=effective_include_qf,
                                        bbox=parsed_bbox,
                                        variables=norm_req_vars,
                                        default_window=(y_start, y_end),
                                        completed_windows={
                                            st_id: [bounds] for st_id, bounds in per_station_bounds.items()
                                        },
                                        empty_windows={},
                                        failed_stations=[],
                                    )
                                    existing_prev_path = yearly_path.with_name(
                                        f"{yearly_path.name}.{uuid.uuid4().hex}.prev"
                                    )
                                    shutil.copy2(yearly_path, existing_prev_path)
                                else:
                                    logger.warning(
                                        "Existing yearly TAHMO Parquet %s is corrupt or mismatched; rebuilding cleanly.",
                                        yearly_path,
                                    )
                                    station_windows = {code: [(y_start, y_end)] for code in target_codes}
                            else:
                                logger.warning(
                                    "Existing yearly TAHMO Parquet %s is scope-mismatched; rebuilding cleanly.",
                                    yearly_path,
                                )
                                station_windows = {code: [(y_start, y_end)] for code in target_codes}
                    elif (
                        not overwrite
                        and not yearly_path.exists()
                        and parquet_layout == "yearly"
                        and not save_zarr
                        and (resume or incremental)
                    ):
                        cov_entry = self._load_yearly_coverage_entry(yearly_path.name)
                        if (
                            cov_entry is not None
                            and self._coverage_scope_matches(
                                cov_entry,
                                dataset=self.dataset,
                                harmonize=effective_harmonize,
                                integrate_radiation=integrate_radiation,
                                include_quality_flags=effective_include_qf,
                                bbox=parsed_bbox,
                                variables=norm_req_vars,
                            )
                            and not cov_entry.get("completed_stations")
                            and not cov_entry.get("failed_stations")
                        ):
                            if not incremental:
                                empty_set = set(str(s) for s in (cov_entry.get("empty_stations") or []))
                                exact_empty = empty_set == set(target_codes) and all(
                                    self._windows_match(
                                        self._get_station_covered_windows(cov_entry, code),
                                        [(y_start, y_end)],
                                    )
                                    for code in target_codes
                                )
                                if exact_empty:
                                    logger.info(
                                        "All stations for TAHMO %d are already recorded as empty in manifest.json; skipping.",
                                        year,
                                    )
                                    continue
                                station_windows = {code: [(y_start, y_end)] for code in target_codes}
                            else:
                                any_missing = False
                                for code in target_codes:
                                    cov_wins = self._get_station_covered_windows(cov_entry, code)
                                    if cov_wins:
                                        deltas = self._subtract_covered_windows(y_start, y_end, cov_wins)
                                    else:
                                        deltas = [(y_start, y_end)]
                                    station_windows[code] = deltas
                                    if deltas:
                                        any_missing = True
                                if not any_missing:
                                    logger.info(
                                        "All stations for TAHMO %d are already covered (empty) in manifest.json; skipping.",
                                        year,
                                    )
                                    continue
                                is_incremental_delta = True
                                prior_cov_entry = cov_entry
                        else:
                            station_windows = {code: [(y_start, y_end)] for code in target_codes}
                    else:
                        station_windows = {code: [(y_start, y_end)] for code in target_codes}

                    year_cache_params: Dict[str, Any] = {
                        "year": int(year),
                        "dataset": self.dataset,
                        "harmonize": effective_harmonize,
                        "integrate_radiation": integrate_radiation,
                        "include_quality_flags": effective_include_qf,
                        "variables": norm_short_vars,
                        "parquet_layout": "yearly_station_parts",
                    }
                    year_cache = self.create_cache(
                        self.output_dir,
                        request_params=year_cache_params,
                        resume=resume,
                        overwrite=overwrite,
                    )
                    if resume and not overwrite:
                        self._promote_legacy_year_cache_entries(
                            year_cache=year_cache,
                            year=year,
                            y_start=y_start,
                            y_end=y_end,
                            target_codes=target_codes,
                            station_windows=station_windows,
                            effective_harmonize=effective_harmonize,
                            integrate_radiation=integrate_radiation,
                            effective_include_qf=effective_include_qf,
                            norm_short_vars=norm_short_vars,
                        )

                    legacy_cache_dir = self.output_dir / ".station_cache" / str(year)
                    ys_str = y_start.strftime("%Y%m%d")
                    ye_str = y_end.strftime("%Y%m%d")

                    station_files: List[Tuple[str, Path]] = []
                    pending_codes: List[str] = []
                    cached_count = 0
                    fetched_count = 0
                    year_completed_windows: Dict[str, List[Tuple[pd.Timestamp, pd.Timestamp]]] = {}
                    year_empty_windows: Dict[str, List[Tuple[pd.Timestamp, pd.Timestamp]]] = {}
                    year_failed_codes: Set[str] = set()

                    try:
                        for code in target_codes:
                            windows_for_code = station_windows.get(code, [(y_start, y_end)])
                            if is_incremental_delta and not windows_for_code:
                                cached_count += 1
                                continue

                            win_keys = [
                                (w_s, w_e, self._build_station_window_cache_key(year, code, w_s, w_e))
                                for w_s, w_e in windows_for_code
                            ]
                            if win_keys and all(year_cache.is_done(wk) for _, _, wk in win_keys):
                                cached_count += 1
                                hit_data_wins: List[Tuple[pd.Timestamp, pd.Timestamp]] = []
                                hit_empty_wins: List[Tuple[pd.Timestamp, pd.Timestamp]] = []
                                for w_s, w_e, wk in win_keys:
                                    year_cache.record_hit(wk)
                                    cached_p = year_cache.get_path(wk)
                                    if cached_p is not None:
                                        hit_data_wins.append((w_s, w_e))
                                        if parquet_layout == "both" and not is_incremental_delta:
                                            st_path = self.output_dir / f"{code}_{ys_str}_{ye_str}{parquet_scope_suffix}.parquet"
                                            if not st_path.exists():
                                                atomic_write_file(cached_p.read_bytes(), st_path)
                                            station_files.append((code, st_path))
                                            results[f"{code}_{year}"] = st_path
                                        else:
                                            station_files.append((code, cached_p))
                                    else:
                                        hit_empty_wins.append((w_s, w_e))
                                if hit_data_wins:
                                    year_completed_windows.setdefault(code, []).extend(hit_data_wins + hit_empty_wins)
                                elif hit_empty_wins:
                                    year_empty_windows.setdefault(code, []).extend(hit_empty_wins)
                                continue

                            legacy_path = (
                                self.output_dir / f"{code}_{ys_str}_{ye_str}{parquet_scope_suffix}.parquet"
                                if parquet_layout == "both"
                                else legacy_cache_dir / f"{code}.parquet"
                            )
                            if (
                                not is_incremental_delta
                                and resume
                                and not overwrite
                                and legacy_path.exists()
                                and self._is_compatible_legacy_station_parquet(
                                    legacy_path,
                                    expected_dataset=self.dataset,
                                    expected_harmonize=effective_harmonize,
                                    expected_integrate_radiation=integrate_radiation,
                                    expected_include_quality_flags=effective_include_qf,
                                    req_vars=norm_req_vars,
                                )
                            ):
                                cached_count += 1
                                station_files.append((code, legacy_path))
                                year_completed_windows.setdefault(code, []).append((y_start, y_end))
                                if parquet_layout == "both":
                                    results[f"{code}_{year}"] = legacy_path
                                continue

                            pending_codes.append(code)

                        def _fetch_station_for_year(
                            code: str,
                        ) -> Tuple[
                            str,
                            List[Path],
                            List[Tuple[pd.Timestamp, pd.Timestamp]],
                            List[Tuple[pd.Timestamp, pd.Timestamp]],
                            Optional[str],
                        ]:
                            windows_to_fetch = station_windows.get(code, [(y_start, y_end)])
                            st_paths: List[Path] = []
                            st_data_wins: List[Tuple[pd.Timestamp, pd.Timestamp]] = []
                            st_empty_wins: List[Tuple[pd.Timestamp, pd.Timestamp]] = []
                            for w_s, w_e in windows_to_fetch:
                                win_key = self._build_station_window_cache_key(year, code, w_s, w_e)
                                if year_cache.is_done(win_key):
                                    year_cache.record_hit(win_key)
                                    cached_p = year_cache.get_path(win_key)
                                    if cached_p is not None:
                                        st_data_wins.append((w_s, w_e))
                                        if parquet_layout == "both" and not is_incremental_delta:
                                            st_path = self.output_dir / f"{code}_{ys_str}_{ye_str}{parquet_scope_suffix}.parquet"
                                            if not st_path.exists():
                                                atomic_write_file(cached_p.read_bytes(), st_path)
                                            st_paths.append(st_path)
                                        else:
                                            st_paths.append(cached_p)
                                    else:
                                        st_empty_wins.append((w_s, w_e))
                                    continue

                                try:
                                    df_win = self._extract_station(
                                        station_code=code,
                                        start_date=w_s,
                                        end_date=w_e,
                                        variables=norm_req_vars,
                                        harmonize=effective_harmonize,
                                        integrate_radiation=integrate_radiation,
                                        include_quality_flags=effective_include_qf,
                                        rate_limiter=rate_limiter,
                                    )
                                    if df_win.empty:
                                        logger.info("No data returned for station %s (%d).", code, year)
                                        year_cache.mark_empty(win_key)
                                        st_empty_wins.append((w_s, w_e))
                                        continue

                                    semi_df = self._station_df_to_semi_wide(
                                        df_win, code, integrate_radiation=integrate_radiation
                                    )
                                    del df_win
                                    if semi_df.empty:
                                        logger.info("No data returned for station %s (%d).", code, year)
                                        year_cache.mark_empty(win_key)
                                        st_empty_wins.append((w_s, w_e))
                                        continue

                                    cached_p = year_cache.save_parquet(win_key, semi_df)
                                    st_data_wins.append((w_s, w_e))
                                    if parquet_layout == "both" and not is_incremental_delta:
                                        st_path = self.output_dir / f"{code}_{ys_str}_{ye_str}{parquet_scope_suffix}.parquet"
                                        atomic_write_parquet(semi_df, st_path, index=False)
                                        st_paths.append(st_path)
                                    else:
                                        st_paths.append(cached_p)
                                    del semi_df
                                    gc.collect()
                                except (CredentialsError, requests.exceptions.SSLError, ssl.SSLError):
                                    raise
                                except Exception as e:
                                    logger.error("Failed to extract station %s (%d): %s", code, year, e)
                                    year_cache.mark_failed(win_key, e)
                                    return code, st_paths, st_data_wins, st_empty_wins, str(e)

                            return code, st_paths, st_data_wins, st_empty_wins, None

                        def _record_station_outcome(
                            code: str,
                            st_paths: List[Path],
                            st_data_wins: List[Tuple[pd.Timestamp, pd.Timestamp]],
                            st_empty_wins: List[Tuple[pd.Timestamp, pd.Timestamp]],
                            err_msg: Optional[str],
                        ) -> None:
                            for p in st_paths:
                                station_files.append((code, p))
                                if parquet_layout == "both" and not is_incremental_delta:
                                    results[f"{code}_{year}"] = p
                            if st_data_wins:
                                year_completed_windows.setdefault(code, []).extend(st_data_wins + st_empty_wins)
                            elif st_empty_wins and err_msg is None:
                                year_empty_windows.setdefault(code, []).extend(st_empty_wins)
                            if err_msg is not None:
                                self.failed_stations[code] = err_msg
                                year_failed_codes.add(code)

                        with self.progress_bar(
                            total=len(target_codes),
                            initial=cached_count,
                            unit="station",
                            desc=f"TAHMO {year}",
                            show_progress=show_progress,
                        ) as pbar:
                            if effective_workers and effective_workers > 1 and len(pending_codes) > 1:
                                with concurrent.futures.ThreadPoolExecutor(max_workers=effective_workers) as executor:
                                    futures = {executor.submit(_fetch_station_for_year, c): c for c in pending_codes}
                                    try:
                                        for fut in concurrent.futures.as_completed(futures):
                                            code, st_paths, st_data_wins, st_empty_wins, err_msg = fut.result()
                                            fetched_count += 1
                                            _record_station_outcome(
                                                code, st_paths, st_data_wins, st_empty_wins, err_msg
                                            )
                                            pbar.set_postfix(cached=cached_count, fetched=fetched_count)
                                            pbar.update(1)
                                    except (CredentialsError, requests.exceptions.SSLError, ssl.SSLError):
                                        for pending_fut in futures:
                                            pending_fut.cancel()
                                        raise
                            else:
                                for code in pending_codes:
                                    code, st_paths, st_data_wins, st_empty_wins, err_msg = _fetch_station_for_year(code)
                                    fetched_count += 1
                                    _record_station_outcome(
                                        code, st_paths, st_data_wins, st_empty_wins, err_msg
                                    )
                                    pbar.set_postfix(cached=cached_count, fetched=fetched_count)
                                    pbar.update(1)

                        station_files.sort(key=lambda item: item[0])
                        all_station_files.extend(station_files)
                        if existing_prev_path is not None and existing_prev_path.exists():
                            if station_files:
                                new_tmp_path = yearly_path.with_name(f"{yearly_path.name}.{uuid.uuid4().hex}.new")
                                written_new = self._write_yearly_parquet_streaming(
                                    station_files,
                                    new_tmp_path,
                                    dataset_tier=self.dataset,
                                    harmonize=effective_harmonize,
                                    integrate_radiation=integrate_radiation,
                                    include_quality_flags=effective_include_qf,
                                )
                                merge_inputs = (
                                    [written_new, existing_prev_path]
                                    if written_new is not None
                                    else [existing_prev_path]
                                )
                                written_year = stream_merge_parquet(merge_inputs, yearly_path, delete_inputs=True)
                            else:
                                os.replace(existing_prev_path, yearly_path)
                                written_year = yearly_path
                        else:
                            written_year = self._write_yearly_parquet_streaming(
                                station_files,
                                yearly_path,
                                dataset_tier=self.dataset,
                                harmonize=effective_harmonize,
                                integrate_radiation=integrate_radiation,
                                include_quality_flags=effective_include_qf,
                            )

                        if written_year is not None:
                            results[str(year)] = written_year
                            logger.info("Compiled yearly TAHMO Parquet (%d stations): %s", len(station_files), written_year)
                            cov_record = self._build_yearly_coverage_entry(
                                year=year,
                                dataset=self.dataset,
                                harmonize=effective_harmonize,
                                integrate_radiation=integrate_radiation,
                                include_quality_flags=effective_include_qf,
                                bbox=parsed_bbox,
                                variables=norm_req_vars,
                                default_window=(y_start, y_end),
                                completed_windows=year_completed_windows,
                                empty_windows=year_empty_windows,
                                failed_stations=sorted(year_failed_codes),
                                prior_entry=prior_cov_entry if is_incremental_delta else None,
                            )
                            year_artifacts: Dict[str, Path] = {str(year): written_year}
                            if parquet_layout == "both":
                                for rk, rv in results.items():
                                    if rk.endswith(f"_{year}") and isinstance(rv, (Path, str)):
                                        year_artifacts[str(rk)] = Path(rv)
                            self._update_extraction_manifest(
                                artifacts=year_artifacts,
                                yearly_coverage={yearly_path.name: cov_record},
                                start_date=y_start,
                                end_date=y_end,
                                variables=norm_req_vars,
                                stations=target_codes if norm_stations is not None else None,
                                harmonize=effective_harmonize,
                                integrate_radiation=integrate_radiation,
                                include_quality_flags=effective_include_qf,
                            )
                        elif year_empty_windows or year_failed_codes:
                            cov_record = self._build_yearly_coverage_entry(
                                year=year,
                                dataset=self.dataset,
                                harmonize=effective_harmonize,
                                integrate_radiation=integrate_radiation,
                                include_quality_flags=effective_include_qf,
                                bbox=parsed_bbox,
                                variables=norm_req_vars,
                                default_window=(y_start, y_end),
                                completed_windows=year_completed_windows,
                                empty_windows=year_empty_windows,
                                failed_stations=sorted(year_failed_codes),
                                prior_entry=prior_cov_entry if is_incremental_delta else None,
                            )
                            self._update_extraction_manifest(
                                artifacts={},
                                yearly_coverage={yearly_path.name: cov_record},
                                start_date=y_start,
                                end_date=y_end,
                                variables=norm_req_vars,
                                stations=target_codes if norm_stations is not None else None,
                                harmonize=effective_harmonize,
                                integrate_radiation=integrate_radiation,
                                include_quality_flags=effective_include_qf,
                            )

                        if save_zarr or (written_year is None and not (year_empty_windows or year_failed_codes)):
                            deferred_year_caches.append(year_cache)
                        elif not effective_keep_cache:
                            year_cache.cleanup(keep_on_failure=True)
                    except BaseException:
                        if existing_prev_path is not None and existing_prev_path.exists():
                            if not yearly_path.exists():
                                try:
                                    os.replace(existing_prev_path, yearly_path)
                                except OSError:
                                    pass
                        raise
                    finally:
                        if new_tmp_path is not None and new_tmp_path.exists():
                            try:
                                new_tmp_path.unlink(missing_ok=True)
                            except OSError:
                                pass
                        if existing_prev_path is not None and existing_prev_path.exists():
                            try:
                                existing_prev_path.unlink(missing_ok=True)
                            except OSError:
                                pass

                if save_zarr and all_station_files:
                    name = zarr_name or f"tahmo_stations_{s_str}_{e_str}_{req_hash}.zarr"
                    zarr_path = self.output_dir / name
                    written_zarr = self._write_zarr_ordinal_slots(
                        zarr_path,
                        station_files=all_station_files,
                        integrate_radiation=integrate_radiation,
                        dataset_tier=self.dataset,
                        include_quality_flags=effective_include_qf,
                    )
                    if written_zarr is not None:
                        results["_zarr"] = written_zarr
                        zarr_written_path = written_zarr
                        logger.info("Compiled multi-station TAHMO Zarr store (ordinal slots): %s", written_zarr)

                if zarr_written_path is not None:
                    self._update_extraction_manifest(
                        artifacts={"_zarr": zarr_written_path},
                        start_date=s_dt,
                        end_date=e_dt,
                        variables=norm_req_vars,
                        stations=target_codes if norm_stations is not None else None,
                        harmonize=effective_harmonize,
                        integrate_radiation=integrate_radiation,
                        include_quality_flags=effective_include_qf,
                    )

                if not effective_keep_cache:
                    for yc in deferred_year_caches:
                        yc.cleanup(keep_on_failure=True)
            else:
                cache = self.create_cache(
                    self.output_dir,
                    request_params=req_params,
                    resume=resume,
                    overwrite=overwrite,
                )
                pending_codes = []
                cached_count = 0
                fetched_count = 0

                for code in target_codes:
                    parquet_path = self.output_dir / f"{code}_{s_str}_{e_str}{parquet_scope_suffix}.parquet"
                    if cache.is_done(code):
                        cache.record_hit(code)
                        cached_count += 1
                        cached_p = cache.get_path(code)
                        if cached_p is not None:
                            if save_parquet:
                                if not parquet_path.exists() or overwrite:
                                    atomic_write_file(cached_p.read_bytes(), parquet_path)
                                results[code] = parquet_path
                                if save_zarr:
                                    dataframes[code] = self._restore_station_time_index(cache.load_parquet(code))
                            else:
                                df_cached = self._restore_station_time_index(cache.load_parquet(code))
                                results[code] = df_cached
                                if save_zarr:
                                    dataframes[code] = df_cached
                        continue

                    if save_parquet and resume and not overwrite and parquet_path.exists() and not save_zarr:
                        # Only reuse existing station Parquet when provenance hash matches current request
                        matches_prov = False
                        try:
                            import pyarrow.parquet as pq

                            st_meta = pq.read_schema(parquet_path).metadata or {}
                            if st_meta.get(b"mw_request_hash", b"").decode("utf-8", errors="ignore") == cache.request_hash:
                                matches_prov = True
                        except Exception:
                            matches_prov = False
                        if matches_prov:
                            logger.info("Station %s already extracted: %s", code, parquet_path)
                            cached_count += 1
                            results[code] = parquet_path
                            continue

                    pending_codes.append(code)

                def _fetch_single_station(code: str) -> Tuple[str, Optional[pd.DataFrame], Optional[Path]]:
                    parquet_path = self.output_dir / f"{code}_{s_str}_{e_str}{parquet_scope_suffix}.parquet"
                    try:
                        df = self._extract_station(
                            station_code=code,
                            start_date=start_date,
                            end_date=end_date,
                            variables=norm_req_vars,
                            harmonize=effective_harmonize,
                            integrate_radiation=integrate_radiation,
                            include_quality_flags=effective_include_qf,
                            rate_limiter=rate_limiter,
                        )
                        if df.empty:
                            logger.info("No data returned for station %s.", code)
                            cache.mark_empty(code)
                            return code, None, None

                        out_df = df.rename_axis("time").reset_index()
                        cache.save_parquet(code, out_df)
                        saved_p = None
                        if save_parquet:
                            import pyarrow as pa
                            import pyarrow.parquet as pq

                            tbl = pa.Table.from_pandas(out_df, preserve_index=False)
                            existing_meta = tbl.schema.metadata or {}
                            merged_meta = {
                                **existing_meta,
                                b"mw_request_hash": cache.request_hash.encode("utf-8"),
                                b"mw_dataset": str(self.dataset).encode("utf-8"),
                                b"mw_harmonize": str(bool(effective_harmonize)).encode("utf-8"),
                                b"mw_integrate_radiation": str(bool(integrate_radiation)).encode("utf-8"),
                                b"mw_include_quality_flags": str(bool(effective_include_qf)).encode("utf-8"),
                            }
                            tbl = tbl.replace_schema_metadata(merged_meta)
                            atomic_write_file(lambda tmp: pq.write_table(tbl, tmp), parquet_path)
                            saved_p = parquet_path
                            if not save_zarr:
                                del df
                                gc.collect()
                                return code, None, saved_p
                        return code, df, saved_p
                    except (CredentialsError, requests.exceptions.SSLError, ssl.SSLError):
                        raise
                    except Exception as e:
                        logger.error("Failed to extract station %s: %s", code, e)
                        self.failed_stations[code] = str(e)
                        cache.mark_failed(code, e)
                        return code, None, None

                with self.progress_bar(
                    total=len(target_codes),
                    initial=cached_count,
                    unit="station",
                    show_progress=show_progress,
                ) as pbar:
                    if effective_workers and effective_workers > 1 and len(pending_codes) > 1:
                        with concurrent.futures.ThreadPoolExecutor(max_workers=effective_workers) as executor:
                            futures = {executor.submit(_fetch_single_station, c): c for c in pending_codes}
                            try:
                                for fut in concurrent.futures.as_completed(futures):
                                    code, df, p = fut.result()
                                    fetched_count += 1
                                    if save_zarr and df is not None:
                                        dataframes[code] = df
                                    if p is not None:
                                        results[code] = p
                                    elif df is not None and not save_parquet:
                                        results[code] = df
                                    pbar.set_postfix(cached=cached_count, fetched=fetched_count)
                                    pbar.update(1)
                            except (CredentialsError, requests.exceptions.SSLError, ssl.SSLError):
                                for pending_fut in futures:
                                    pending_fut.cancel()
                                raise
                    else:
                        for code in pending_codes:
                            code, df, p = _fetch_single_station(code)
                            fetched_count += 1
                            if save_zarr and df is not None:
                                dataframes[code] = df
                            if p is not None:
                                results[code] = p
                            elif df is not None and not save_parquet:
                                results[code] = df
                            pbar.set_postfix(cached=cached_count, fetched=fetched_count)
                            pbar.update(1)

                if save_zarr and dataframes:
                    name = zarr_name or f"tahmo_stations_{s_str}_{e_str}_{req_hash}.zarr"
                    zarr_path = self.output_dir / name
                    written_zarr = self._write_zarr_ordinal_slots(
                        zarr_path,
                        dataframes=dataframes,
                        integrate_radiation=integrate_radiation,
                        dataset_tier=self.dataset,
                        include_quality_flags=effective_include_qf,
                    )
                    if written_zarr is not None:
                        results["_zarr"] = written_zarr
                        logger.info("Compiled multi-station TAHMO Zarr store (ordinal slots): %s", written_zarr)

                if save_parquet or save_zarr:
                    disk_artifacts = {
                        str(k): Path(v)
                        for k, v in results.items()
                        if isinstance(v, (Path, str))
                    }
                    if disk_artifacts:
                        self._update_extraction_manifest(
                            artifacts=disk_artifacts,
                            start_date=s_dt,
                            end_date=e_dt,
                            variables=norm_req_vars,
                            stations=target_codes if norm_stations is not None else None,
                            harmonize=effective_harmonize,
                            integrate_radiation=integrate_radiation,
                            include_quality_flags=effective_include_qf,
                        )

                if not effective_keep_cache:
                    cache.cleanup(keep_on_failure=True)
        finally:
            self.close()

        return results


TAHMO_SPEC = TAHMOExtractor.source_spec
