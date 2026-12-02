import concurrent.futures
import difflib
import gc
import inspect
import logging
import os
import re
import shutil
import sys
import warnings
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any, Callable, ClassVar, Dict, List, Literal, Optional, Sequence, Set, Tuple, Type, Union

try:
    import dask
except ImportError:
    dask = None  # type: ignore[assignment]

try:
    from dask.diagnostics import ProgressBar
except ImportError:
    ProgressBar = None  # type: ignore[assignment]

import fsspec
import numpy as np
import pandas as pd
from tqdm import tqdm
import xarray as xr

from .extract.apis.base import (
    AFRICA_BBOX,
    EAST_AFRICA_BBOX,
    EASTERN_AFRICA_BBOX,
    EAST_AFRICA_COUNTRIES,
    EASTERN_AFRICA_COUNTRIES,
    ExtractionEstimate,
    SpatialBoundingBox,
    allocate_worker_budget,
    clamp_max_workers,
    enforce_wgs84_crs,
    estimate_extraction,
    find_spatial_dimensions,
    is_eastern_africa_country,
    parse_date_bounds,
    parse_spatial_bbox,
    parse_utc_naive,
    slice_bbox_lon_aware,
)
from .extract.apis.credentials import get_hf_token
from .extract.apis.registry import SourceRegistry, normalize_source_name
from .extract.apis.resilience import (
    append_to_zarr,
    atomic_write_file,
    atomic_write_parquet,
    atomic_write_zarr,
    compute_missing_zarr_windows,
    inspect_zarr_coverage,
    retry_with_backoff,
)
from .extract.apis.storage import (
    MetadataCatalogWriter,
    PathResolver,
    canonicalize_station_columns,
    resolve_data_root,
)
from .extract.apis.units import (
    CANONICAL_UNITS,
    canonicalize_variable_name as _units_canonicalize_variable_name,
    convert_dataframe_units,
    convert_dataset_units,
    get_aggregation_method,
    mask_sentinel_values,
    resolve_variable_spec,
)
from .rechunker import DEFAULT_TIME_CHUNKS, get_zarr_encoding, rechunk_dataset

logger = logging.getLogger(__name__)

__all__ = [
    "MasharikiWeatherDataset",
    "ObservationDataFrame",
    "StationList",
    "ParameterList",
    "df_add_missing_columns",
    "extract_stations",
    "extract_gridded",
    "pull_station_data",
    "pull_gridded_data",
    "pull_weather_data",
    "SOURCE_SUPPORTED_VARIABLES",
    "AFRICA_BBOX",
    "EAST_AFRICA_BBOX",
    "EASTERN_AFRICA_BBOX",
    "EAST_AFRICA_COUNTRIES",
    "EASTERN_AFRICA_COUNTRIES",
    "SpatialBoundingBox",
    "is_eastern_africa_country",
    "parse_spatial_bbox",
]

# Canonical meteorological variable lexicon and bidirectional cross-source harmonization
CANONICAL_VARIABLE_METADATA: Dict[str, Dict[str, Any]] = {
    "2m_temperature": {
        "standard_name": "air_temperature",
        "units": "degC",
        "physical_type": "PHYSICAL",
        "resampling_method": "mean",
        "description": "Near-surface dry air temperature at 2 meters",
        "aliases": ["temperature", "temperature_2m", "temp", "te", "2t", "t2m", "air_temperature"],
    },
    "2m_dewpoint_temperature": {
        "standard_name": "dew_point_temperature",
        "units": "degC",
        "physical_type": "PHYSICAL",
        "resampling_method": "mean",
        "description": "Near-surface dewpoint temperature at 2 meters",
        "aliases": ["td", "dewpoint", "dewpoint_temperature", "2d", "d2m", "dew_point_temperature"],
    },
    "10m_u_component_of_wind": {
        "standard_name": "eastward_wind",
        "units": "m s**-1",
        "physical_type": "PHYSICAL",
        "resampling_method": "mean",
        "description": "Zonal 10m wind velocity",
        "aliases": ["u10", "10u"],
    },
    "10m_v_component_of_wind": {
        "standard_name": "northward_wind",
        "units": "m s**-1",
        "physical_type": "PHYSICAL",
        "resampling_method": "mean",
        "description": "Meridional 10m wind velocity",
        "aliases": ["v10", "10v"],
    },
    "wind_speed": {
        "standard_name": "wind_speed",
        "units": "m s**-1",
        "physical_type": "PHYSICAL",
        "resampling_method": "mean",
        "description": "Scalar horizontal wind speed",
        "aliases": ["ws", "wind_velocity"],
    },
    "wind_from_direction": {
        "standard_name": "wind_from_direction",
        "units": "degrees",
        "physical_type": "PHYSICAL",
        "resampling_method": "mean",
        "description": "Meteorological wind origin direction (0-360)",
        "aliases": ["wd", "wind_direction"],
    },
    "surface_pressure": {
        "standard_name": "surface_air_pressure",
        "units": "Pa",
        "physical_type": "PHYSICAL",
        "resampling_method": "mean",
        "description": "Barometric surface pressure",
        "aliases": ["sp", "ap", "pres", "pressure", "air_pressure"],
    },
    "mean_sea_level_pressure": {
        "standard_name": "air_pressure_at_mean_sea_level",
        "units": "Pa",
        "physical_type": "PHYSICAL",
        "resampling_method": "mean",
        "description": "Barometric mean sea level pressure",
        "aliases": ["msl", "air_pressure_at_sea_level"],
    },
    "relative_humidity": {
        "standard_name": "relative_humidity",
        "units": "%",
        "physical_type": "PHYSICAL",
        "resampling_method": "mean",
        "description": "Near-surface relative humidity",
        "aliases": ["rh"],
    },
    "total_precipitation": {
        "standard_name": "precipitation_amount",
        "units": "mm",
        "physical_type": "PRECIPITATION",
        "resampling_method": "sum",
        "description": "Cumulative total precipitation",
        "aliases": ["precipitation", "precip", "prcp", "pr", "tp", "precipitation_amount", "accumulated_precipitation"],
    },
    "precipitation_rate": {
        "standard_name": "rainfall_rate",
        "units": "mm h-1",
        "physical_type": "PRECIPITATION",
        "resampling_method": "mean",
        "description": "Instantaneous or step-averaged liquid precipitation rate",
        "aliases": ["rn", "rain_rate", "rainfall_rate", "precip_rate", "precipitation_intensity", "precipitationcal"],
    },
    "convective_precipitation": {
        "standard_name": "convective_precipitation_amount",
        "units": "mm",
        "physical_type": "PRECIPITATION",
        "resampling_method": "sum",
        "description": "Convective precipitation amount",
        "aliases": ["convective_precip", "convective_precipitation"],
    },
    "cumulative_precipitation": {
        "standard_name": "precipitation_amount",
        "units": "mm",
        "physical_type": "PRECIPITATION",
        "resampling_method": "sum",
        "description": "Cumulative precipitation depth measured by rain gauge or acoustic disdrometer",
        "aliases": ["cp", "cumulative_precip", "cumulative_precipitation"],
    },
    "rainfall_amount": {
        "standard_name": "rainfall_amount",
        "units": "mm",
        "physical_type": "PRECIPITATION",
        "resampling_method": "sum",
        "description": "Accumulated liquid rainfall volume equivalent per unit surface area",
        "aliases": ["rainfall", "rainfall_amount"],
    },
    "precipitation_drop_count": {
        "standard_name": "number_of_precipitation_drops",
        "units": "count",
        "physical_type": "PRECIPITATION",
        "resampling_method": "sum",
        "description": "Total count of individual raindrop impacts registered by the acoustic disdrometer diaphragm",
        "aliases": ["pd", "drop_count", "precipitation_drop_count"],
    },
    "tipping_bucket_tip_count": {
        "standard_name": "number_of_rain_gauge_tips",
        "units": "count",
        "physical_type": "PRECIPITATION",
        "resampling_method": "sum",
        "description": "Total mechanical tip switch closure count recorded by an auxiliary tipping-bucket rain gauge",
        "aliases": ["pt", "tip_count", "tipping_bucket_tip_count"],
    },
    "wind_speed_of_gust": {
        "standard_name": "wind_speed_of_gust",
        "units": "m s**-1",
        "physical_type": "PHYSICAL",
        "resampling_method": "max",
        "description": "Peak instantaneous horizontal wind gust velocity recorded over the measurement interval",
        "aliases": ["wg", "wind_gust", "gust", "wind_speed_of_gust"],
    },
    "vapor_pressure": {
        "standard_name": "water_vapor_partial_pressure_in_air",
        "units": "Pa",
        "physical_type": "PHYSICAL",
        "resampling_method": "mean",
        "description": "Actual partial pressure of water vapor in air derived from air temperature and relative humidity",
        "aliases": ["vp", "vapor_pressure", "vapour_pressure"],
    },
    "water_depth": {
        "standard_name": "depth",
        "units": "m",
        "physical_type": "HYDROLOGICAL",
        "resampling_method": "mean",
        "description": "Depth of water column above pressure sensor datum or river channel bed",
        "aliases": ["dw", "water_depth"],
    },
    "water_level": {
        "standard_name": "water_surface_height_above_reference_datum",
        "units": "m",
        "physical_type": "HYDROLOGICAL",
        "resampling_method": "mean",
        "description": "Surface elevation or stage of stream, lake, or borehole water relative to local reference datum",
        "aliases": ["wl", "water_level"],
    },
    "water_volume_transport_in_river": {
        "standard_name": "water_volume_transport_in_river_channel",
        "units": "m**3 s**-1",
        "physical_type": "HYDROLOGICAL",
        "resampling_method": "mean",
        "description": "Volumetric water discharge streamflow rate transported through river channel cross-section",
        "aliases": ["wq", "discharge", "water_discharge", "water_volume_transport_in_river"],
    },
    "water_velocity": {
        "standard_name": "water_velocity",
        "units": "m s**-1",
        "physical_type": "HYDROLOGICAL",
        "resampling_method": "mean",
        "description": "Surface or cross-sectional average velocity of flowing water in stream or irrigation channel",
        "aliases": ["wv", "water_velocity"],
    },
    "soil_matric_potential": {
        "standard_name": "soil_water_potential",
        "units": "kPa",
        "physical_type": "HYDROLOGICAL",
        "resampling_method": "mean",
        "description": "Soil water matric potential (suction) measuring pore water capillary tension",
        "aliases": ["mp", "matric_potential", "soil_matric_potential"],
    },
    "soil_moisture": {
        "standard_name": "volume_fraction_of_water_in_soil",
        "units": "m**3 m**-3",
        "physical_type": "HYDROLOGICAL",
        "resampling_method": "mean",
        "description": "Volumetric soil moisture water content (VWC) fraction",
        "aliases": ["sm", "soil_moisture", "vwc", "volumetric_soil_moisture"],
    },
    "volumetric_soil_moisture": {
        "standard_name": "volume_fraction_of_water_in_soil",
        "units": "m**3 m**-3",
        "physical_type": "HYDROLOGICAL",
        "resampling_method": "mean",
        "description": "Volumetric soil moisture water content (VWC) fraction",
        "aliases": ["volumetric_soil_moisture"],
    },
    "soil_electrical_conductivity": {
        "standard_name": "soil_electrical_conductivity",
        "units": "mS cm-1",
        "physical_type": "ELECTRICAL",
        "resampling_method": "mean",
        "description": "Bulk apparent electrical conductivity of the bulk soil matrix",
        "aliases": ["ec", "soil_electrical_conductivity"],
    },
    "water_electrical_conductivity": {
        "standard_name": "sea_water_electrical_conductivity",
        "units": "mS cm-1",
        "physical_type": "ELECTRICAL",
        "resampling_method": "mean",
        "description": "Aqueous electrical conductivity of surface water, streamflow, or pore solution",
        "aliases": ["ew", "water_electrical_conductivity"],
    },
    "pore_water_electrical_conductivity": {
        "standard_name": "soil_pore_water_electrical_conductivity",
        "units": "mS cm-1",
        "physical_type": "ELECTRICAL",
        "resampling_method": "mean",
        "description": "Electrical conductivity of soil pore water solution calculated via dielectric permittivity",
        "aliases": ["pw", "pore_water_electrical_conductivity"],
    },
    "sunshine_duration": {
        "standard_name": "sunshine_duration",
        "units": "s",
        "physical_type": "RADIATION",
        "resampling_method": "sum",
        "description": "Duration during which direct normal solar irradiance equals or exceeds the WMO threshold of 120 W m-2",
        "aliases": ["sd", "sunshine_duration"],
    },
    "uv_index": {
        "standard_name": "ultraviolet_index",
        "units": "1",
        "physical_type": "RADIATION",
        "resampling_method": "mean",
        "description": "Solar erythemal ultraviolet radiation index (UV index) weighted by human skin erythema action spectrum",
        "aliases": ["uv", "uv_index", "ultraviolet_radiation", "ultraviolet_index"],
    },
    "ultraviolet_radiation": {
        "standard_name": "ultraviolet_index",
        "units": "1",
        "physical_type": "RADIATION",
        "resampling_method": "mean",
        "description": "Solar erythemal ultraviolet radiation index (UV index) weighted by human skin erythema action spectrum",
        "aliases": ["ultraviolet_radiation"],
    },
    "canopy_temperature": {
        "standard_name": "surface_temperature",
        "units": "degC",
        "physical_type": "PHYSICAL",
        "resampling_method": "mean",
        "description": "Vegetation canopy or surface skin radiative temperature measured by infrared radiometer or thermocouple",
        "aliases": ["tc", "canopy_temperature"],
    },
    "temperature_probe": {
        "standard_name": "temperature",
        "units": "degC",
        "physical_type": "PHYSICAL",
        "resampling_method": "mean",
        "description": "Auxiliary temperature measured by external contact probe (e.g. soil temperature or pan water probe)",
        "aliases": ["temperature_probe", "precipitation_temperature"],
    },
    "relative_humidity_sensor_temperature": {
        "standard_name": "temperature",
        "units": "degC",
        "physical_type": "DIAGNOSTIC",
        "resampling_method": "mean",
        "description": "Internal cavity temperature of the capacitive relative humidity sensor for thermal compensation",
        "aliases": ["ht", "relative_humidity_sensor_temperature"],
    },
    "logger_internal_temperature": {
        "standard_name": "temperature",
        "units": "degC",
        "physical_type": "DIAGNOSTIC",
        "resampling_method": "mean",
        "description": "Internal printed circuit board (PCB) temperature of the station data logger",
        "aliases": ["lt", "logger_temperature", "logger_internal_temperature"],
    },
    "logger_internal_pressure": {
        "standard_name": "air_pressure",
        "units": "Pa",
        "physical_type": "DIAGNOSTIC",
        "resampling_method": "mean",
        "description": "Internal barometric reference pressure within the data logger enclosure",
        "aliases": ["lp", "logger_pressure", "logger_internal_pressure"],
    },
    "logger_battery_voltage": {
        "standard_name": "battery_voltage",
        "units": "V",
        "physical_type": "DIAGNOSTIC",
        "resampling_method": "mean",
        "description": "Station data logger battery supply terminal voltage diagnostic",
        "aliases": ["lb", "battery_voltage", "logger_battery_voltage"],
    },
    "lightning_strike_count": {
        "standard_name": "number_of_lightning_discharges",
        "units": "count",
        "physical_type": "PHYSICAL",
        "resampling_method": "sum",
        "description": "Total number of cloud-to-ground and intra-cloud lightning strike discharge events",
        "aliases": ["le", "lightning_strikes", "lightning_strike_count"],
    },
    "lightning_average_distance": {
        "standard_name": "lightning_distance",
        "units": "km",
        "physical_type": "PHYSICAL",
        "resampling_method": "mean",
        "description": "Estimated average radial distance to detected lightning discharge events",
        "aliases": ["ld", "lightning_distance", "lightning_average_distance"],
    },
    "large_scale_precipitation": {
        "standard_name": "large_scale_precipitation_amount",
        "units": "mm",
        "physical_type": "PRECIPITATION",
        "resampling_method": "sum",
        "description": "Stratiform large scale precipitation amount",
        "aliases": ["lsp"],
    },
    "surface_solar_radiation_downwards": {
        "standard_name": "surface_downwelling_shortwave_flux_in_air",
        "units": "J m**-2",
        "physical_type": "FLUX",
        "resampling_method": "sum",
        "description": "Time-integrated downwelling surface solar radiation energy",
        "aliases": ["ssrd", "solar_radiation_accumulated"],
    },
    "surface_downwelling_shortwave_flux": {
        "standard_name": "surface_downwelling_shortwave_flux_in_air",
        "units": "W m**-2",
        "physical_type": "RADIATION",
        "resampling_method": "mean",
        "description": "Instantaneous or step-mean downwelling shortwave solar irradiance",
        "aliases": ["sr", "rad", "solar_radiation", "ghi", "shortwave_radiation"],
    },
    "total_cloud_cover": {
        "standard_name": "cloud_area_fraction",
        "units": "1",
        "physical_type": "PHYSICAL",
        "resampling_method": "mean",
        "description": "Total fractional cloud cover",
        "aliases": ["tcc"],
    },
    "convective_available_potential_energy": {
        "standard_name": "atmosphere_convective_available_potential_energy",
        "units": "J kg**-1",
        "physical_type": "PHYSICAL",
        "resampling_method": "mean",
        "description": "Convective available potential energy",
        "aliases": ["cape"],
    },
    "convective_inhibition": {
        "standard_name": "atmosphere_convective_inhibition",
        "units": "J kg**-1",
        "physical_type": "PHYSICAL",
        "resampling_method": "mean",
        "description": "Convective inhibition",
        "aliases": ["cin"],
    },
}

# Register TAHMO canonical synonyms into CANONICAL_VARIABLE_METADATA for direct cross-resolution
TAHMO_CANONICAL_SYNONYMS: Dict[str, str] = {
    "electrical_conductivity": "soil_electrical_conductivity",
    "humidity_sensor_temperature": "relative_humidity_sensor_temperature",
    "lightning_distance": "lightning_average_distance",
    "logger_pressure": "logger_internal_pressure",
    "logger_temperature": "logger_internal_temperature",
    "matric_potential": "soil_matric_potential",
    "precipitation_tip_count": "tipping_bucket_tip_count",
    "permittivity_pore_water": "pore_water_electrical_conductivity",
    "rain_rate": "precipitation_rate",
    "precipitation_temperature": "temperature_probe",
    "water_discharge": "water_volume_transport_in_river",
}
for syn_name, target_canon in TAHMO_CANONICAL_SYNONYMS.items():
    if target_canon in CANONICAL_VARIABLE_METADATA and syn_name not in CANONICAL_VARIABLE_METADATA:
        syn_meta = dict(CANONICAL_VARIABLE_METADATA[target_canon])
        syn_aliases = list(syn_meta.get("aliases", []))
        if syn_name not in syn_aliases:
            syn_aliases.append(syn_name)
        syn_meta["aliases"] = syn_aliases
        CANONICAL_VARIABLE_METADATA[syn_name] = syn_meta

ALIAS_TO_CANONICAL: Dict[str, str] = {}
for canon_var, meta_info in CANONICAL_VARIABLE_METADATA.items():
    if canon_var.lower() not in ALIAS_TO_CANONICAL:
        ALIAS_TO_CANONICAL[canon_var.lower()] = canon_var
    for a in meta_info["aliases"]:
        if a.lower() not in ALIAS_TO_CANONICAL:
            ALIAS_TO_CANONICAL[a.lower()] = canon_var

# Explicit canonical consistency overrides aligned with units.py / registry.py (MW-02, MW-32)
ALIAS_TO_CANONICAL["sm"] = "soil_moisture"
ALIAS_TO_CANONICAL["soil_moisture"] = "soil_moisture"
ALIAS_TO_CANONICAL["volumetric_soil_moisture"] = "soil_moisture"
ALIAS_TO_CANONICAL["vwc"] = "soil_moisture"
ALIAS_TO_CANONICAL["uv"] = "uv_index"
ALIAS_TO_CANONICAL["uv_index"] = "uv_index"
ALIAS_TO_CANONICAL["rn"] = "precipitation_rate"
ALIAS_TO_CANONICAL["rain_rate"] = "precipitation_rate"
ALIAS_TO_CANONICAL["sr"] = "surface_downwelling_shortwave_flux"
ALIAS_TO_CANONICAL["rad"] = "surface_downwelling_shortwave_flux"
ALIAS_TO_CANONICAL["solar_radiation"] = "surface_downwelling_shortwave_flux"
ALIAS_TO_CANONICAL["ssrd"] = "surface_solar_radiation_downwards"

_SENSOR_SUFFIX_RE = re.compile(
    r"^(?P<base>.+?)_(?P<suffix>s\d+|\d+|sensor_?\d+)$",
    re.IGNORECASE,
)

# Station metadata and QC flag columns that must never be pivoted as weather parameters (MW-10)
NON_PARAMETER_METADATA_COLS: Set[str] = {
    "time",
    "timestamp",
    "datetime",
    "date",
    "report_timestamp",
    "level_0",
    "index",
    "station",
    "station_id",
    "station_code",
    "primary_station_id",
    "station_name",
    "name",
    "latitude",
    "longitude",
    "lat",
    "lon",
    "elevation",
    "elev",
    "altitude",
    "elevationmsl",
    "height_of_station_above_sea_level",
    "country",
    "network",
    "source",
    "status",
    "sensor_id",
    "__source__",
    "quality_flag",
    "quality_code",
    "qc_flag",
    "report_id",
    "record_number",
    "observation_id",
}

_QC_COLUMN_SUFFIXES: Tuple[str, ...] = (
    "_quality_flag",
    "_quality_code",
    "_qc_flag",
    "_qc",
    "_flag",
    "_mflag",
    "_qflag",
    "_sflag",
    "_source_code",
    "_measurement_code",
    "_report_type",
)


def _is_metadata_or_qc_column(col_name: Any) -> bool:
    """Return True if column represents station metadata, identity, or QC flags rather than a physical variable."""
    low = str(col_name).strip().lower()
    if not low:
        return True
    if low in NON_PARAMETER_METADATA_COLS:
        return True
    if low.endswith(_QC_COLUMN_SUFFIXES):
        return True
    if low.startswith("unnamed:"):
        return True
    return False


def _extract_station_metadata_from_obs_df(
    df: pd.DataFrame,
    default_network: Optional[str] = None,
) -> pd.DataFrame:
    """
    Extract station coordinate and identity metadata embedded inside an observation DataFrame.

    Schema:
        Input: ``(N_obs, C)`` possibly containing ``station_id``, ``station_name``,
        ``latitude``, ``longitude``, ``elevation``, ``country``, ``network`` or legacy aliases.
        Output: ``(N_stations, C_meta)`` indexed by ``station_id``.
    """
    if df is None or df.empty:
        return pd.DataFrame()
    work = canonicalize_station_columns(df, warn_legacy=False)
    if "station_id" not in work.columns:
        return pd.DataFrame()
    meta_fields = [
        c
        for c in ("station_name", "name", "latitude", "longitude", "elevation", "country", "network")
        if c in work.columns
    ]
    if not meta_fields:
        return pd.DataFrame()
    sub = work[["station_id"] + meta_fields].copy()
    sub["station_id"] = sub["station_id"].astype(str).str.strip()
    sub = sub[sub["station_id"] != ""]
    if sub.empty:
        return pd.DataFrame()
    for num_col in ("latitude", "longitude", "elevation"):
        if num_col in sub.columns:
            sub[num_col] = pd.to_numeric(sub[num_col], errors="coerce")
    grouped = sub.groupby("station_id", sort=False).first()
    if "station_name" in grouped.columns and "name" not in grouped.columns:
        grouped["name"] = grouped["station_name"]
    if default_network and "network" not in grouped.columns:
        grouped["network"] = _normalize_source_name(default_network)
    grouped.index.name = "station_id"
    return grouped


def canonicalize_variable_name(
    name: Union[str, Tuple[str, ...], Any],
    *,
    source: Optional[str] = None,
) -> Union[str, Tuple[str, ...]]:
    """
    Map legacy, source-specific, or sensor-qualified variable name to canonical form.

    Mathematical docstring:
        Canonical mapping: str -> str.
        Examples:
            'temperature' -> '2m_temperature'
            'rh_S001402' -> 'relative_humidity_S001402'
            'sm' -> 'soil_moisture'
            'uv_index' -> 'uv_index'
    """
    if not isinstance(name, str):
        if isinstance(name, (tuple, list)):
            return tuple(canonicalize_variable_name(x, source=source) for x in name)
        return str(name)
    raw = name.strip()
    low = raw.lower()

    # Source-scoped resolution first (handles source-specific collisions like TAHMO 'tp' -> 'temperature_probe')
    if source is not None:
        try:
            norm_src = normalize_source_name(source)
            if SourceRegistry.has(norm_src):
                spec = SourceRegistry.get(norm_src)
                sensor_match = _SENSOR_SUFFIX_RE.match(raw)
                if sensor_match:
                    base_part = sensor_match.group("base")
                    suffix_part = sensor_match.group("suffix")
                    matched = SourceRegistry._match_variable_in_spec(spec, base_part)
                    if matched is not None:
                        return f"{matched.canonical_name}_{suffix_part}"
                matched = SourceRegistry._match_variable_in_spec(spec, raw)
                if matched is not None:
                    return matched.canonical_name
        except Exception:
            pass

    if low in ALIAS_TO_CANONICAL:
        return ALIAS_TO_CANONICAL[low]

    # Sensor-qualified names (e.g. 'rh_S001402', 'te_sensor_1'); never split 'uv_index'
    sensor_match = _SENSOR_SUFFIX_RE.match(raw)
    if sensor_match:
        base_low = sensor_match.group("base").lower().strip()
        suffix = sensor_match.group("suffix")
        if base_low in ALIAS_TO_CANONICAL:
            return f"{ALIAS_TO_CANONICAL[base_low]}_{suffix}"

    unit_canon = _units_canonicalize_variable_name(raw)
    if unit_canon != raw:
        return unit_canon

    if "_" in raw and low not in ("uv_index", "soil_moisture", "rain_rate", "wind_speed"):
        parts = raw.split("_")
        prefix = parts[0].lower().strip()
        suffix = "_".join(parts[1:])
        # Only split prefix when suffix looks like a sensor identifier (digits/S-code), not a word like 'index'
        if prefix in ALIAS_TO_CANONICAL and re.match(r"^(s\d+|\d+|sensor_?\d+)$", suffix, re.IGNORECASE):
            return f"{ALIAS_TO_CANONICAL[prefix]}_{suffix}"
    return raw


def _normalize_source_name(source: str) -> str:
    """
    Map observation or gridded source aliases to standard canonical keys via ``SourceRegistry``.

    Args:
        source: User-supplied or catalog source identifier.

    Returns:
        Canonical source identifier string (e.g. 'tahmo', 'ghcn', 'cds_insitu', 'era5').
    """
    if not source or not str(source).strip():
        return ""
    try:
        return normalize_source_name(str(source))
    except ValueError:
        return str(source).lower().strip()


def _tag_source(df: pd.DataFrame, source: str) -> pd.DataFrame:
    """
    Attach the originating observation source name to a long-format frame.

    Args:
        df: Long-format observations with columns including time and station.
        source: Name of the observation source (e.g. 'tahmo', 'ghcn', 'cds_insitu').

    Returns:
        Copy of df with an additional string column '__source__'.
    """
    out = df.copy()
    out["__source__"] = _normalize_source_name(source)
    return out


def _physical_agg_for_column(col_name: str) -> str:
    """Return conservative pandas groupby aggregation ('sum', 'max', 'min', 'mean') for a variable."""
    method = get_aggregation_method(str(col_name), default="mean")
    if method in ("sum", "max", "min", "mean"):
        return method
    return "mean"


def _deduplicate_obs_frame(
    work: pd.DataFrame,
    key_cols: List[str],
    param_cols: List[str],
) -> pd.DataFrame:
    """
    Deduplicate observation rows on ``key_cols`` using physically conservative aggregation
    (summing extensive precipitation/flux accumulations with min_count=1 and averaging
    intensive thermodynamic state variables).
    """
    if not work.duplicated(subset=key_cols).any():
        return work

    agg_df_parts: List[pd.DataFrame] = []
    grouped = work.groupby(key_cols, sort=False)

    sum_cols: List[str] = []
    max_cols: List[str] = []
    min_cols: List[str] = []
    mean_cols: List[str] = []
    first_cols: List[str] = []

    for col in param_cols:
        if not pd.api.types.is_numeric_dtype(work[col]):
            coerced = pd.to_numeric(work[col], errors="coerce")
            if coerced.notna().any() or work[col].isna().all():
                work[col] = coerced
            else:
                first_cols.append(col)
                continue
        agg_op = _physical_agg_for_column(col)
        if agg_op == "sum":
            sum_cols.append(col)
        elif agg_op == "max":
            max_cols.append(col)
        elif agg_op == "min":
            min_cols.append(col)
        else:
            mean_cols.append(col)

    if sum_cols:
        agg_df_parts.append(grouped[sum_cols].sum(min_count=1))
    if max_cols:
        agg_df_parts.append(grouped[max_cols].max())
    if min_cols:
        agg_df_parts.append(grouped[min_cols].min())
    if mean_cols:
        agg_df_parts.append(grouped[mean_cols].mean())
    if first_cols:
        agg_df_parts.append(grouped[first_cols].first())

    deduped = pd.concat(agg_df_parts, axis=1).reset_index()
    return deduped


def _pivot_observations_to_multiindex(
    full_df: pd.DataFrame,
    param_cols: Optional[List[str]] = None,
) -> pd.DataFrame:
    """
    Pivot wide or semi-wide (sensor_id-indexed) observation DataFrames into a
    2-level MultiIndex DataFrame with columns (station_id, parameter).

    Excludes station metadata and QC columns (`MW-10`) and deduplicates duplicate
    ``(time, station_id[, sensor_id])`` keys with physically conservative aggregation
    (`MW-33`) rather than crashing ``pivot()``.

    Mathematical docstring:
        Input:
            Wide: (N_records, 2 + C_params) with ['time', 'station_id', ...params]
            Semi-wide: (N_records, 3 + C_vars) with ['time', 'station_id', 'sensor_id', ...vars]
        Output:
            (T_timestamps, N_stations * C_station_params) with tz-naive UTC DatetimeIndex 'time'
            and column MultiIndex ['station_id', 'parameter'].
    """
    has_sensor_id = "sensor_id" in full_df.columns
    if param_cols is None:
        param_cols = [c for c in full_df.columns if not _is_metadata_or_qc_column(c)]
    else:
        param_cols = [c for c in param_cols if c in full_df.columns and not _is_metadata_or_qc_column(c)]

    if not param_cols or full_df.empty or "time" not in full_df.columns or "station_id" not in full_df.columns:
        return pd.DataFrame(
            index=pd.DatetimeIndex([], name="time"),
            columns=pd.MultiIndex.from_arrays([[], []], names=["station_id", "parameter"]),
        )

    work = full_df.copy()
    work["station_id"] = work["station_id"].astype(str)

    if not has_sensor_id:
        work = _deduplicate_obs_frame(work[["time", "station_id"] + param_cols], ["time", "station_id"], param_cols)
        obs_df = work.pivot(index="time", columns="station_id", values=param_cols)
        obs_df = obs_df.reorder_levels([1, 0], axis=1).sort_index(axis=1)
        obs_df.columns.names = ["station_id", "parameter"]
        obs_df.index = pd.DatetimeIndex(obs_df.index, name="time")
        return obs_df.sort_index()

    # Semi-wide path: preserve collocated sensors as <param>_<sensor_id>, plain 'primary' as <param>
    work["sensor_id"] = work["sensor_id"].fillna("primary").astype(str).replace({"": "primary", "nan": "primary", "None": "primary"})
    work = _deduplicate_obs_frame(
        work[["time", "station_id", "sensor_id"] + param_cols],
        ["time", "station_id", "sensor_id"],
        param_cols,
    )
    obs_df = work.pivot(index="time", columns=["station_id", "sensor_id"], values=param_cols)
    obs_df = obs_df.dropna(axis=1, how="all")

    new_tuples: List[Tuple[str, str]] = []
    for param, st_id, sid in obs_df.columns:
        col_param = str(param) if sid == "primary" else f"{param}_{sid}"
        new_tuples.append((str(st_id), col_param))

    obs_df.columns = pd.MultiIndex.from_tuples(new_tuples, names=["station_id", "parameter"])
    obs_df.index = pd.DatetimeIndex(obs_df.index, name="time")
    obs_df = obs_df.sort_index(axis=1).sort_index()
    return obs_df


def _normalize_time_column(df: pd.DataFrame) -> pd.DataFrame:
    """
    Normalize time/timestamp column name in flat observation DataFrames and ensure tz-naive UTC datetime dtype.

    Restricts fallback probing strictly to non-numeric string/object/datetime columns (`MW-33`)
    so numeric meteorological values are never misparsed as 1970 Unix timestamps.

    Mathematical docstring:
        Input: DataFrame with N_records rows and columns containing a temporal indicator.
        Output: DataFrame with 'time' column of tz-naive UTC datetime64[ns] when a valid time axis exists.
    """
    if "time" not in df.columns:
        if "timestamp" in df.columns:
            df = df.rename(columns={"timestamp": "time"})
        elif "datetime" in df.columns:
            df = df.rename(columns={"datetime": "time"})
        elif "report_timestamp" in df.columns:
            df = df.rename(columns={"report_timestamp": "time"})
        elif "date" in df.columns and not pd.api.types.is_numeric_dtype(df["date"]):
            df = df.rename(columns={"date": "time"})
        elif "level_0" in df.columns and (
            pd.api.types.is_datetime64_any_dtype(df["level_0"])
            or not pd.api.types.is_numeric_dtype(df["level_0"])
        ):
            df = df.rename(columns={"level_0": "time"})
        elif df.index.name in ["time", "timestamp", "datetime", "date", "report_timestamp"]:
            df = df.reset_index().rename(columns={df.index.name: "time"})
        elif isinstance(df.index, pd.DatetimeIndex):
            df = df.reset_index(names=["time"])
        else:
            for col in list(df.columns):
                if col in ("station", "station_id", "station_code", "primary_station_id", "sensor_id", "__source__"):
                    continue
                series = df[col]
                # Never probe numeric or boolean columns as timestamps (avoids 1970 epoch misparsing)
                if pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series):
                    continue
                if pd.api.types.is_datetime64_any_dtype(series):
                    df = df.rename(columns={col: "time"})
                    break
                if pd.api.types.is_string_dtype(series) or pd.api.types.is_object_dtype(series):
                    non_null = series.dropna()
                    if non_null.empty:
                        continue
                    sample = non_null.iloc[:10]
                    # Reject strings without date/time delimiters
                    if not all(
                        isinstance(v, (str, datetime, date, pd.Timestamp))
                        and ("-" in str(v) or "/" in str(v) or ":" in str(v) or "T" in str(v))
                        for v in sample
                    ):
                        continue
                    try:
                        parsed = pd.to_datetime(series, format="mixed", utc=True)
                        if parsed.notna().mean() >= 0.8:
                            df = df.copy()
                            df[col] = parsed.dt.tz_convert("UTC").dt.tz_localize(None)
                            df = df.rename(columns={col: "time"})
                            break
                    except Exception:
                        continue
    if "time" in df.columns:
        t_series = pd.to_datetime(df["time"], utc=True, errors="coerce")
        df = df.copy()
        df["time"] = t_series.dt.tz_convert("UTC").dt.tz_localize(None)
    return df


def _unflatten_station_parquet_if_needed(
    df: pd.DataFrame,
    norm_source: str,
    stem: str,
) -> pd.DataFrame:
    """
    Convert legacy flattened ``"{station}_{variable}"`` station Parquets (such as legacy GHCN
    wide exports) into canonical semi-wide ``['time', 'station_id', ...vars]`` layout (`MW-12`).

    If ``df`` already contains ``station_id`` (or a canonicalizable alias), returns ``df`` with
    canonicalized station columns.
    """
    out = canonicalize_station_columns(df, warn_legacy=False)
    if "station_id" in out.columns:
        return out

    # Handle 2-level MultiIndex columns stored directly in Parquet
    if isinstance(out.columns, pd.MultiIndex) and out.columns.nlevels == 2:
        work = out.copy()
        if not isinstance(work.index, pd.DatetimeIndex):
            work = _normalize_time_column(work)
            if "time" in work.columns:
                work = work.set_index("time")
        work.columns = work.columns.set_names(["station_id", "parameter"])
        stacked = work.stack(level=0, future_stack=True).reset_index()
        stacked = stacked.rename(columns={"level_0": "time"})
        return stacked

    # Detect flattened "{station_id}_{variable}" columns (e.g. "KE000063740_2m_temperature")
    val_cols = [c for c in out.columns if c != "time" and not _is_metadata_or_qc_column(c)]
    parsed_pairs: List[Tuple[str, str, str]] = []
    station_id_re = re.compile(r"^([A-Z]{2}[A-Z0-9]{4,12}|TA\d{4,6})_(.+)$")
    for col in val_cols:
        m = station_id_re.match(str(col))
        if m:
            st_code, raw_var = m.group(1), m.group(2)
            parsed_pairs.append((str(col), st_code, raw_var))

    if parsed_pairs and len(parsed_pairs) == len(val_cols) and "time" in out.columns:
        # Melt into canonical ['time', 'station_id', <vars>] preserving every individual station
        long_parts: List[pd.DataFrame] = []
        by_station: Dict[str, Dict[str, str]] = {}
        for orig_col, st_code, raw_var in parsed_pairs:
            by_station.setdefault(st_code, {})[orig_col] = raw_var
        for st_code, col_map in by_station.items():
            sub = out[["time"] + list(col_map.keys())].rename(columns=col_map).copy()
            sub["station_id"] = st_code
            long_parts.append(sub)
        return pd.concat(long_parts, ignore_index=True, sort=False)

    # Single-station file fallback (e.g. TA00001.parquet)
    stem_code = stem.split("_")[0]
    out = out.copy()
    out["station_id"] = stem_code
    return out


def _read_obs_zarr_to_long_frame(
    zds: xr.Dataset,
    norm_source: str,
    years: Optional[Sequence[int]] = None,
) -> pd.DataFrame:
    """
    Read an observational Zarr ``xr.Dataset`` (either standard ``(time, station)`` or TAHMO
    ordinal-slot ``(time, station, {var}_slot)`` + ``{var}_sensor_id``) into a canonical
    semi-wide DataFrame ``['time', 'station_id', 'sensor_id', ...vars]`` (`MW-11`) without
    Cartesian ``.to_dataframe()`` explosion.

    Mathematical docstring:
        Input:
            Ordinal-slot Zarr: variables of shape ``(T, N_stations, K_slots)`` or ``(T, N_stations)``.
            Standard Zarr: variables of shape ``(T, N_stations)``.
        Output:
            Semi-wide DataFrame of shape ``(N_rows, 3 + C_vars)`` with tz-naive UTC ``time``,
            canonical variable names, and canonical physical units.
    """
    if zds is None or not zds.data_vars:
        return pd.DataFrame()

    sub_ds = zds
    if years is not None and "time" in sub_ds.coords:
        t_idx = pd.to_datetime(sub_ds["time"].values, utc=True).tz_convert("UTC").tz_localize(None)
        year_set = set(int(y) for y in years)
        mask = np.isin(t_idx.year, list(year_set))
        if not np.any(mask):
            return pd.DataFrame()
        if not np.all(mask):
            sub_ds = sub_ds.isel(time=mask)

    is_ordinal = (
        str(sub_ds.attrs.get("layout", "")).lower() == "ordinal_slots"
        or any(str(d).endswith("_slot") for v in sub_ds.data_vars for d in sub_ds[v].dims)
    )

    if not is_ordinal:
        # Standard 2D (time, station/station_id) Zarr path
        loaded = sub_ds.load()
        loaded = convert_dataset_units(loaded)
        df = loaded.to_dataframe().reset_index()
        df = canonicalize_station_columns(df, warn_legacy=False)
        df = _normalize_time_column(df)
        return df

    # Explicit ordinal-slot Zarr reader (MW-11): avoids Cartesian product across independent {var}_slot dims
    station_dim = "station" if "station" in sub_ds.dims else ("station_id" if "station_id" in sub_ds.dims else None)
    if station_dim is None or "time" not in sub_ds.dims:
        loaded = sub_ds.load()
        return _normalize_time_column(canonicalize_station_columns(loaded.to_dataframe().reset_index(), warn_legacy=False))

    times = pd.to_datetime(sub_ds["time"].values, utc=True).tz_convert("UTC").tz_localize(None)
    stations = [
        s.decode("utf-8", errors="ignore") if isinstance(s, (bytes, bytearray)) else str(s)
        for s in sub_ds[station_dim].values
    ]
    n_times = len(times)
    if n_times == 0 or not stations:
        return pd.DataFrame()

    # Map (station_id, sensor_id) -> {canon_var: 1D numpy array of length n_times}
    per_key_arrays: Dict[Tuple[str, str], Dict[str, np.ndarray]] = {}

    for var_name in list(sub_ds.data_vars):
        var_str = str(var_name)
        if var_str.endswith("_sensor_id") or _is_metadata_or_qc_column(var_str):
            continue
        da = sub_ds[var_name]
        if "time" not in da.dims or station_dim not in da.dims:
            continue

        # Apply unit harmonization on this variable lazily/per-variable using its attrs
        single_ds = convert_dataset_units(xr.Dataset({var_str: da}))
        da_conv = single_ds[var_str]
        canon_var = str(canonicalize_variable_name(var_str, source=norm_source))

        slot_dim = da_conv.attrs.get("slot_dim")
        if not slot_dim:
            slot_dim = next((str(d) for d in da_conv.dims if str(d).endswith("_slot")), None)

        if slot_dim and slot_dim in da_conv.dims:
            arr = np.asarray(da_conv.transpose("time", station_dim, slot_dim).values)
            sid_var_name = str(da_conv.attrs.get("sensor_id_var") or f"{var_str}_sensor_id")
            sid_arr: Optional[np.ndarray] = None
            if sid_var_name in sub_ds.coords or sid_var_name in sub_ds.data_vars:
                sid_da = sub_ds[sid_var_name]
                if station_dim in sid_da.dims and slot_dim in sid_da.dims:
                    sid_arr = np.asarray(sid_da.transpose(station_dim, slot_dim).values)

            n_slots = arr.shape[2]
            for st_idx, st_id in enumerate(stations):
                for slot_idx in range(n_slots):
                    col_vals = arr[:, st_idx, slot_idx]
                    raw_sid = ""
                    if sid_arr is not None:
                        raw_val = sid_arr[st_idx, slot_idx]
                        if isinstance(raw_val, (bytes, bytearray)):
                            raw_sid = raw_val.decode("utf-8", errors="ignore").strip()
                        elif raw_val is not None and not (isinstance(raw_val, float) and np.isnan(raw_val)):
                            raw_sid = str(raw_val).strip()
                    if raw_sid.lower() in ("", "nan", "none", "null"):
                        if pd.isna(col_vals).all():
                            continue
                        sensor_key = "primary" if slot_idx == 0 else f"s{slot_idx}"
                    else:
                        sensor_key = "primary" if raw_sid == "primary" else raw_sid
                    per_key_arrays.setdefault((st_id, sensor_key), {})[canon_var] = col_vals
        else:
            arr = np.asarray(da_conv.transpose("time", station_dim).values)
            for st_idx, st_id in enumerate(stations):
                col_vals = arr[:, st_idx]
                if pd.isna(col_vals).all():
                    continue
                per_key_arrays.setdefault((st_id, "primary"), {})[canon_var] = col_vals

    if not per_key_arrays:
        return pd.DataFrame()

    frames: List[pd.DataFrame] = []
    for (st_id, sensor_key), var_dict in per_key_arrays.items():
        part = pd.DataFrame(var_dict)
        part.insert(0, "sensor_id", sensor_key)
        part.insert(0, "station_id", st_id)
        part.insert(0, "time", times)
        frames.append(part)

    return pd.concat(frames, ignore_index=True, sort=False)


def _resolve_physical_station_name(record: Union[Dict[str, Any], pd.Series, Any], fallback_id: str = "") -> str:
    """
    Resolve human-readable physical station name from station metadata record.

    Prioritizes descriptive location metadata:
        loc.get("name") or s.get("name") or loc.get("city") or s.get("label") or s.get("code")

    Args:
        record: Station metadata record, pandas Series, or dictionary.
        fallback_id: Fallback identifier string if descriptive name is absent.

    Returns:
        Human-readable station name string without NaNs or raw codes when metadata exists.
    """
    if record is None:
        return str(fallback_id)
    if isinstance(record, (dict, pd.Series)):
        loc = record.get("location") if isinstance(record.get("location"), dict) else {}
        name = (
            loc.get("name")
            or record.get("station_name")
            or record.get("name")
            or loc.get("city")
            or record.get("city")
            or record.get("label")
            or loc.get("code")
            or record.get("station_code")
            or record.get("code")
            or record.get("station_id")
            or fallback_id
        )
        if pd.notna(name) and str(name).strip() and str(name).strip().lower() not in ("nan", "none", ""):
            return str(name).strip()
    return str(fallback_id)


def _get_canonical_source_parameters(source: str) -> Optional[pd.DataFrame]:
    """
    Retrieve the complete canonical parameter catalog for a specified observation source
    from ``SourceRegistry`` (preserving TAHMO's 33-variable catalog and supporting
    ``cds_insitu``, ``ghcn``, and third-party plugins) (`MW-02`, `MW-32`).

    Args:
        source: Observation source identifier (e.g. 'tahmo', 'ghcn', 'cds_insitu').

    Returns:
        pd.DataFrame indexed by 'parameter' containing canonical parameter metadata,
        or None if no catalog is registered for the source.
    """
    norm = _normalize_source_name(source)
    if norm == "tahmo":
        try:
            from .extract.apis.tahmo import DEFAULT_TAHMO_PARAMETERS
            df = pd.DataFrame(DEFAULT_TAHMO_PARAMETERS).drop(columns=["canonical_name"], errors="ignore")
            if "parameter" in df.columns:
                df = df.set_index("parameter")
            return df
        except Exception:
            pass

    if SourceRegistry.has(norm):
        spec = SourceRegistry.get(norm)
        if spec.variables:
            rows: List[Dict[str, Any]] = []
            for key, var_spec in spec.variables.items():
                rows.append({
                    "parameter": var_spec.canonical_name,
                    "standard_name": var_spec.cf_standard_name or var_spec.canonical_name,
                    "units": var_spec.canonical_unit,
                    "physical_type": var_spec.physical_type,
                    "resampling_method": var_spec.aggregation,
                    "description": var_spec.description,
                })
            df = pd.DataFrame(rows).drop_duplicates(subset=["parameter"]).set_index("parameter")
            return df
    return None


def _build_source_supported_variables() -> Dict[str, Set[str]]:
    """Build unified per-source variable capability lookup backed by ``SourceRegistry`` (`MW-32`)."""
    table: Dict[str, Set[str]] = {
        "chirps": {"precip", "precipitation", "precipitation_amount", "total_precipitation"},
        "tamsat": {"rfe", "precipitation", "precipitation_amount", "soil_moisture"},
    }
    for src_name in SourceRegistry.list_sources():
        spec = SourceRegistry.get(src_name)
        var_set: Set[str] = set()
        for key, var_spec in spec.variables.items():
            var_set.add(key.lower())
            var_set.add(var_spec.canonical_name.lower())
            for alias in var_spec.aliases:
                var_set.add(alias.lower())
        table[src_name] = var_set
        for alias in spec.aliases:
            table[alias.lower()] = var_set
    # Preserve common legacy source keys
    if "cams" in table:
        table["copernicus_cams"] = table["cams"]
    if "merra2" in table:
        table["nasa_merra2"] = table["merra2"]
    if "open_meteo" in table:
        table["openmeteo"] = table["open_meteo"]
    if "nasa_power" in table:
        table["power"] = table["nasa_power"]
    return table


SOURCE_SUPPORTED_VARIABLES: Dict[str, Set[str]] = _build_source_supported_variables()
ERA5_SUPPORTED_VARIABLES: Set[str] = SOURCE_SUPPORTED_VARIABLES.get("era5", set())


def _resolve_live_extractor_class(source: str) -> Type[Any]:
    """
    Resolve an extractor class via ``SourceRegistry`` while honoring live module-level
    mock patches in test suites.
    """
    cls = SourceRegistry.resolve_extractor_class(source)
    if isinstance(cls, type):
        mod = sys.modules.get(cls.__module__)
        if mod is not None:
            live = getattr(mod, cls.__name__, None)
            if live is not None and live is not cls:
                return live
    return cls


def _validate_source_parameters(
    source: str,
    variables: Optional[Union[str, Sequence[str]]],
    stacklevel: int = 2,
) -> None:
    """
    Validate that requested variables are physically provided by the specified source
    using ``SourceRegistry`` (falling back to ``SOURCE_SUPPORTED_VARIABLES`` for
    unregistered static names such as ``chirps`` / ``tamsat``) (`MW-32`).

    Mathematical docstring:
        Checks requested parameter subset V against source capabilities set S_source.
        For every v in V not in S_source, emits a UserWarning.

    Args:
        source: Name of the gridded or satellite data product.
        variables: Sequence of variable names or single variable string.
        stacklevel: Stack level for warning attribution.
    """
    if variables is None:
        return
    var_list = [variables] if isinstance(variables, str) else list(variables)
    src_key = str(source).lower().strip()
    norm_key = _normalize_source_name(src_key)

    supported: Optional[Set[str]] = None
    if SourceRegistry.has(norm_key):
        spec = SourceRegistry.get(norm_key)
        if spec.variables:
            supported = set()
            for key, var_spec in spec.variables.items():
                supported.add(key.lower())
                supported.add(var_spec.canonical_name.lower())
                for alias in var_spec.aliases:
                    supported.add(alias.lower())
    if supported is None:
        supported = SOURCE_SUPPORTED_VARIABLES.get(src_key) or SOURCE_SUPPORTED_VARIABLES.get(norm_key)

    if supported is not None:
        for v in var_list:
            v_str = v[1] if isinstance(v, tuple) and len(v) == 2 else str(v).strip()
            if v_str.lower() not in supported and v_str not in supported:
                warnings.warn(
                    f"Variable '{v}' is not provided by source '{source}'. Available variables: {sorted(list(supported))}.",
                    UserWarning,
                    stacklevel=stacklevel,
                )


class StationList(list):
    """
    Specialized list container for active station identifiers.
    Preserves Python list semantics while exposing a .size property and .tolist()
    for array and pandas Index compatibility.
    """

    @property
    def size(self) -> int:
        """Return the total number of station identifiers in the list."""
        return len(self)

    def tolist(self) -> List[str]:
        """Convert StationList instance to a standard Python list of strings."""
        return list(self)


class ParameterList(list):
    """
    Specialized list container for active weather parameter identifiers.
    Preserves Python list semantics while exposing a .size property and .tolist()
    for array and pandas Index compatibility.
    """

    @property
    def size(self) -> int:
        """Return the total number of weather parameters in the list."""
        return len(self)

    def tolist(self) -> List[str]:
        """Convert ParameterList instance to a standard Python list of strings."""
        return list(self)


class ObservationDataFrame(pd.DataFrame):
    """
    Two-level MultiIndex DataFrame container for multi-station observation matrices.

    Features 2-level MultiIndex columns: Level 0 = station_id, Level 1 = parameter.
    Supports multi-key tuple slicing:
        ax.plot(df.index, df['TA00001', 'temperature'], label='TA00001 Temp')
    chained single-key slicing:
        df['TA00001']['temperature']
    and cross-station variable extraction:
        df['temperature']
    while transparently resolving canonical variable names, aliases, and collocated sensors.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        """
        Initialize ObservationDataFrame and enforce fixed 2-level MultiIndex names.

        Mathematical docstring:
            Ensures columns have MultiIndex(names=['station_id', 'parameter']) when 2-level.
        """
        super().__init__(*args, **kwargs)
        if isinstance(self.columns, pd.MultiIndex) and self.columns.nlevels == 2:
            if list(self.columns.names) != ["station_id", "parameter"]:
                self.columns.names = ["station_id", "parameter"]

    @property
    def _constructor(self) -> type:
        """Internal constructor ensuring DataFrame slicing retains ObservationDataFrame type."""
        return ObservationDataFrame

    def _resolve_param_candidates(self, param: str) -> List[str]:
        p_low = str(param).lower().strip()
        candidates = [param, p_low]
        if p_low in ALIAS_TO_CANONICAL:
            canon = ALIAS_TO_CANONICAL[p_low]
            candidates.append(canon)
            meta = CANONICAL_VARIABLE_METADATA.get(canon, {})
            candidates.extend(meta.get("aliases", []))
        return list(dict.fromkeys(candidates))

    def __getitem__(self, key: Any) -> Any:
        """
        Index multi-station observations via 2-level tuple, station string, or parameter string.

        Mathematical docstring:
        - Tuple index: (station_id, parameter) -> pd.Series of shape (T_timestamps,)
        - Station index: station_id -> ObservationDataFrame of shape (T_timestamps, C_parameters)
        - Parameter index: parameter -> ObservationDataFrame of shape (T_timestamps, N_stations)
        """
        try:
            return super().__getitem__(key)
        except (KeyError, TypeError):
            pass

        # 1. Tuple key indexing on 2-level MultiIndex: (station_id, parameter)
        if isinstance(key, tuple) and len(key) == 2 and isinstance(self.columns, pd.MultiIndex):
            st, param = key
            candidates = self._resolve_param_candidates(param)
            # Exact candidate match
            for c in candidates:
                if (st, c) in self.columns:
                    return super().__getitem__((st, c))
            # Collocated sensor prefix match (e.g. rh_S001402)
            matching_cols = [
                col for col in self.columns
                if col[0] == st and any(col[1].startswith(c + "_") for c in candidates)
            ]
            if len(matching_cols) == 1:
                return super().__getitem__(matching_cols[0])
            elif len(matching_cols) > 1:
                return super().__getitem__(matching_cols)

        # 2. String key indexing
        elif isinstance(key, str):
            if isinstance(self.columns, pd.MultiIndex):
                # Check if key is a station code in Level 0
                if key in self.columns.get_level_values(0):
                    sub_df = super().__getitem__(key)
                    return ObservationDataFrame(sub_df) if isinstance(sub_df, pd.DataFrame) else sub_df

                # Check if key is a parameter across all stations in Level 1
                candidates = self._resolve_param_candidates(key)
                for c in candidates:
                    if c in self.columns.get_level_values(1):
                        return ObservationDataFrame(self.xs(c, axis=1, level=1))
            else:
                # Single-level columns (e.g. df['TA00001'])
                candidates = self._resolve_param_candidates(key)
                for c in candidates:
                    if c in self.columns:
                        return super().__getitem__(c)
                matching_cols = [
                    col for col in self.columns
                    if any(str(col).startswith(c + "_") for c in candidates)
                ]
                if len(matching_cols) == 1:
                    return super().__getitem__(matching_cols[0])
                elif len(matching_cols) > 1:
                    return super().__getitem__(matching_cols)

        return super().__getitem__(key)

FrameArray = Union[pd.DataFrame, np.ndarray]

@dataclass(init=False)

class GriddedResult(tuple):
    """
    Unified dual-interface container returning (extracted_dfs, mask_dfs) while
    also providing direct dictionary access to extracted_dfs for backwards compatibility.
    """
    def __new__(cls, extracted_dfs: Dict[str, pd.DataFrame], mask_dfs: Dict[str, pd.DataFrame]) -> "GriddedResult":
        """Construct dual-interface tuple containing extracted observations and quality masks."""
        return super().__new__(cls, (extracted_dfs, mask_dfs))

    def __getitem__(self, item: Any) -> Any:
        """Retrieve extracted group DataFrame by string key or tuple index."""
        if isinstance(item, str):
            return self[0][item]
        return super().__getitem__(item)

    def __contains__(self, item: Any) -> bool:
        """Check group membership in extracted features."""
        return item in self[0] or super().__contains__(item)

    def get(self, key: str, default: Any = None) -> Any:
        """Safely retrieve extracted group DataFrame or return default."""
        return self[0].get(key, default)

    def keys(self) -> Any:
        """Return gridded feature group keys."""
        return self[0].keys()

    def values(self) -> Any:
        """Return gridded feature group DataFrames."""
        return self[0].values()

    def items(self) -> Any:
        """Return (group_name, DataFrame) items."""
        return self[0].items()


def infer_temporal_metadata(ds: xr.Dataset, time_dim: str = "time") -> Dict[str, Any]:
    """
    Infer temporal coverage bounds and native frequency from xarray Dataset time coordinates.

    Mathematical docstring:
        Input time dimension shape: (T_timestamps,)
        Returns mapping with 'native_temporal_freq': Optional[str], 'time_start': pd.Timestamp, 'time_end': pd.Timestamp.
    """
    time_coord = ds[time_dim]
    time_start = pd.Timestamp(time_coord[0].values)
    time_end = pd.Timestamp(time_coord[-1].values)
    
    time_index = pd.DatetimeIndex(time_coord.values)
    inferred_freq = None
    if len(time_index) >= 3:
        try:
            inferred_freq = pd.infer_freq(time_index)
        except Exception:
            inferred_freq = None
    
    if inferred_freq is None and len(time_index) > 1:
        try:
            deltas = pd.Series(time_index).diff().dropna()
            median_delta = deltas.median()
            inferred_freq = pd.tseries.frequencies.to_offset(median_delta).freqstr
        except Exception:
            inferred_freq = None

    return {
        "native_temporal_freq": inferred_freq,
        "time_start": time_start,
        "time_end": time_end,
    }

def infer_spatial_metadata(
    ds: xr.Dataset,
    lat_dim: Optional[str] = None,
    lon_dim: Optional[str] = None,
) -> Dict[str, Tuple[float, float]]:
    """
    Infer spatial bounding box coverage from xarray Dataset coordinates.

    Mathematical docstring:
        Input latitude shape: (N_lat,), longitude shape: (N_lon,)
        Returns mapping with 'lat_bounds': (lat_min, lat_max), 'lon_bounds': (lon_min, lon_max).
    """
    resolved_lat = lat_dim
    if resolved_lat is None or (resolved_lat not in ds.coords and resolved_lat not in ds.variables):
        for cand in ("lat", "latitude", "y"):
            if cand in ds.coords or cand in ds.variables:
                resolved_lat = cand
                break
    resolved_lon = lon_dim
    if resolved_lon is None or (resolved_lon not in ds.coords and resolved_lon not in ds.variables):
        for cand in ("lon", "longitude", "x"):
            if cand in ds.coords or cand in ds.variables:
                resolved_lon = cand
                break

    if resolved_lat is None or resolved_lon is None:
        raise KeyError(
            f"Could not locate latitude/longitude coordinates in dataset variables: {list(ds.variables)}"
        )

    lat = ds[resolved_lat]
    lon = ds[resolved_lon]

    return {
        "lat_bounds": (float(lat.min().values), float(lat.max().values)),
        "lon_bounds": (float(lon.min().values), float(lon.max().values)),
    }

def check_station_grid_resolution_compatibility(
    station_freq: Optional[str],
    grid_freq: Optional[str],
    product_name: str,
) -> None:
    """
    Verify temporal resolution compatibility between station observations and gridded products.
    """
    if station_freq is None or grid_freq is None:
        return
    try:
        station_td = pd.Timedelta(pd.tseries.frequencies.to_offset(station_freq))
        grid_td = pd.Timedelta(pd.tseries.frequencies.to_offset(grid_freq))
    except Exception:
        return

    if grid_td < station_td:
        warnings.warn(
            f"[{product_name}] Grid resolution ({grid_freq}) is finer than "
            f"station resolution ({station_freq}). Constraints or modeling "
            f"at sub-station resolution will rely on assumptions.",
            UserWarning,
        )
    elif station_td < grid_td:
        warnings.warn(
            f"[{product_name}] Station resolution ({station_freq}) is finer than "
            f"grid resolution ({grid_freq}). You are requesting sub-native "
            f"grid resolution which may involve unsafe upsampling.",
            UserWarning,
        )

def validate_gridded_dataset(
    ds: xr.Dataset,
    product_name: str,
    requested_freq: Optional[str],
    bbox: Optional[Union[SpatialBoundingBox, Tuple[float, float, float, float], Dict[str, float]]],
) -> None:
    """
    Validate spatial bounding box containment and temporal frequency alignment of gridded datasets.
    """
    # Validate spatial bounds
    if bbox is not None:
        spatial_meta = infer_spatial_metadata(ds)
        if isinstance(bbox, SpatialBoundingBox):
            lat_min, lon_min, lat_max, lon_max = bbox.lat_min, bbox.lon_min, bbox.lat_max, bbox.lon_max
        elif isinstance(bbox, dict):
            parsed_bb = parse_spatial_bbox(bbox)
            lat_min, lon_min, lat_max, lon_max = (
                parsed_bb.lat_min,
                parsed_bb.lon_min,
                parsed_bb.lat_max,
                parsed_bb.lon_max,
            )
        else:
            lat_min, lon_min, lat_max, lon_max = bbox
        grid_lat_min, grid_lat_max = spatial_meta["lat_bounds"]
        grid_lon_min, grid_lon_max = spatial_meta["lon_bounds"]

        # Handle [0, 360) longitude grids compared against [-180, 180] station bboxes (`MW-28`)
        if grid_lon_max > 180.0 and grid_lon_min >= 0.0:
            adj_lon_min = lon_min % 360.0 if lon_min < 0 else lon_min
            adj_lon_max = lon_max % 360.0 if lon_max < 0 else lon_max
            if adj_lon_min <= adj_lon_max:
                lon_outside = adj_lon_max < grid_lon_min or adj_lon_min > grid_lon_max
            else:
                # Wraps across prime meridian [adj_lon_min, 360] U [0, adj_lon_max]
                lon_outside = (grid_lon_max < adj_lon_min) and (grid_lon_min > adj_lon_max)
        else:
            lon_outside = lon_max < grid_lon_min or lon_min > grid_lon_max

        # If the requested bbox is entirely outside the dataset bounds, it's an error.
        if lat_max < grid_lat_min or lat_min > grid_lat_max or lon_outside:
            raise ValueError(
                f"[{product_name}] Requested bbox {bbox} is completely outside "
                f"the dataset's native bounds: lats={spatial_meta['lat_bounds']}, "
                f"lons={spatial_meta['lon_bounds']}."
            )

    # Validate temporal frequencies
    temporal_meta = infer_temporal_metadata(ds)
    native_freq = temporal_meta["native_temporal_freq"]
    
    if native_freq and requested_freq:
        check_station_grid_resolution_compatibility(requested_freq, native_freq, product_name)

def df_add_missing_columns(
    df: pd.DataFrame,
    col0: Sequence[Any],
    col1: Sequence[Any],
    fill_value: Any = np.nan,
) -> pd.DataFrame:
    """
    Ensure 2-level MultiIndex DataFrame contains full Cartesian product of station and parameter columns.

    Mathematical docstring:
        Input shape: (T_timestamps, N_existing_columns)
        Output shape: (T_timestamps, len(col0) * len(col1)) with missing entries populated by fill_value.
    """
    idx = pd.MultiIndex.from_product([col0, col1], names=['station_id', 'parameter'])
    missing = idx.difference(df.columns)
    if not missing.empty:
        df_missing = pd.DataFrame(fill_value, index=df.index, columns=missing)
        df = pd.concat([df, df_missing], axis=1)
        df = df.sort_index(axis=1)
    return df

class MasharikiWeatherDataset:
    """
    A full dataset class for the Mashariki Weather dataset, 
    providing direct access to historical weather observations and 
    topographical data for the African continent.
    """ 
    __version__ = "0.2.0"
    
    # Hardcoded Test Set Split Anchor
    test_set_start = pd.Timestamp("2023-01-01", tz="UTC")

    VALID_GRIDDED_GROUPS = [
        "era5", "imerg", "chirps", "tahmo", "topography", "tamsat",
        "cams", "merra", "merra2", "mera", "open_meteo", "openmeteo", "nasa_power"
    ]

    AVAILABLE_TOPOGRAPHY_VARS: ClassVar[Set[str]] = {
        "dem",
        "Slope",
        "Aspect",
        "LandCover",
        "DistanceToWater",
        "ASPECT_2000M_SIGRATIO1",
        "ASPECT_10000M_SIGRATIO1",
        "SLOPE_2000M_SIGRATIO1",
        "SLOPE_10000M_SIGRATIO1",
        "SN_DERIVATIVE_2000M_SIGRATIO1",
        "SN_DERIVATIVE_10000M_SIGRATIO1",
        "WE_DERIVATIVE_2000M_SIGRATIO1",
        "WE_DERIVATIVE_10000M_SIGRATIO1",
        "STD_2000M",
        "STD_10000M",
        "TPI_2000M",
        "TPI_10000M",
    }

    def _standardize_coordinates(self, ds: Optional[xr.Dataset]) -> Optional[xr.Dataset]:
        """
        Standardizes coordinate orientation across disparate datasets (e.g. CHIRPS vs IMERG).
        Ensures that latitudes and longitudes are monotonically ascending,
        so users can reliably use ds.sel(lat=slice(min, max), lon=slice(min, max)).
        """
        if ds is None:
            return None
            
        lat_dim = 'lat' if 'lat' in ds.dims else ('latitude' if 'latitude' in ds.dims else None)
        lon_dim = 'lon' if 'lon' in ds.dims else ('longitude' if 'longitude' in ds.dims else None)

        if lat_dim and len(ds[lat_dim]) > 1:
            if ds[lat_dim].values[0] > ds[lat_dim].values[-1]:
                ds = ds.isel({lat_dim: slice(None, None, -1)})

        if lon_dim and len(ds[lon_dim]) > 1:
            if ds[lon_dim].values[0] > ds[lon_dim].values[-1]:
                ds = ds.isel({lon_dim: slice(None, None, -1)})
                
        return ds

    def _validate_groups(self, groups: List[str]) -> None:
        """Validate that the requested groups are known built-in or SourceRegistry-registered sources."""
        registered_gridded = [
            name
            for name in SourceRegistry.list_sources()
            if SourceRegistry.get(name).modality in ("gridded", "static", "point")
        ]
        valid_groups = list(dict.fromkeys([*self.VALID_GRIDDED_GROUPS, *registered_gridded]))
        for group in groups:
            if group in self.VALID_GRIDDED_GROUPS:
                continue
            if SourceRegistry.has(group) and SourceRegistry.get(group).modality in ("gridded", "static", "point"):
                continue
            matches = difflib.get_close_matches(group, valid_groups, n=1, cutoff=0.6)
            suggestion = f" Did you mean '{matches[0]}' instead of '{group}'?" if matches else ""
            raise ValueError(f"Invalid group '{group}'.{suggestion} Valid groups are: {valid_groups}.")

    def _validate_years(self, years: List[int]) -> List[int]:
        """
        Validate requested years against the configured dataset range.
        Emits a warning for out-of-range years and raises ValueError if none remain.

        Args:
            years: List of requested years.

        Returns:
            List of valid years within the configured range.
        """
        valid = [y for y in years if y in self.years]
        invalid = [y for y in years if y not in self.years]
        if invalid:
            warnings.warn(
                f"Requested years {invalid} are outside the configured dataset range "
                f"{self.years}. These will be skipped. "
                f"To include them, pass `years={sorted(set(self.years + invalid))}` to the constructor.",
                UserWarning
            )
        if not valid:
            raise ValueError(
                f"None of the requested years {years} are within the configured range {self.years}."
            )
        return valid

    def __init__(
        self,
        repo_id: str = "DeKUT-DSAIL/weather-data",
        token: Optional[str] = None,
        root_dir: Optional[Union[str, Path]] = None,
        years: Optional[Sequence[int]] = None,
        source_obs: Union[str, List[str]] = "tahmo",
        freq: Optional[str] = None,
        test_set_start: Optional[pd.Timestamp] = None,
        parameters: Optional[Union[str, Sequence[str]]] = None,
        imputation_method: Optional[Union[str, Callable[[pd.DataFrame], pd.DataFrame]]] = None,
        imputation_limit: Optional[int] = None,
        pad_missing_values: bool = True,
        aggregation_methods: Optional[Dict[str, str]] = None,
        tabular_parquet_path: Optional[str] = None,
        rechunk: bool = False,
        swap: bool = False,
        use_hf: bool = False,
        root: Optional[Union[str, Path]] = None,
        prefer_zarr: bool = False,
        extended_topo_vars: Optional[Union[str, Sequence[str]]] = None,
        extended_nwp_vars: Optional[Union[str, Sequence[str]]] = None,
        **kwargs: Any,
    ):
        """
        Initialize MasharikiWeatherDataset with an offline-first architecture.

        Primary data loading path is local disk (root_dir), reading Parquet files in
        root_dir/obs/{source} and Zarr groups in root_dir/gridded/{group}.
        If local partition files are missing, programmatically triggers Dagster extraction.
        Remote HuggingFace streaming is opt-in via use_hf=True or direct token provision.

        Args:
            repo_id (str): Hugging Face repository ID.
            token (Optional[str]): Hugging Face authentication token.
            root_dir (Optional[Union[str, Path]]): Local directory storing observations, gridded datasets, and caches.
            years (Optional[Sequence[int]]): Years to include in dataset partitions.
            source_obs (Union[str, List[str]]): Source of observations ('tahmo', 'ghcn', 'cds_insitu', etc.).
            freq (Optional[str]): Temporal frequency of the data (e.g. 'h', 'D', or None for native resolution).
            test_set_start (Optional[pd.Timestamp]): Temporal split boundary for holdout testing.
            parameters (Optional[Union[str, Sequence[str]]]): Weather parameters to include or filter.
            imputation_method (Optional[Union[str, Callable[[pd.DataFrame], pd.DataFrame]]]):
                Imputation method ('locf', 'temporal_linear', 'diurnal_climatology', 'zero', None, or callable).
            imputation_limit (Optional[int]): Step limit on forward-fill or linear interpolation.
            pad_missing_values (bool): Whether to pad missing sensor coordinates.
            aggregation_methods (Optional[Dict[str, str]]): Per-variable aggregation overrides.
            tabular_parquet_path (Optional[str]): Path to cached tabular observations parquet file.
            rechunk (bool): Whether to rechunk gridded stores to daily steps upon open.
            swap (bool): Whether to perform atomic file swap upon rechunking.
            use_hf (bool): Whether to directly query remote HuggingFace filesystem if local files are absent.
            root (Optional[Union[str, Path]]): Convenience alias for root_dir.
            prefer_zarr (bool): Whether to prioritize Zarr reading over Parquet for TAHMO observations.
            extended_topo_vars (Optional[Union[str, Sequence[str]]]): Static topographic descriptors to load
                and interpolate onto station coordinates ('all', list of variables, or None for defaults).
            extended_nwp_vars (Optional[Union[str, Sequence[str]]]): Numerical weather prediction variables
                to include.
            **kwargs (Any): Additional configuration parameters.
        """
        raw_root = root if root is not None else root_dir
        self._path_resolver: PathResolver = PathResolver(raw_root)
        self.root_dir: Path = self._path_resolver.root_dir
        self.repo_id = repo_id

        explicit_token = token is not None
        if token is None:
            token = get_hf_token(token=None, env_file=kwargs.get("env_file"))

        self.token = token
        self.extended_topo_vars = extended_topo_vars
        self.extended_nwp_vars = extended_nwp_vars
        self.obs_aggregation: Optional[str] = kwargs.get("aggregation")

        raw_sources = [source_obs] if isinstance(source_obs, str) else list(source_obs)
        seen_sources = set()
        self.source_obs = []
        for s in raw_sources:
            norm_s = _normalize_source_name(s)
            if norm_s not in seen_sources:
                seen_sources.add(norm_s)
                self.source_obs.append(norm_s)
        self.pad_missing_values = pad_missing_values
        self.years = list(years) if years is not None else [2018, 2019, 2020, 2021, 2022, 2023, 2024]
        self.aggregation_methods = aggregation_methods or {}
        self.tabular_parquet_path = tabular_parquet_path
        if test_set_start is not None:
            self.test_set_start = test_set_start
        self.requested_parameters = parameters
        self.imputation_method = imputation_method
        self.imputation_limit = imputation_limit
        self.rechunk = rechunk
        self.swap = swap
        self.prefer_zarr = prefer_zarr or kwargs.get("use_zarr", False)
        self.use_hf = use_hf or explicit_token

        if freq is not None:
            try:
                self.freq = pd.tseries.frequencies.to_offset(freq).freqstr
            except ValueError:
                raise ValueError(f"Value '{freq}' is not a valid pandas frequency string.")
        else:
            self.freq = None

        if self.use_hf:
            try:
                self.fs = fsspec.filesystem("hf", token=token)
            except Exception as e:
                logger.warning("Could not initialize HuggingFace filesystem: %s", e)
                self.fs = None
        else:
            self.fs = None

        self._obs_zarr: Dict[str, xr.Dataset] = {}
        self._column_sources: Dict[Tuple[str, str], str] = {}
        self._extracted_obs_station_meta: Dict[str, pd.DataFrame] = {}
        self._topo_ds = None
        self._warned_legacy_dirs: Set[str] = set()

        # Check local Zarr candidates when prefer_zarr is requested or when parquet is absent
        for src in self.source_obs:
            norm_s = _normalize_source_name(src)
            src_dir = self._resolve_obs_source_dir(src)
            has_parquet = src_dir.exists() and any(src_dir.glob("*.parquet"))
            if self.prefer_zarr or not has_parquet:
                candidate_paths: List[Any] = [
                    kwargs.get("zarr_path"),
                    kwargs.get(f"{norm_s}_zarr_path"),
                    kwargs.get(f"{src}_zarr_path"),
                    self.root_dir / "obs" / f"{norm_s}.zarr",
                    self.root_dir / "obs" / f"{norm_s}.zarr.zip",
                    self.root_dir / "obs" / f"{src}.zarr",
                    self.root_dir / "obs" / f"{src}.zarr.zip",
                    src_dir / f"{norm_s}.zarr",
                ]
                for yr in self.years:
                    candidate_paths.append(src_dir / f"{yr}.zarr")
                if src_dir.exists():
                    for zp in sorted(src_dir.glob("*.zarr")):
                        candidate_paths.append(zp)
                for cp in candidate_paths:
                    if cp and Path(cp).exists():
                        try:
                            if str(cp).endswith(".zip"):
                                zds = self._open_zipped_zarr(str(cp), lazy=True)
                            else:
                                zds = self._open_local_zarr_any_version(str(cp), lazy=True)
                            if zds is not None:
                                self._obs_zarr[src] = zds
                                self._obs_zarr[norm_s] = zds
                                break
                        except Exception as err:
                            logger.warning("Could not open local Zarr store at %s: %s", cp, err)

        # Check local partition files on disk
        missing_partition_years = []
        for src in self.source_obs:
            norm_s = _normalize_source_name(src)
            if src in self._obs_zarr or norm_s in self._obs_zarr:
                continue
            src_dir = self._resolve_obs_source_dir(src)
            for yr in self.years:
                if not (src_dir / f"{yr}.parquet").exists():
                    missing_partition_years.append(yr)
        missing_partition_years = sorted(list(set(missing_partition_years)))

        found_local_obs = bool(self._obs_zarr)
        if not found_local_obs:
            for src in self.source_obs:
                src_dir = self._resolve_obs_source_dir(src)
                if src_dir.exists() and any(src_dir.glob("*.parquet")):
                    found_local_obs = True
                    break
        if not found_local_obs and (self.root_dir / "obs").exists():
            if any((self.root_dir / "obs").glob("*.parquet")):
                found_local_obs = True

        # Programmatic Dagster extraction trigger when explicitly enabled via auto_extract=True
        if kwargs.get("auto_extract", False) and missing_partition_years and not found_local_obs and not self.use_hf and not (self.tabular_parquet_path and os.path.exists(self.tabular_parquet_path)):
            try:
                from .extract.apis.dagster_pipeline import materialize_extraction
                materialize_extraction(
                    sources=self.source_obs,
                    years=missing_partition_years,
                    root_dir=self.root_dir,
                    max_workers=getattr(self, "max_workers", None),
                )
                for src in self.source_obs:
                    src_dir = self._resolve_obs_source_dir(src)
                    if src_dir.exists() and any(src_dir.glob("*.parquet")):
                        found_local_obs = True
                        break
            except Exception as err:
                logger.debug("Automatic Dagster materialization skipped: %s", err)

        # Check if local metadata registries exist (either global or source-scoped)
        has_local_registries = any((Path(self.root_dir) / p).exists() for p in [
            "metadata/installation.parquet", "metadata/stations.parquet", "installation.parquet", "stations.parquet", "stations_registry.parquet"
        ]) or any(
            any((self._resolve_obs_source_dir(src) / p).exists() for p in [
                "metadata/installation.parquet", "metadata/stations.parquet", "installation.parquet", "stations.parquet"
            ]) for src in self.source_obs
        )

        # Local cache control flow
        if self._is_local_cache_complete() or has_local_registries:
            self._load_local_registries()
        elif self.use_hf and self.fs is not None:
            for src in self.source_obs:
                os.makedirs(f"{self.root_dir}/obs/{src}", exist_ok=True)
                ds = self._open_zipped_zarr(f"data/obs/{src}.zarr.zip", lazy=True)
                if ds is None:
                    raise ConnectionError(f"Failed to connect to the observation dataset: {src}")
                self._obs_zarr[src] = ds
            self._load_registries()
        elif found_local_obs:
            self._load_or_create_local_registries()
        else:
            logger.info(
                "No local observational data found in %s. Initialized empty dataset. "
                "Use extract_stations(...) or pull_weather_data(...) to fetch observations locally.",
                self.root_dir,
            )
            self.stations_table = pd.DataFrame(
                columns=["latitude", "longitude", "elevation", "name", "network", "country", "start_date"]
            ).set_index(pd.Index([], name="station_id"))
            self.parameters_table = pd.DataFrame(
                columns=["standard_name", "units", "physical_type", "resampling_method", "description"]
            ).set_index(pd.Index([], name="parameter"))
            self.observations = ObservationDataFrame(
                index=pd.DatetimeIndex([], name="time"),
                columns=pd.MultiIndex.from_arrays([[], []], names=["station_id", "parameter"]),
            )
            self.mask = ObservationDataFrame(
                index=pd.DatetimeIndex([], name="time"),
                columns=pd.MultiIndex.from_arrays([[], []], names=["station_id", "parameter"]),
            )

        if self.tabular_parquet_path and os.path.exists(self.tabular_parquet_path):
            self._load_cached_parquet()
        elif hasattr(self, "observations") and not self.observations.empty:
            pass
        elif self._is_local_cache_complete() or (self.use_hf and self._obs_zarr) or bool(self._obs_zarr):
            self._prepare_observations()
        elif hasattr(self, "stations_table") and not self.stations_table.empty:
            self._prepare_observations()

        self._update_station_dates_and_sensor_counts()
        self.interpolate_topography()

    def close(self) -> None:
        """Close all open Zarr/NetCDF file handles held by this dataset instance (`MW-38`)."""
        seen_ids: Set[int] = set()
        for ds in list(getattr(self, "_obs_zarr", {}).values()):
            if ds is not None and id(ds) not in seen_ids:
                seen_ids.add(id(ds))
                try:
                    ds.close()
                except Exception:
                    pass
        topo_ds = getattr(self, "_topo_ds", None)
        if topo_ds is not None and id(topo_ds) not in seen_ids:
            try:
                topo_ds.close()
            except Exception:
                pass
            self._topo_ds = None

    def __enter__(self) -> "MasharikiWeatherDataset":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    @staticmethod
    def _open_local_zarr_any_version(path_str: str, lazy: bool = True) -> xr.Dataset:
        """Open a local Zarr store trying Zarr v3 before Zarr v2 (`MW-55`)."""
        chunks_arg: Any = {} if lazy else None
        for open_kw in (
            {"chunks": chunks_arg, "consolidated": False, "decode_timedelta": False, "zarr_format": 3},
            {"chunks": chunks_arg, "decode_timedelta": False},
            {"chunks": chunks_arg, "consolidated": True, "decode_timedelta": False, "zarr_format": 2},
            {"chunks": chunks_arg, "consolidated": False, "decode_timedelta": False, "zarr_format": 2},
        ):
            try:
                return xr.open_zarr(path_str, **open_kw)
            except Exception:
                continue
        return xr.open_zarr(path_str, chunks=chunks_arg, decode_timedelta=False)

    def _get_path_resolver(self) -> PathResolver:
        """Return the dataset PathResolver (lazily initialized for mocked instances)."""
        resolver = getattr(self, "_path_resolver", None)
        if resolver is None or Path(resolver.root_dir) != Path(self.root_dir):
            resolver = PathResolver(self.root_dir)
            self._path_resolver = resolver
        return resolver

    def _resolve_obs_source_dir(self, source: str) -> Path:
        """
        Locate the local observation directory on disk for a given source via
        ``PathResolver`` (`MW-09`), prioritizing canonical ``obs/{source}`` and
        falling back to legacy Dagster/alias directories with a deprecation warning.
        """
        resolver = self._get_path_resolver()
        norm = _normalize_source_name(source)
        warned_set = getattr(self, "_warned_legacy_dirs", set())
        should_warn = norm not in warned_set
        found = resolver.find_obs_dirs(source, warn_legacy=should_warn)
        if found:
            canonical_dir = resolver.obs_dir(norm)
            if found[0] != canonical_dir:
                warned_set.add(norm)
                self._warned_legacy_dirs = warned_set
            return found[0]
        return resolver.obs_dir(norm)

    def _filter_obs_parquet_files(self, src_dir: Path, norm_source: str) -> List[Path]:
        """
        Scope observation Parquet file discovery strictly to ``self.years`` and active
        aggregation tier (`MW-30`), preventing unrelated years or mixed ``daily``/``sub_daily``
        files from colliding.
        """
        if not src_dir.exists():
            return []
        excluded_stems = {
            "installation",
            "parameters",
            "stations",
            "parameters_registry",
            "stations_registry",
        }
        all_parquets = [
            pf for pf in sorted(src_dir.glob("*.parquet"))
            if pf.stem not in excluded_stems and not pf.name.startswith(".")
        ]
        if not all_parquets:
            return []

        year_set = {int(y) for y in self.years} if getattr(self, "years", None) else set()
        year_re = re.compile(r"(?:^|[_-])((?:19|20)\d{2})(?:[_-]|$)")

        # Filter by configured years whenever filenames embed a 4-digit calendar year
        year_filtered: List[Path] = []
        for pf in all_parquets:
            years_in_name = {int(m.group(1)) for m in year_re.finditer(pf.stem)}
            if year_set and years_in_name:
                if years_in_name.intersection(year_set):
                    year_filtered.append(pf)
            else:
                year_filtered.append(pf)

        if not year_filtered:
            return []

        # Scope to active aggregation tag (prevents mixing daily vs sub_daily CDS In-Situ files)
        agg_pref = getattr(self, "obs_aggregation", None)
        if agg_pref is None and getattr(self, "freq", None):
            freq_low = str(self.freq).lower()
            if freq_low in ("d", "1d"):
                agg_pref = "daily"
            elif any(u in freq_low for u in ("h", "min", "t", "s")):
                agg_pref = "sub_daily"

        def _detect_agg_tag(stem: str) -> Optional[str]:
            low = stem.lower()
            if "sub_daily" in low or "subdaily" in low or "hourly" in low:
                return "sub_daily"
            if "daily" in low:
                return "daily"
            return None

        tags_present = {_detect_agg_tag(pf.stem) for pf in year_filtered} - {None}
        untagged_present = any(_detect_agg_tag(pf.stem) is None for pf in year_filtered)
        if agg_pref == "daily" and "daily" in tags_present:
            year_filtered = [pf for pf in year_filtered if _detect_agg_tag(pf.stem) == "daily"]
        elif agg_pref == "sub_daily":
            exact_sub = [pf for pf in year_filtered if _detect_agg_tag(pf.stem) == "sub_daily"]
            if exact_sub:
                year_filtered = exact_sub
            elif untagged_present:
                year_filtered = [pf for pf in year_filtered if _detect_agg_tag(pf.stem) is None]
        elif len(tags_present) > 1:
            chosen_tag = "sub_daily" if "sub_daily" in tags_present else sorted(tags_present)[0]
            year_filtered = [
                pf for pf in year_filtered
                if _detect_agg_tag(pf.stem) in (chosen_tag, None)
            ]
        elif untagged_present and "daily" in tags_present:
            # Avoid mixing canonical sub-daily YYYY.parquet with YYYY_daily.parquet when unspecified
            year_filtered = [pf for pf in year_filtered if _detect_agg_tag(pf.stem) is None]

        return year_filtered

    def _load_or_create_local_registries(self) -> None:
        """
        Load metadata registries from local disk if available, or construct them
        dynamically by inspecting local Parquet/Zarr observation files (`MW-09`, `MW-10`, `MW-52`).
        """
        st_candidates = [
            Path(self.root_dir) / "metadata" / "installation.parquet",
            Path(self.root_dir) / "metadata" / "stations.parquet",
            Path(self.root_dir) / "installation.parquet",
            Path(self.root_dir) / "stations.parquet",
            Path(self.root_dir) / "stations_registry.parquet",
        ]
        pr_candidates = [
            Path(self.root_dir) / "metadata" / "parameters.parquet",
            Path(self.root_dir) / "parameters.parquet",
            Path(self.root_dir) / "parameters_registry.parquet",
        ]
        for src in self.source_obs:
            src_dir = self._resolve_obs_source_dir(src)
            st_candidates.extend([
                src_dir / "metadata" / "installation.parquet",
                src_dir / "metadata" / "stations.parquet",
                src_dir / "installation.parquet",
                src_dir / "stations.parquet",
            ])
            pr_candidates.extend([
                src_dir / "metadata" / "parameters.parquet",
                src_dir / "parameters.parquet",
                src_dir / "parameters_registry.parquet",
            ])
        st_exists = any(p.exists() for p in st_candidates)
        pr_exists = any(p.exists() for p in pr_candidates)

        if st_exists or pr_exists:
            self._load_local_registries()
        else:
            self.stations_table = pd.DataFrame(
                columns=["latitude", "longitude", "elevation", "name", "network", "country", "start_date"]
            ).set_index(pd.Index([], name="station_id"))
            self.parameters_table = pd.DataFrame(
                columns=["standard_name", "units", "physical_type", "resampling_method", "description"]
            ).set_index(pd.Index([], name="parameter"))
            self._prepare_observations()
            if hasattr(self, "observations") and not self.observations.empty:
                stations = self.observations.columns.get_level_values(0).unique()
                params = self.observations.columns.get_level_values(1).unique()

                # Merge any embedded station metadata captured during _prepare_observations (MW-10)
                embedded_meta = pd.DataFrame()
                if getattr(self, "_extracted_obs_station_meta", None):
                    meta_frames = [
                        df_m for df_m in self._extracted_obs_station_meta.values()
                        if df_m is not None and not df_m.empty
                    ]
                    if meta_frames:
                        embedded_meta = pd.concat(meta_frames)
                        embedded_meta = embedded_meta[~embedded_meta.index.duplicated(keep="first")]

                st_rows = []
                for st in stations:
                    st_str = str(st)
                    sub_st = self.observations[st]
                    valid_idx = sub_st.dropna(how="all").index
                    st_start = valid_idx.min() if len(valid_idx) > 0 else (self.observations.index[0] if len(self.observations) > 0 else pd.NaT)
                    emb = embedded_meta.loc[st_str] if (not embedded_meta.empty and st_str in embedded_meta.index) else None
                    lat_val = float(emb["latitude"]) if (emb is not None and "latitude" in emb and pd.notna(emb["latitude"])) else np.nan
                    lon_val = float(emb["longitude"]) if (emb is not None and "longitude" in emb and pd.notna(emb["longitude"])) else np.nan
                    elev_val = float(emb["elevation"]) if (emb is not None and "elevation" in emb and pd.notna(emb["elevation"])) else np.nan
                    country_val = emb["country"] if (emb is not None and "country" in emb and pd.notna(emb["country"])) else None
                    net_val = (
                        str(emb["network"])
                        if (emb is not None and "network" in emb and pd.notna(emb["network"]))
                        else (self.source_obs[0] if self.source_obs else "tahmo")
                    )
                    name_val = _resolve_physical_station_name(emb if emb is not None else sub_st, fallback_id=st_str)
                    st_rows.append({
                        "station_id": st_str,
                        "latitude": lat_val,
                        "longitude": lon_val,
                        "elevation": elev_val,
                        "name": name_val,
                        "network": net_val,
                        "country": country_val,
                        "start_date": st_start,
                    })
                self.stations_table = pd.DataFrame(st_rows).set_index("station_id")

                # Check if canonical parameter catalog is registered for source (e.g. 33 for TAHMO)
                canonical_source_df = None
                if self.source_obs:
                    src_catalogs: List[pd.DataFrame] = []
                    for src in self.source_obs:
                        src_canonical = _get_canonical_source_parameters(src)
                        if src_canonical is not None:
                            src_catalogs.append(src_canonical.copy())
                    if src_catalogs:
                        canonical_source_df = pd.concat(src_catalogs)
                        canonical_source_df = canonical_source_df[~canonical_source_df.index.duplicated(keep="first")]
                if canonical_source_df is not None:
                    self.parameters_table = canonical_source_df
                else:
                    pr_rows = []
                    for p in params:
                        if _is_metadata_or_qc_column(p):
                            continue
                        spec = resolve_variable_spec(str(p))
                        base_name = p.split("_")[0] if "_" in p else p
                        meta = CANONICAL_VARIABLE_METADATA.get(p, CANONICAL_VARIABLE_METADATA.get(base_name, {}))
                        pr_rows.append({
                            "parameter": p,
                            "standard_name": (spec.cf_standard_name or spec.canonical_name) if spec else meta.get("standard_name", p),
                            "units": spec.canonical_unit if spec else meta.get("units", "unknown"),
                            "physical_type": spec.physical_type if spec else meta.get("physical_type", "PHYSICAL"),
                            "resampling_method": spec.aggregation if spec else meta.get("resampling_method", "mean"),
                            "description": spec.description if spec else meta.get("description", f"Observed parameter {p}"),
                        })
                    self.parameters_table = pd.DataFrame(pr_rows).set_index("parameter") if pr_rows else pd.DataFrame(
                        columns=["standard_name", "units", "physical_type", "resampling_method", "description"]
                    ).set_index(pd.Index([], name="parameter"))

                self._save_station_metadata_registries()

                meta_dir = Path(self.root_dir) / "metadata"
                meta_dir.mkdir(parents=True, exist_ok=True)
                atomic_write_parquet(self.parameters_table, meta_dir / "parameters.parquet", index=True)
                atomic_write_parquet(self.parameters_table, Path(self.root_dir) / "parameters_registry.parquet", index=True)
                for src in self.source_obs:
                    src_dir = self._resolve_obs_source_dir(src)
                    src_meta = src_dir / "metadata"
                    src_meta.mkdir(parents=True, exist_ok=True)
                    atomic_write_parquet(self.parameters_table, src_meta / "parameters.parquet", index=True)

                self._filter_requested_parameters()

    # --- DATASET ACCESSORS & PROPERTIES ---
    @property
    def root(self) -> Path:
        """Convenience alias for root_dir."""
        return Path(self.root_dir)

    @property
    def available_parameters(self) -> List[str]:
        """
        List of all harmonized weather parameter identifiers available in
        local disk catalogs or loaded observations.
        """
        params = set()
        pr_candidates = [
            Path(self.root_dir) / "metadata" / "parameters.parquet",
            Path(self.root_dir) / "parameters.parquet",
            Path(self.root_dir) / "parameters_registry.parquet",
        ]
        for pr_file in pr_candidates:
            if pr_file.exists():
                try:
                    pr_df = pd.read_parquet(pr_file)
                    params.update(pr_df.index.tolist())
                except Exception:
                    pass
        if hasattr(self, "parameters_table") and self.parameters_table is not None and not self.parameters_table.empty:
            params.update(self.parameters_table.index.tolist())
        if hasattr(self, "observations") and self.observations is not None and not self.observations.empty:
            if isinstance(self.observations.columns, pd.MultiIndex):
                params.update(self.observations.columns.get_level_values(1).unique().tolist())
            else:
                params.update(self.observations.columns.tolist())
        return sorted(list(params))

    @property
    def available_years(self) -> List[int]:
        """
        List of temporal calendar years available in local disk partition files.
        """
        years_found = set()
        obs_dir = Path(self.root_dir) / "obs"
        if obs_dir.exists():
            for p in obs_dir.rglob("*.parquet"):
                stem = p.stem
                if stem.isdigit() and len(stem) == 4 and 1900 <= int(stem) <= 2100:
                    years_found.add(int(stem))
                else:
                    for part in stem.split("_"):
                        if part.isdigit() and len(part) == 4 and 1900 <= int(part) <= 2100:
                            years_found.add(int(part))
        gridded_dir = Path(self.root_dir) / "gridded"
        if gridded_dir.exists():
            for p in gridded_dir.rglob("*.zarr"):
                for part in p.stem.split("_"):
                    if part.isdigit() and len(part) == 4 and 1900 <= int(part) <= 2100:
                        years_found.add(int(part))
        if hasattr(self, "observations") and self.observations is not None and not self.observations.empty:
            if isinstance(self.observations.index, pd.DatetimeIndex):
                years_found.update(self.observations.index.year.unique().tolist())
        return sorted(list(years_found))

    @property
    def installation(self) -> pd.DataFrame:
        """Station metadata inventory catalog (installation.parquet)."""
        if hasattr(self, "stations_table") and self.stations_table is not None:
            return self.stations_table
        return pd.DataFrame()

    @installation.setter
    def installation(self, df: pd.DataFrame) -> None:
        self.stations_table = df

    @property
    def stations(self) -> StationList:
        """List of active weather station identifiers."""
        if hasattr(self, "stations_table") and self.stations_table is not None:
            return StationList(self.stations_table.index.tolist())
        return StationList([])

    @stations.setter
    def stations(self, val: Sequence[str]) -> None:
        if hasattr(self, "stations_table") and self.stations_table is not None:
            self.stations_table = self.stations_table.reindex(val)
        else:
            self.stations_table = pd.DataFrame(index=pd.Index(val, name="station_id"))

    @property
    def parameters(self) -> ParameterList:
        """List of currently active/requested weather parameters."""
        if hasattr(self, "parameters_table") and self.parameters_table is not None:
            return ParameterList(self.parameters_table.index.tolist())
        return ParameterList([])

    @parameters.setter
    def parameters(self, val: Sequence[str]) -> None:
        if hasattr(self, "parameters_table") and self.parameters_table is not None:
            self.parameters_table = self.parameters_table.reindex(val)
        else:
            self.parameters_table = pd.DataFrame(index=pd.Index(val, name="parameter"))

    @property
    def num_stations(self) -> int:
        return len(self.stations_table)

    @property
    def num_parameters(self) -> int:
        return len(self.parameters_table)

    @property
    def num_time_steps(self) -> int:
        return len(self.observations)

    @property
    def missing_values(self) -> pd.Series:
        if not hasattr(self, "mask") or self.mask is None or self.mask.empty:
            return pd.Series(dtype="float32", index=self.parameters)
        valid_columns = self.mask.loc[:, self.mask.any()]
        mean_missing = {}
        for param in self.parameters:
            if param in valid_columns.columns.get_level_values(1):
                mean_missing[param] = 1 - valid_columns.xs(param, axis=1, level=1).values.mean()
            else:
                mean_missing[param] = 1.0

        out = pd.Series(mean_missing, name="missing_perc", dtype="float32")
        return out.reindex(self.parameters)

    @staticmethod
    def _match_topo_variables(
        available_vars: Sequence[str],
        requested: Union[str, Sequence[str]],
    ) -> List[str]:
        """
        Case-insensitively match requested topography variable names and their
        cyclical ``_sin`` / ``_cos`` encodings against ``available_vars``.

        Mathematical docstring:
            Input: available_vars of length C_avail, requested of length C_req.
            Output: Ordered subset of available_vars matching requested names or
                    ``{name}_sin`` / ``{name}_cos`` case-insensitively.
        """
        req_list = [requested] if isinstance(requested, str) else list(requested)
        req_lower = {str(r).strip().lower() for r in req_list}
        trig_lower = {f"{r}_sin" for r in req_lower} | {f"{r}_cos" for r in req_lower}
        matched: List[str] = []
        for var_name in available_vars:
            if var_name in ("spatial_ref", "crs"):
                continue
            v_low = var_name.lower()
            if v_low in req_lower or v_low in trig_lower:
                matched.append(var_name)
        return matched

    @property
    def available_topography(self) -> Set[str]:
        """
        Set of available static topographic descriptor variable names.
        """
        if self._topo_ds is not None:
            raw_vars = {
                v for v in self._topo_ds.data_vars
                if v not in ("spatial_ref", "crs")
            }
            clean_vars = {
                v for v in raw_vars
                if not v.lower().endswith("_sin") and not v.lower().endswith("_cos")
            }
            return clean_vars | self.AVAILABLE_TOPOGRAPHY_VARS
        return set(self.AVAILABLE_TOPOGRAPHY_VARS)

    @property
    def topography(self) -> Optional[xr.Dataset]:
        """
        Gridded 2D xarray.Dataset of static topographic terrain fields.
        Lazily loads the dataset if not already loaded into memory/cache.
        """
        if self._topo_ds is None:
            self._topo_ds = self.load_topography()
        return self._topo_ds

    def get_topography_data(
        self,
        variables: Optional[Union[str, Sequence[str]]] = None,
        bbox: Optional[Union[SpatialBoundingBox, Sequence[float], Dict[str, float], str]] = None,
    ) -> xr.Dataset:
        """
        Retrieve gridded topographic fields filtered by variable name(s) and bounding box.

        Mathematical docstring:
            Input:
                variables: Optional sequence of variable names or 'all'.
                bbox: Optional SpatialBoundingBox, preset string, dict, or
                    [lat_min, lon_min, lat_max, lon_max] sequence in EPSG:4326
                    (positional 4-tuples emit DeprecationWarning).
            Output:
                xr.Dataset with shape (latitude, longitude) for each selected variable.

        Args:
            variables: Variable name or sequence of names. If None or 'all', returns all available.
            bbox: SpatialBoundingBox, preset string, or [lat_min, lon_min, lat_max, lon_max].

        Returns:
            xr.Dataset: The requested gridded topography slice.
        """
        ds = self.topography
        if ds is None:
            raise FileNotFoundError("Could not load topography data from local cache or remote Hugging Face.")

        if variables is not None and variables != "all":
            expanded_vars = self._match_topo_variables(list(ds.data_vars), variables)
            if not expanded_vars:
                raise ValueError(f"None of the requested variables {variables} are in available topography.")
            ds = ds[expanded_vars]

        if bbox is not None:
            parsed_bbox = parse_spatial_bbox(bbox)
            if parsed_bbox is not None:
                lat_dim, lon_dim = find_spatial_dimensions(ds)
                ds = slice_bbox_lon_aware(
                    ds,
                    parsed_bbox,
                    lat_dim=lat_dim or "latitude",
                    lon_dim=lon_dim or "longitude",
                )

        return ds

    def load(self) -> ObservationDataFrame:
        """
        Eagerly loads and prepares processed, harmonized, quality-filtered observations into active memory.

        Mathematical docstring:
            Observation tensor shape: (T_timestamps, N_stations, C_parameters).
            Returns tabular MultiIndex representation of shape (T_timestamps, N_stations * C_parameters).

        Returns:
            ObservationDataFrame: Harmonized observations DataFrame with MultiIndex columns (station_id, parameter).
        """
        if not hasattr(self, "observations") or self.observations is None or self.observations.empty:
            self._prepare_observations()
        return self.observations

    def load_raw(self) -> ObservationDataFrame:
        """
        Loads raw unresampled, unmasked observations DataFrame for exploratory quality control.

        Mathematical docstring:
            Returns raw tabular MultiIndex representation of shape (T_raw_timestamps, N_stations * C_raw_parameters).

        Returns:
            ObservationDataFrame: Unresampled, unmasked raw observations DataFrame.
        """
        return self._load_raw_observations()

    def _load_raw_observations(self) -> ObservationDataFrame:
        """
        Read raw observation files without temporal resampling or quality masking/imputation.
        Supports ordinal-slot TAHMO Zarr stores (`MW-11`), GHCN Parquet station preservation
        (`MW-12`), and year/aggregation-scoped Parquet loading (`MW-30`).
        """
        yearly_dfs: List[pd.DataFrame] = []
        for src in self.source_obs:
            norm_s = _normalize_source_name(src)
            src_dir = self._resolve_obs_source_dir(src)
            zds = self._obs_zarr.get(src) if src in self._obs_zarr else self._obs_zarr.get(norm_s)
            p_files = self._filter_obs_parquet_files(src_dir, norm_s)
            use_zarr = (self.prefer_zarr and zds is not None) or (zds is not None and not p_files)
            src_loaded = False

            if use_zarr and zds is not None:
                df_z = _read_obs_zarr_to_long_frame(zds, norm_s, years=self.years)
                if not df_z.empty:
                    yearly_dfs.append(_tag_source(df_z, norm_s))
                    src_loaded = True
                else:
                    df_z_all = _read_obs_zarr_to_long_frame(zds, norm_s, years=None)
                    if not df_z_all.empty:
                        yearly_dfs.append(_tag_source(df_z_all, norm_s))
                        src_loaded = True

            if not src_loaded:
                for year in self.years:
                    p_path = src_dir / f"{year}.parquet"
                    if p_path.exists():
                        df_y = _unflatten_station_parquet_if_needed(pd.read_parquet(p_path), norm_s, p_path.stem)
                        yearly_dfs.append(_tag_source(df_y, norm_s))
                        src_loaded = True
                    elif zds is not None:
                        df_z_yr = _read_obs_zarr_to_long_frame(zds, norm_s, years=[year])
                        if not df_z_yr.empty:
                            yearly_dfs.append(_tag_source(df_z_yr, norm_s))
                            src_loaded = True

            if not src_loaded and p_files:
                for pf in p_files:
                    try:
                        df_p = pd.read_parquet(pf)
                        df_p = _normalize_time_column(df_p)
                        if "time" not in df_p.columns:
                            continue
                        df_p = _unflatten_station_parquet_if_needed(df_p, norm_s, pf.stem)
                        yearly_dfs.append(_tag_source(df_p, norm_s))
                    except Exception:
                        pass

        if not yearly_dfs:
            return ObservationDataFrame()

        full_df = pd.concat(yearly_dfs, ignore_index=True, sort=False)
        full_df = canonicalize_station_columns(full_df, warn_legacy=False)
        full_df = _normalize_time_column(full_df)
        full_df = full_df.drop(columns=["__source__"], errors="ignore")

        obs_df = _pivot_observations_to_multiindex(full_df)
        return ObservationDataFrame(obs_df)

    def resample(
        self,
        freq: str,
        aggregation_methods: Optional[Dict[str, str]] = None,
    ) -> "MasharikiWeatherDataset":
        r"""
        Resample the dataset observations to a new temporal frequency while preserving
        physical conservation laws (flux summation, thermodynamic state averaging).

        Mathematical docstring:
            Input observation shape: (T_in, N_stations * C_parameters) at freq f_in.
            Output observation shape: (T_out, N_stations * C_parameters) at freq f_out.
            Physical conservation:
                - Precipitation and radiative flux variables are summed:
                  Y_flux[t] = \sum_{k \in \Delta t} X_flux[k] with min_count=1.
                - Thermodynamic state variables (temperature, dewpoint, pressure, wind) are averaged:
                  Y_state[t] = \frac{1}{|\Delta t|} \sum_{k \in \Delta t} X_state[k].
                - Quality mask:
                  M_out[t] = \bigvee_{k \in \Delta t} M_in[k].

        Args:
            freq: Target temporal frequency string (e.g. 'h', '3h', 'D').
            aggregation_methods: Optional custom variable-to-method dictionary overrides.

        Returns:
            MasharikiWeatherDataset: A new resampled dataset instance.
        """
        import copy
        new_ds = copy.copy(self)
        try:
            new_freq = pd.tseries.frequencies.to_offset(freq).freqstr
        except ValueError:
            raise ValueError(f"Value '{freq}' is not a valid pandas frequency string.")
        new_ds.freq = new_freq

        current_agg = dict(getattr(self, "aggregation_methods", {}) or {})
        if aggregation_methods is not None:
            current_agg.update(aggregation_methods)
        new_ds.aggregation_methods = current_agg

        if hasattr(self, "observations") and self.observations is not None and not self.observations.empty:
            agg_dict = new_ds._build_aggregation_dict(self.observations.columns)
            res_obj = self.observations.resample(new_freq)

            methods: Dict[str, List[Any]] = {}
            for col, m in agg_dict.items():
                methods.setdefault(m, []).append(col)

            resampled_dfs = []
            for method, cols in methods.items():
                if method == "sum":
                    resampled_dfs.append(res_obj[cols].sum(min_count=1))
                elif method == "max":
                    resampled_dfs.append(res_obj[cols].max())
                else:
                    resampled_dfs.append(res_obj[cols].mean())

            new_obs = pd.concat(resampled_dfs, axis=1).sort_index(axis=1)
            new_ds.observations = ObservationDataFrame(new_obs)

            if hasattr(self, "mask") and self.mask is not None and not self.mask.empty:
                new_ds.mask = ObservationDataFrame(self.mask.resample(new_freq).max().astype(bool))
            else:
                new_ds.mask = ObservationDataFrame(~new_ds.observations.isna())

        return new_ds

    def _is_local_cache_complete(self) -> bool:
        has_stations = any((Path(self.root_dir) / p).exists() for p in [
            "metadata/installation.parquet", "metadata/stations.parquet", "installation.parquet", "stations.parquet", "stations_registry.parquet"
        ]) or any(
            any((self._resolve_obs_source_dir(src) / p).exists() for p in [
                "metadata/installation.parquet", "metadata/stations.parquet", "installation.parquet", "stations.parquet"
            ]) for src in self.source_obs
        )
        has_params = any((Path(self.root_dir) / p).exists() for p in [
            "metadata/parameters.parquet", "parameters.parquet", "parameters_registry.parquet"
        ]) or any(
            any((self._resolve_obs_source_dir(src) / p).exists() for p in [
                "metadata/parameters.parquet", "parameters.parquet"
            ]) for src in self.source_obs
        )
        if not (has_stations and has_params):
            return False

        for src in self.source_obs:
            norm_s = _normalize_source_name(src)
            if self.prefer_zarr and (src in self._obs_zarr or norm_s in self._obs_zarr):
                continue
            src_dir = self._resolve_obs_source_dir(src)
            for year in self.years:
                p_path = src_dir / f"{year}.parquet"
                if not p_path.exists():
                    if src not in self._obs_zarr and norm_s not in self._obs_zarr:
                        return False

        return True
  
    def _load_cached_parquet(self) -> None:
        """
        Load a cached tabular observation Parquet file, normalizing index to tz-naive UTC,
        sorting chronologically, and populating ``_column_sources`` (`MW-33`).
        """
        if self.tabular_parquet_path and os.path.exists(self.tabular_parquet_path):
            raw_obs = pd.read_parquet(self.tabular_parquet_path)
            if not isinstance(raw_obs.index, pd.DatetimeIndex):
                raw_obs = _normalize_time_column(raw_obs)
                if "time" in raw_obs.columns:
                    raw_obs = raw_obs.set_index("time")
            idx = pd.DatetimeIndex(pd.to_datetime(raw_obs.index, utc=True)).tz_convert("UTC").tz_localize(None)
            raw_obs.index = idx.rename("time")
            raw_obs = raw_obs.sort_index()

            if not isinstance(raw_obs.columns, pd.MultiIndex):
                tuples = []
                for col in raw_obs.columns:
                    if isinstance(col, tuple) and len(col) == 2:
                        tuples.append(col)
                    elif isinstance(col, str) and "_" in col:
                        parts = col.split("_", 1)
                        tuples.append((parts[0], parts[1]))
                    else:
                        tuples.append((str(col), "value"))
                raw_obs.columns = pd.MultiIndex.from_tuples(tuples, names=["station_id", "parameter"])
            elif raw_obs.columns.nlevels == 2:
                raw_obs.columns.names = ["station_id", "parameter"]

            raw_obs = raw_obs.sort_index(axis=1)

            self.observations = ObservationDataFrame(raw_obs)
            self.mask = ObservationDataFrame(~self.observations.isna())
            self.mask.columns.names = ["station_id", "parameter"]
            if self.imputation_method == "locf":
                self.observations = ObservationDataFrame(self.observations.ffill())
                self.observations.columns.names = ["station_id", "parameter"]
            elif self.imputation_method == "zero":
                self.observations = ObservationDataFrame(self.observations.fillna(0))
                self.observations.columns.names = ["station_id", "parameter"]
            elif self.imputation_method is not None:
                raise ValueError(f"Invalid imputation method: {self.imputation_method}.")

            default_src = self.source_obs[0] if self.source_obs else "tahmo"
            self._column_sources = {
                (str(col[0]), str(col[1])): _normalize_source_name(default_src)
                for col in self.observations.columns
            }

            stations = self.observations.columns.get_level_values(0).unique()
            parameters = self.observations.columns.get_level_values(1).unique()
            self.stations_table = pd.DataFrame(index=stations)
            self.stations_table.index.name = "station_id"
            self.parameters_table = pd.DataFrame(index=parameters)
            self.parameters_table.index.name = "parameter"

        else:
            self.observations = ObservationDataFrame(
                index=pd.DatetimeIndex([], name="time"),
                columns=pd.MultiIndex.from_arrays([[], []], names=["station_id", "parameter"]),
            )
            self.mask = ObservationDataFrame(
                index=pd.DatetimeIndex([], name="time"),
                columns=pd.MultiIndex.from_arrays([[], []], names=["station_id", "parameter"]),
            )
            self.stations_table = pd.DataFrame()
            self.parameters_table = pd.DataFrame()

    def _normalize_opened_gridded_dataset(self, ds: Optional[xr.Dataset]) -> Optional[xr.Dataset]:
        """
        Enforce WGS 84 coordinate compliance (``[0, 360) -> [-180, 180]``, ascending
        lat/lon, ``(y, x)`` normalization) on gridded stores opened by
        ``_open_zipped_zarr`` and ``_open_gridded_zarr``, preserving ``ds._close``.
        """
        if ds is None:
            return None

        def _chain_close(target: Optional[xr.Dataset]) -> Optional[xr.Dataset]:
            if target is not None and target is not ds and hasattr(target, "set_close"):
                prev_close = getattr(target, "_close", None)

                def _close_chained() -> None:
                    try:
                        if callable(prev_close):
                            prev_close()
                    finally:
                        try:
                            ds.close()
                        except Exception:
                            pass

                target.set_close(_close_chained)
            return target

        try:
            lat_dim, lon_dim = find_spatial_dimensions(ds)
            if lat_dim is None or lon_dim is None:
                return _chain_close(self._standardize_coordinates(ds))

            needs_name_std = lat_dim not in ("lat", "latitude") or lon_dim not in ("lon", "longitude")
            try:
                std = enforce_wgs84_crs(
                    ds,
                    standardize_names=needs_name_std,
                    wrap_lon_to_180=True,
                    sort_coords=True,
                )
                if "spatial_ref" in std.data_vars:
                    std = std.set_coords("spatial_ref")
                return _chain_close(std)
            except Exception as exc:
                logger.debug("Falling back to coordinate orientation check: %s", exc)
                return _chain_close(self._standardize_coordinates(ds))
        except BaseException:
            try:
                ds.close()
            except Exception:
                pass
            raise

    def _open_zipped_zarr(self, rel_path: str, lazy: bool = True) -> Optional[xr.Dataset]:
        """
        Open a zipped Zarr dataset from Hugging Face or local path, ensuring
        underlying fsspec / file handles are closed cleanly on error or close.
        """
        # 1. Prioritize Local Zipped Archives if available (Offline Mode)
        local_path_1 = f"{self.root_dir}/{rel_path.replace('data/', '')}"
        local_path_2 = f"{self.root_dir}/{rel_path}"

        local_zip = None
        if os.path.exists(local_path_1):
            local_zip = local_path_1
        elif os.path.exists(local_path_2):
            local_zip = local_path_2
        elif os.path.exists(rel_path):
            local_zip = rel_path

        def _attach_close_hook(ds_obj: xr.Dataset, *handles: Any) -> xr.Dataset:
            prev_close = getattr(ds_obj, "_close", None)
            extra_handles = [h for h in handles if h is not None and h is not ds_obj]

            def _close_all() -> None:
                try:
                    if callable(prev_close):
                        prev_close()
                finally:
                    for h in extra_handles:
                        try:
                            if hasattr(h, "close"):
                                h.close()
                            fs_obj = getattr(h, "fs", None)
                            if fs_obj is not None and hasattr(fs_obj, "close"):
                                fs_obj.close()
                        except Exception:
                            pass

            if hasattr(ds_obj, "set_close"):
                ds_obj.set_close(_close_all)
            return ds_obj

        def _open_zarr_mapper(mapper: Any, chunks_arg: Any) -> xr.Dataset:
            for open_kw in (
                {"chunks": chunks_arg, "consolidated": False, "decode_timedelta": False, "zarr_format": 3},
                {"chunks": chunks_arg, "consolidated": True, "decode_timedelta": False, "zarr_format": 2},
                {"chunks": chunks_arg, "consolidated": False, "decode_timedelta": False, "zarr_format": 2},
            ):
                try:
                    return xr.open_zarr(mapper, **open_kw)
                except Exception:
                    continue
            return xr.open_zarr(mapper, chunks=chunks_arg, decode_timedelta=False)

        if local_zip:
            zip_uri = f"zip://::{Path(local_zip).resolve().as_uri()}"
            zip_mapper = fsspec.get_mapper(zip_uri)
            chunks = {} if lazy else None
            ds = None
            try:
                ds = _open_zarr_mapper(zip_mapper, chunks)
                if not lazy:
                    ds = ds.load()
                std_ds = self._normalize_opened_gridded_dataset(ds)
                assert std_ds is not None
                if not lazy:
                    _attach_close_hook(ds, zip_mapper)
                    ds.close()
                    return std_ds
                return _attach_close_hook(std_ds, ds, zip_mapper)
            except Exception:
                if ds is not None:
                    try:
                        ds.close()
                    except Exception:
                        pass
                try:
                    fs_obj = getattr(zip_mapper, "fs", None)
                    if fs_obj is not None and hasattr(fs_obj, "close"):
                        fs_obj.close()
                except Exception:
                    pass
                raise

        # 2. Fallback to Hugging Face Remote Streaming if enabled
        if not getattr(self, "use_hf", False) or self.fs is None:
            return None

        full_path = f"hf://datasets/{self.repo_id}/{rel_path}"
        remote_file = None
        zip_mapper = None
        ds = None
        try:
            if not self.fs.exists(full_path):
                logger.warning("Remote dataset not found: %s", full_path)
                return None

            remote_file = self.fs.open(full_path)
            zip_mapper = fsspec.get_mapper("zip://", fo=remote_file)
            chunks = {} if lazy else None
            ds = _open_zarr_mapper(zip_mapper, chunks)
            if not lazy:
                ds = ds.load()
                std_ds = self._normalize_opened_gridded_dataset(ds)
                try:
                    ds.close()
                finally:
                    for h in (zip_mapper, remote_file):
                        if h is not None:
                            try:
                                if hasattr(h, "close"):
                                    h.close()
                                fs_obj = getattr(h, "fs", None)
                                if fs_obj is not None and hasattr(fs_obj, "close"):
                                    fs_obj.close()
                            except Exception:
                                pass
                return std_ds

            std_ds = self._normalize_opened_gridded_dataset(ds)
            assert std_ds is not None
            _attach_close_hook(std_ds, ds, zip_mapper, remote_file)
            remote_file = None
            zip_mapper = None
            return std_ds

        except Exception as e:
            if ds is not None:
                try:
                    ds.close()
                except Exception:
                    pass
            for h in (zip_mapper, remote_file):
                if h is not None:
                    try:
                        if hasattr(h, "close"):
                            h.close()
                        fs_obj = getattr(h, "fs", None)
                        if fs_obj is not None and hasattr(fs_obj, "close"):
                            fs_obj.close()
                    except Exception:
                        pass
            logger.warning("Could not open remote %s: %s", rel_path, e)
            return None

    def _open_gridded_zarr(
        self,
        group: str,
        year: int,
        lazy: bool = True,
        _allow_rechunk: bool = True,
    ) -> Optional[xr.Dataset]:
        """
        Resolve and open gridded Zarr stores by optimization tier.
        Supports one-shot non-recursive rechunking when ``self.rechunk=True``.
        """
        optimized_path = f"{self.root_dir}/optimized/{group}/{year}.zarr"
        resolver = self._get_path_resolver()
        gridded_dirs = resolver.find_gridded_dirs(group, warn_legacy=False)
        candidate_local_paths = [
            f"{self.root_dir}/gridded/{group}/{year}.zarr",
            f"{self.root_dir}/gridded/{group}/{group}_{year}.zarr",
            f"{self.root_dir}/gridded/{group}/zarr/{year}.zarr",
            f"{self.root_dir}/gridded/{group}/zarr/IMERG_{year}.zarr",
        ]
        for gdir in gridded_dirs:
            for cand in (
                str(gdir / f"{year}.zarr"),
                str(gdir / f"{group}_{year}.zarr"),
                str(gdir / "zarr" / f"{year}.zarr"),
            ):
                if cand not in candidate_local_paths:
                    candidate_local_paths.append(cand)
        local_path = next((p for p in candidate_local_paths if os.path.exists(p)), candidate_local_paths[0])

        def _open_zarr_any_version(p_str: str, chunks_arg: Any) -> xr.Dataset:
            for open_kw in (
                {"chunks": chunks_arg, "consolidated": False, "decode_timedelta": False, "zarr_format": 3},
                {"chunks": chunks_arg, "decode_timedelta": False},
                {"chunks": chunks_arg, "consolidated": True, "decode_timedelta": False, "zarr_format": 2},
                {"chunks": chunks_arg, "consolidated": False, "decode_timedelta": False, "zarr_format": 2},
            ):
                try:
                    return xr.open_zarr(p_str, **open_kw)
                except Exception:
                    continue
            return xr.open_zarr(p_str, chunks=chunks_arg, decode_timedelta=False)

        # 1. Prioritize Daily Optimized Tier (O(1) Fetch)
        if os.path.exists(optimized_path):
            ds = _open_zarr_any_version(optimized_path, {} if lazy else None)
            return self._normalize_opened_gridded_dataset(ds)

        # 2. Check Raw Download Tier
        if os.path.exists(local_path):
            # Automated Optimization Hook (non-recursive fallback if rechunking fails)
            if getattr(self, "rechunk", False) and _allow_rechunk:
                rechunk_ok = False
                try:
                    rechunk_ok = bool(
                        rechunk_dataset(
                            local_path,
                            optimized_path,
                            time_chunks=24,
                            swap=getattr(self, "swap", False),
                        )
                    )
                except Exception as exc:
                    logger.warning(
                        "Rechunking failed for %s (%s); falling back to raw store: %s",
                        local_path,
                        group,
                        exc,
                    )
                    rechunk_ok = False
                if rechunk_ok:
                    return self._open_gridded_zarr(group, year, lazy, _allow_rechunk=False)

            if os.path.exists(local_path):
                ds = _open_zarr_any_version(local_path, {} if lazy else None)
                return self._normalize_opened_gridded_dataset(ds)
            if os.path.exists(optimized_path):
                ds = _open_zarr_any_version(optimized_path, {} if lazy else None)
                return self._normalize_opened_gridded_dataset(ds)

        # 3. Fallback to Hugging Face lazy streaming pipeline if enabled
        if getattr(self, "use_hf", False) and self.fs is not None:
            remote_ds = self._open_zipped_zarr(f"data/{group}/{year}.zarr.zip", lazy)
            if remote_ds is not None:
                return remote_ds

        # 4. Timeless topography fallback when queried as a gridded group
        if group == "topography":
            return self.topography
        return None
        
    def _download_hf_gridded_datasets(
        self,
        groups: List[str],
        years: Optional[Union[int, List[int]]] = None,
        force: bool = False,
        optimize: bool = False,
        swap: Optional[bool] = None,
        num_workers: int = 16,
    ) -> None:
        """
        Single-Pass Ingest: Downloads Hugging Face Zarr arrays atomically onto disk (`MW-41`).
        Honors ``force=True`` and stages writes into sibling UUID ``.tmp`` paths before swap.
        """
        self._validate_groups(groups)
        target_years = [years] if isinstance(years, int) else (years or self.years)
        target_years = self._validate_years(target_years)
        should_swap = swap if swap is not None else getattr(self, "swap", False)

        for group in groups:
            for year in target_years:
                local_path = f"{self.root_dir}/gridded/{group}/{year}.zarr"
                optimized_path = f"{self.root_dir}/optimized/{group}/{year}.zarr"

                # Honor force=True (`MW-41`): only skip existing tiers when force=False
                if not force:
                    if os.path.exists(optimized_path):
                        logger.info("Skipping %s %s: Optimized tier already present.", group, year)
                        continue
                    if not optimize and os.path.exists(local_path):
                        logger.info("Skipping %s %s: Raw tier already present.", group, year)
                        continue

                target_write_path = optimized_path if optimize else local_path

                logger.info(
                    "Streaming %s %s directly into %s format...",
                    group,
                    year,
                    "Optimized" if optimize else "Raw",
                )

                ds = self._open_zipped_zarr(f"data/{group}/{year}.zarr.zip", lazy=True)
                if ds is None:
                    continue

                try:
                    os.makedirs(os.path.dirname(os.path.abspath(target_write_path)), exist_ok=True)
                    if not optimize:
                        atomic_write_zarr(ds, Path(local_path), zarr_format=3, consolidated=False)
                        logger.info("Cached %s %s at %s", group, year, local_path)
                        continue

                    chunks_dict = {
                        dim: (DEFAULT_TIME_CHUNKS if dim == "time" else min(256, int(ds.sizes[dim])))
                        for dim in ds.dims
                    }
                    ds_chunked = ds.chunk(chunks_dict)
                    encoding = get_zarr_encoding(ds_chunked, DEFAULT_TIME_CHUNKS)

                    if dask is not None and ProgressBar is not None:
                        with dask.config.set(scheduler="threads", num_workers=num_workers):
                            with ProgressBar():
                                atomic_write_zarr(
                                    ds_chunked,
                                    Path(target_write_path),
                                    zarr_format=3,
                                    consolidated=False,
                                    encoding=encoding,
                                )
                    else:
                        atomic_write_zarr(
                            ds_chunked,
                            Path(target_write_path),
                            zarr_format=3,
                            consolidated=False,
                            encoding=encoding,
                        )

                    logger.info("Ingested %s %s at %s", group, year, target_write_path)

                    if optimize and should_swap and os.path.exists(local_path):
                        shutil.rmtree(local_path)
                finally:
                    try:
                        ds.close()
                    except Exception:
                        pass

    def download_gridded_datasets(
        self,
        groups: List[str],
        years: Optional[Union[int, List[int]]] = None,
        force: bool = False,
        optimize: bool = False,
        swap: Optional[bool] = None,
        num_workers: int = 16,
    ) -> None:
        """
        Deprecated 1-release shim (`DEC-032`, `MW-59`).

        Use ``load_gridded_datasets(..., cache_local=True, force=..., optimize=...)`` instead.
        Slated for removal in release ``0.4.0``.
        """
        warnings.warn(
            "MasharikiWeatherDataset.download_gridded_datasets() is deprecated and will be "
            "removed in 0.4.0; use load_gridded_datasets(..., cache_local=True, force=..., "
            "optimize=...) instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        self._download_hf_gridded_datasets(
            groups=groups,
            years=years,
            force=force,
            optimize=optimize,
            swap=swap,
            num_workers=num_workers,
        )

    def _load_registries(self) -> None:
        # Merge coordinates and parameter meta across all networks from Hugging Face
        st_dfs: List[pd.DataFrame] = []
        pr_dfs: List[pd.DataFrame] = []

        for src, ds in self._obs_zarr.items():
            df_s = pd.DataFrame(
                {
                    "latitude": ds.lat.values if "lat" in ds.coords else np.nan,
                    "longitude": ds.lon.values if "lon" in ds.coords else np.nan,
                    "network": src,
                },
                index=ds.station.values,
            )
            df_s.index.name = "station_id"
            st_dfs.append(df_s)

            df_p = pd.DataFrame(
                {
                    "unit": [ds[p].attrs.get("units", "unknown") for p in ds.data_vars],
                },
                index=list(ds.data_vars),
            )
            pr_dfs.append(df_p)

        if st_dfs:
            self.stations_table = pd.concat(st_dfs)
            self.stations_table = self.stations_table[
                ~self.stations_table.index.duplicated(keep="first")
            ]
        else:
            self.stations_table = pd.DataFrame(
                columns=["latitude", "longitude", "elevation", "name", "network", "country", "start_date"]
            ).set_index(pd.Index([], name="station_id"))

        if pr_dfs:
            self.parameters_table = pd.concat(pr_dfs)
            self.parameters_table = self.parameters_table[
                ~self.parameters_table.index.duplicated(keep="first")
            ]
        else:
            self.parameters_table = pd.DataFrame(
                columns=["unit"]
            ).set_index(pd.Index([], name="parameter"))

        if not st_dfs and not pr_dfs:
            if not hasattr(self, "observations"):
                self.observations = ObservationDataFrame(
                    index=pd.DatetimeIndex([], name="time"),
                    columns=pd.MultiIndex.from_arrays([[], []], names=["station_id", "parameter"]),
                )
            if not hasattr(self, "mask"):
                self.mask = ObservationDataFrame(
                    index=pd.DatetimeIndex([], name="time"),
                    columns=pd.MultiIndex.from_arrays([[], []], names=["station_id", "parameter"]),
                )
            return

        # Save to local cache atomically (`MW-41`)
        os.makedirs(self.root_dir, exist_ok=True)
        atomic_write_parquet(
            self.stations_table, Path(self.root_dir) / "stations_registry.parquet", index=True
        )
        atomic_write_parquet(
            self.parameters_table, Path(self.root_dir) / "parameters_registry.parquet", index=True
        )

        self._filter_requested_parameters()

    def _load_local_registries(self) -> None:
        """
        Load metadata catalogs scoped only to active observation sources.

        Prioritizes source-specific catalogs (obs/{src}/metadata/); concatenates
        catalogs across multi-source selections; canonicalizes legacy station columns
        (`station_code`, `primary_station_id`, `lat`, `lon`, `elevationmsl`) (`MW-09`).
        """
        # --- 1. Load Station Catalog ---
        source_st_dfs: List[pd.DataFrame] = []
        if self.source_obs:
            for src in self.source_obs:
                src_dir = self._resolve_obs_source_dir(src)
                st_candidates = [
                    src_dir / "metadata" / "installation.parquet",
                    src_dir / "metadata" / "stations.parquet",
                    src_dir / "installation.parquet",
                    src_dir / "stations.parquet",
                ]
                for p in st_candidates:
                    if p.exists():
                        try:
                            df = pd.read_parquet(p)
                            if df.index.name in ("station_id", "station_code", "primary_station_id", "station"):
                                df = df.reset_index()
                            df = canonicalize_station_columns(df, warn_legacy=True)
                            if "station_id" in df.columns:
                                df = df.set_index("station_id")
                            if "network" not in df.columns:
                                df["network"] = _normalize_source_name(src)
                            source_st_dfs.append(df)
                            break
                        except Exception as err:
                            logger.debug("Failed reading source station catalog %s: %s", p, err)

        if source_st_dfs:
            self.stations_table = pd.concat(source_st_dfs)
            self.stations_table = self.stations_table[~self.stations_table.index.duplicated(keep="first")]
        else:
            global_candidates = [
                Path(self.root_dir) / "metadata" / "installation.parquet",
                Path(self.root_dir) / "metadata" / "stations.parquet",
                Path(self.root_dir) / "installation.parquet",
                Path(self.root_dir) / "stations.parquet",
                Path(self.root_dir) / "stations_registry.parquet",
            ]
            loaded_st = False
            for st_p in global_candidates:
                if st_p.exists():
                    try:
                        df = pd.read_parquet(st_p)
                        if df.index.name in ("station_id", "station_code", "primary_station_id", "station"):
                            df = df.reset_index()
                        df = canonicalize_station_columns(df, warn_legacy=True)
                        if "station_id" in df.columns:
                            df = df.set_index("station_id")
                        self.stations_table = df
                        loaded_st = True
                        break
                    except Exception as err:
                        logger.debug("Failed reading global station catalog %s: %s", st_p, err)
            if not loaded_st:
                self.stations_table = pd.DataFrame(
                    columns=["latitude", "longitude", "elevation", "name", "network", "country", "start_date"]
                ).set_index(pd.Index([], name="station_id"))

            # Filter by network if network column exists and self.source_obs is provided
            if hasattr(self, "stations_table") and not self.stations_table.empty and self.source_obs and "network" in self.stations_table.columns:
                norm_sources = {_normalize_source_name(s) for s in self.source_obs} | {str(s).lower() for s in self.source_obs}
                mask = self.stations_table["network"].astype(str).str.lower().apply(
                    lambda x: _normalize_source_name(x) in norm_sources or x in norm_sources
                )
                if mask.any():
                    self.stations_table = self.stations_table[mask]

        if hasattr(self, "stations_table") and not self.stations_table.empty:
            # 1. Coalesce station elevation from metadata aliases
            elev_aliases = ["elevation", "elevationmsl", "height_of_station_above_sea_level", "elev", "altitude", "z", "dem", "DEM"]
            found_elev = [c for c in elev_aliases if c in self.stations_table.columns]
            if "elevation" not in self.stations_table.columns:
                self.stations_table["elevation"] = np.nan
            for c in found_elev:
                self.stations_table["elevation"] = self.stations_table["elevation"].fillna(
                    pd.to_numeric(self.stations_table[c], errors="coerce")
                )

            if "start_date" in self.stations_table.columns:
                self.stations_table["start_date"] = pd.to_datetime(self.stations_table["start_date"], errors="coerce")
            if "name" not in self.stations_table.columns:
                if "station_name" in self.stations_table.columns:
                    self.stations_table["name"] = self.stations_table["station_name"]
                else:
                    self.stations_table["name"] = self.stations_table.index.astype(str)
            for s in self.stations_table.index:
                s_name = self.stations_table.loc[s, "name"]
                if pd.isna(s_name) or str(s_name).strip().lower() in ("nan", "none", "") or str(s_name) == str(s):
                    resolved = _resolve_physical_station_name(self.stations_table.loc[s], fallback_id=str(s))
                    self.stations_table.loc[s, "name"] = resolved
            self.stations_table = self.stations_table.drop(
                columns=["station_name", "end_date", "sensor_count"], errors="ignore"
            )

        # --- 2. Load Parameters Catalog ---
        source_pr_dfs: List[pd.DataFrame] = []
        if self.source_obs:
            for src in self.source_obs:
                src_dir = self._resolve_obs_source_dir(src)
                pr_candidates = [
                    src_dir / "metadata" / "parameters.parquet",
                    src_dir / "parameters.parquet",
                    src_dir / "parameters_registry.parquet",
                ]
                src_canonical = _get_canonical_source_parameters(src)
                loaded_src_df = None
                for p in pr_candidates:
                    if p.exists():
                        try:
                            df = pd.read_parquet(p)
                            if "parameter" in df.columns:
                                df = df.set_index("parameter")
                            # Check if file contains fewer parameters than canonical source catalog
                            if src_canonical is not None and len(df) < len(src_canonical):
                                logger.info(
                                    "Stale parameter catalog at %s contains %d parameters; overriding with canonical %d parameters.",
                                    p, len(df), len(src_canonical),
                                )
                                df = src_canonical.copy()
                                try:
                                    df.to_parquet(p)
                                except Exception:
                                    pass
                            loaded_src_df = df
                            break
                        except Exception as err:
                            logger.debug("Failed reading source parameter catalog %s: %s", p, err)

                if loaded_src_df is None and src_canonical is not None:
                    loaded_src_df = src_canonical.copy()

                if loaded_src_df is not None:
                    source_pr_dfs.append(loaded_src_df)

        if source_pr_dfs:
            self.parameters_table = pd.concat(source_pr_dfs)
            self.parameters_table = self.parameters_table[~self.parameters_table.index.duplicated(keep="first")]
        else:
            global_pr_candidates = [
                Path(self.root_dir) / "metadata" / "parameters.parquet",
                Path(self.root_dir) / "parameters.parquet",
                Path(self.root_dir) / "parameters_registry.parquet",
            ]
            loaded_pr = False
            for pr_p in global_pr_candidates:
                if pr_p.exists():
                    try:
                        df = pd.read_parquet(pr_p)
                        if "parameter" in df.columns:
                            df = df.set_index("parameter")
                        self.parameters_table = df
                        loaded_pr = True
                        break
                    except Exception as err:
                        logger.debug("Failed reading global parameter catalog %s: %s", pr_p, err)
            if not loaded_pr:
                self.parameters_table = pd.DataFrame(
                    columns=["standard_name", "units", "physical_type", "resampling_method", "description"]
                ).set_index(pd.Index([], name="parameter"))

            # If canonical source catalog exists and self.parameters_table has fewer parameters, override with canonical
            if self.source_obs:
                for src in self.source_obs:
                    src_canonical = _get_canonical_source_parameters(src)
                    if src_canonical is not None:
                        if self.parameters_table.empty or len(self.parameters_table) < len(src_canonical):
                            self.parameters_table = src_canonical.copy()

            # Scope self.parameters_table to parameters relevant to requested sources if fallback to global
            if hasattr(self, "parameters_table") and not self.parameters_table.empty and self.source_obs:
                source_col = next((c for c in ["source", "network"] if c in self.parameters_table.columns), None)
                if source_col:
                    norm_sources = {_normalize_source_name(s) for s in self.source_obs} | {str(s).lower() for s in self.source_obs}
                    pr_mask = self.parameters_table[source_col].astype(str).str.lower().apply(
                        lambda x: _normalize_source_name(x) in norm_sources or x in norm_sources
                    )
                    if pr_mask.any():
                        self.parameters_table = self.parameters_table[pr_mask]

        # If canonical source catalog is larger than current parameters_table, override with canonical
        if self.source_obs:
            for src in self.source_obs:
                src_canonical = _get_canonical_source_parameters(src)
                if src_canonical is not None and (self.parameters_table.empty or len(self.parameters_table) < len(src_canonical)):
                    self.parameters_table = src_canonical.copy()

        # Persist updated parameters table atomically (`MW-41`)
        if hasattr(self, "parameters_table") and not self.parameters_table.empty:
            self.parameters_table = self.parameters_table.drop(columns=["canonical_name"], errors="ignore")
            try:
                meta_dir = Path(self.root_dir) / "metadata"
                meta_dir.mkdir(parents=True, exist_ok=True)
                atomic_write_parquet(self.parameters_table, meta_dir / "parameters.parquet", index=True)
                atomic_write_parquet(self.parameters_table, Path(self.root_dir) / "parameters_registry.parquet", index=True)
                if self.source_obs:
                    for src in self.source_obs:
                        src_dir = self._resolve_obs_source_dir(src)
                        src_meta = src_dir / "metadata"
                        src_meta.mkdir(parents=True, exist_ok=True)
                        atomic_write_parquet(self.parameters_table, src_meta / "parameters.parquet", index=True)
            except Exception as err:
                logger.debug("Failed saving parameters table: %s", err)

        self._filter_requested_parameters()
        self._update_station_dates_and_sensor_counts()

    def _save_station_metadata_registries(self) -> None:
        """
        Persist active station metadata atomically to standard metadata catalogs (`MW-41`).
        """
        if not hasattr(self, "stations_table") or self.stations_table is None or self.stations_table.empty:
            return

        try:
            meta_dir = Path(self.root_dir) / "metadata"
            meta_dir.mkdir(parents=True, exist_ok=True)
            atomic_write_parquet(self.stations_table, meta_dir / "stations.parquet", index=True)
            atomic_write_parquet(self.stations_table, meta_dir / "installation.parquet", index=True)
            atomic_write_parquet(self.stations_table, Path(self.root_dir) / "stations.parquet", index=True)
            atomic_write_parquet(self.stations_table, Path(self.root_dir) / "installation.parquet", index=True)

            if self.source_obs:
                for src in self.source_obs:
                    src_dir = self._resolve_obs_source_dir(src)
                    src_meta = src_dir / "metadata"
                    src_meta.mkdir(parents=True, exist_ok=True)
                    if "network" in self.stations_table.columns:
                        src_norm = _normalize_source_name(src)
                        mask = self.stations_table["network"].astype(str).str.lower().apply(
                            lambda x: _normalize_source_name(x) == src_norm or x == str(src).lower()
                        )
                        src_df = self.stations_table[mask]
                        if not src_df.empty:
                            atomic_write_parquet(src_df, src_meta / "stations.parquet", index=True)
                            atomic_write_parquet(src_df, src_meta / "installation.parquet", index=True)
                    else:
                        atomic_write_parquet(self.stations_table, src_meta / "stations.parquet", index=True)
                        atomic_write_parquet(self.stations_table, src_meta / "installation.parquet", index=True)
        except Exception as err:
            logger.debug("Failed persisting station metadata registries: %s", err)

    def _update_station_dates_and_sensor_counts(self) -> None:
        """
        Dynamically calculate and update observational temporal bounds and sensor counts.

        Mathematical docstring:
            Input:
                stations_table: (N_stations, C_metadata)
                observations: (T_obs, N_stations * N_sensors)
            Formulation:
                For each station s in stations_table:
                    start_date_s = min({t in T_obs | exists c in Sensors_s such that obs(s, c, t) is not NaN})
            Output:
                stations_table with updated start_date, name, and elevation.
        """
        if not hasattr(self, "stations_table") or self.stations_table is None or self.stations_table.empty:
            return

        if "start_date" not in self.stations_table.columns:
            self.stations_table["start_date"] = pd.NaT
        else:
            self.stations_table["start_date"] = pd.to_datetime(self.stations_table["start_date"], errors="coerce")

        # 1. Update from loaded observations in memory
        if hasattr(self, "observations") and self.observations is not None and not self.observations.empty:
            obs = self.observations
            is_multi = isinstance(obs.columns, pd.MultiIndex)
            for s in self.stations_table.index:
                if is_multi:
                    if s in obs.columns.levels[0] or s in obs.columns.get_level_values(0):
                        s_df = obs[s]
                        valid_idx = s_df.dropna(how="all").index
                        if len(valid_idx) > 0:
                            obs_start = valid_idx.min()
                            if hasattr(obs_start, "tz_localize") and getattr(self.stations_table["start_date"].dtype, "tz", None) is None and getattr(obs_start, "tzinfo", None) is not None:
                                obs_start = obs_start.tz_localize(None)
                            cur_st = self.stations_table.loc[s, "start_date"]
                            if pd.isna(cur_st) or cur_st is pd.NaT:
                                self.stations_table.loc[s, "start_date"] = obs_start
                else:
                    if s in obs.columns:
                        s_series = obs[s].dropna()
                        if len(s_series) > 0:
                            obs_start = s_series.index.min()
                            if hasattr(obs_start, "tz_localize") and getattr(self.stations_table["start_date"].dtype, "tz", None) is None and getattr(obs_start, "tzinfo", None) is not None:
                                obs_start = obs_start.tz_localize(None)
                            cur_st = self.stations_table.loc[s, "start_date"]
                            if pd.isna(cur_st) or cur_st is pd.NaT:
                                self.stations_table.loc[s, "start_date"] = obs_start

        # 2. Inspect local observation parquet files with column projection if observations table was not yet loaded (`MW-38`)
        elif self.source_obs:
            for src in self.source_obs:
                norm_s = _normalize_source_name(src)
                src_dir = self._resolve_obs_source_dir(src)
                if not src_dir.exists():
                    continue
                p_files = self._filter_obs_parquet_files(src_dir, norm_s)
                for pf in p_files:
                    try:
                        # Project time + station + non-metadata observation columns via PyArrow schema (`MW-38`)
                        proj_cols: Optional[List[str]] = None
                        projected_val_cols: List[str] = []
                        try:
                            import pyarrow.parquet as pq
                            schema_names = list(pq.read_schema(pf).names)
                            time_cands = [c for c in schema_names if c.lower() in ("time", "timestamp", "datetime", "date", "report_timestamp", "level_0")]
                            st_cands = [c for c in schema_names if c.lower() in ("station_id", "station", "station_code", "primary_station_id")]
                            if time_cands and st_cands:
                                core_set = {time_cands[0], st_cands[0]}
                                projected_val_cols = [
                                    c for c in schema_names
                                    if c not in core_set
                                    and not str(c).startswith("__index_level_")
                                    and not _is_metadata_or_qc_column(str(c))
                                ]
                                proj_cols = list(dict.fromkeys([time_cands[0], st_cands[0]] + projected_val_cols))
                        except Exception:
                            proj_cols = None
                            projected_val_cols = []

                        df_p = pd.read_parquet(pf, columns=proj_cols) if proj_cols else pd.read_parquet(pf)
                        df_p = canonicalize_station_columns(df_p, warn_legacy=False)
                        df_p = _normalize_time_column(df_p)
                        if "station_id" in df_p.columns and "time" in df_p.columns:
                            val_cols = [
                                c for c in df_p.columns
                                if c not in ("time", "station_id")
                                and not _is_metadata_or_qc_column(str(c))
                            ]
                            if val_cols:
                                df_p = df_p.dropna(subset=val_cols, how="all")
                            min_by_st = df_p.groupby("station_id")["time"].min()
                            for s, min_t in min_by_st.items():
                                if s in self.stations_table.index and pd.notna(min_t):
                                    if hasattr(min_t, "tz_localize") and getattr(self.stations_table["start_date"].dtype, "tz", None) is None and getattr(min_t, "tzinfo", None) is not None:
                                        min_t = min_t.tz_convert("UTC").tz_localize(None)
                                    cur_st = self.stations_table.loc[s, "start_date"]
                                    if pd.isna(cur_st) or cur_st is pd.NaT:
                                        self.stations_table.loc[s, "start_date"] = min_t
                        elif isinstance(df_p.columns, pd.MultiIndex):
                            for s in df_p.columns.get_level_values(0).unique():
                                if s in self.stations_table.index:
                                    sub_st = df_p[s].dropna(how="all")
                                    if len(sub_st) > 0:
                                        min_t = sub_st.index.min()
                                        if hasattr(min_t, "tz_localize") and getattr(self.stations_table["start_date"].dtype, "tz", None) is None and getattr(min_t, "tzinfo", None) is not None:
                                            min_t = min_t.tz_convert("UTC").tz_localize(None)
                                        cur_st = self.stations_table.loc[s, "start_date"]
                                        if pd.isna(cur_st) or cur_st is pd.NaT:
                                            self.stations_table.loc[s, "start_date"] = min_t
                    except Exception as err:
                        logger.debug("Failed reading %s for date resolution: %s", pf, err)

        # 3. Fallback to asset metadata columns if start_date is still null
        for alt_col in ["installationdate", "created", "since_date", "start_time"]:
            if alt_col in self.stations_table.columns:
                parsed = pd.to_datetime(self.stations_table[alt_col], errors="coerce")
                self.stations_table["start_date"] = self.stations_table["start_date"].fillna(parsed)

        # 4. Guarantee physical name, non-NaN elevation, and genuine start_date
        if "name" not in self.stations_table.columns:
            self.stations_table["name"] = self.stations_table.index.astype(str)
        for s in self.stations_table.index:
            net = str(self.stations_table.loc[s, "network"]).lower() if "network" in self.stations_table.columns and pd.notna(self.stations_table.loc[s, "network"]) else "tahmo"
            if "start_date" in self.stations_table.columns:
                st_date = self.stations_table.loc[s, "start_date"]
                if pd.isna(st_date) or st_date is pd.NaT:
                    if "tahmo" in net:
                        self.stations_table.loc[s, "start_date"] = pd.Timestamp("2014-01-01")
                    elif "ghcn" in net or "cds" in net:
                        pass  # Do not invent synthetic dates for GHCN or CDS In-Situ
                    else:
                        self.stations_table.loc[s, "start_date"] = pd.Timestamp("2000-01-01")

            s_name = self.stations_table.loc[s, "name"]
            if pd.isna(s_name) or str(s_name).strip().lower() in ("nan", "none", "") or str(s_name) == str(s):
                resolved = _resolve_physical_station_name(self.stations_table.loc[s], fallback_id=str(s))
                self.stations_table.loc[s, "name"] = resolved

        # Coalesce elevation aliases without fabricating 0.0 for missing elevations
        elev_series: Optional[pd.Series] = None
        for elev_alias in ("elevation", "Elevation", "dem", "DEM", "z"):
            if elev_alias in self.stations_table.columns:
                col_data = self.stations_table[elev_alias]
                if isinstance(col_data, pd.DataFrame):
                    col_data = col_data.bfill(axis=1).iloc[:, 0]
                numeric_alias = pd.to_numeric(col_data, errors="coerce")
                elev_series = numeric_alias if elev_series is None else elev_series.fillna(numeric_alias)
        if elev_series is not None:
            self.stations_table["elevation"] = elev_series

        # Omit start_date if not stored by the network (e.g. GHCN or CDS In-Situ)
        if "start_date" in self.stations_table.columns and self.stations_table["start_date"].isna().all():
            self.stations_table = self.stations_table.drop(columns=["start_date"])

        self.stations_table = self.stations_table.drop(
            columns=["station_name", "end_date", "sensor_count"], errors="ignore"
        )

    def _filter_requested_parameters(self) -> None:
        if self.requested_parameters is not None:
            params = [self.requested_parameters] if isinstance(self.requested_parameters, str) else list(self.requested_parameters)
            valid_params = []
            for p in params:
                canon = canonicalize_variable_name(p)
                for avail in self.parameters_table.index:
                    if avail == p or avail == canon or avail.startswith(p + "_") or avail.startswith(canon + "_"):
                        valid_params.append(avail)
                    elif p.lower() in CANONICAL_VARIABLE_METADATA.get(avail, {}).get("aliases", []):
                        valid_params.append(avail)
            valid_params = list(dict.fromkeys(valid_params))
            if not valid_params:
                raise ValueError(f"Requested parameters {params} not found in the dataset.")
            self.parameters_table = self.parameters_table.loc[valid_params]

    def _build_aggregation_dict(self, multi_index_columns: Union[pd.MultiIndex, pd.Index, Sequence[Any]]) -> Dict[Any, str]:
        """
        Build conservative resampling aggregation map per column (`MW-02`).

        Separates extensive accumulations (`total_precipitation`, `surface_solar_radiation_downwards`
        -> `'sum'`) from intensive rates/fluxes (`precipitation_rate`,
        `surface_downwelling_shortwave_flux` -> `'mean'`).
        """
        agg_dict: Dict[Any, str] = {}
        aggregation_methods = getattr(self, "aggregation_methods", {}) or {}
        for col in multi_index_columns:
            raw_param = str(col[1]) if isinstance(col, tuple) else str(col)
            param = raw_param.lower()
            if param in aggregation_methods:
                agg_dict[col] = aggregation_methods[param]
            elif raw_param in aggregation_methods:
                agg_dict[col] = aggregation_methods[raw_param]
            else:
                spec = resolve_variable_spec(raw_param)
                if spec is not None and spec.aggregation in ("mean", "sum", "max", "min"):
                    agg_dict[col] = spec.aggregation
                    continue
                canon = str(canonicalize_variable_name(raw_param))
                meta = CANONICAL_VARIABLE_METADATA.get(raw_param, CANONICAL_VARIABLE_METADATA.get(canon, {}))
                if "resampling_method" in meta:
                    agg_dict[col] = meta["resampling_method"]
                elif any(kw in param for kw in ("cape", "cin", "convective_available", "convective_inhibition", "rate", "flux", "irradiance")):
                    agg_dict[col] = "mean"
                elif any(kw in param for kw in ("precip", "rain", "total_precipitation")) and "rate" not in param:
                    agg_dict[col] = "sum"
                elif "ssrd" in param or "surface_solar_radiation_downwards" in param:
                    agg_dict[col] = "sum"
                elif "gust" in param:
                    agg_dict[col] = "max"
                else:
                    agg_dict[col] = "mean"
        return agg_dict

    @staticmethod
    def _harmonize_obs_units(df: pd.DataFrame, norm_source: Optional[str] = None) -> pd.DataFrame:
        """
        Enforce canonical physical units on an observation DataFrame (`MW-02`) without
        double-converting already-canonical values.

        Converts:
        - Explicit non-canonical column ``attrs["units"]`` via ``convert_dataframe_units``.
        - Unambiguous Kelvin temperatures (median > 150) -> ``degC`` (``-273.15``).
        - Unambiguous hPa barometric pressures (median in ``[100, 1200]``) -> ``Pa`` (``* 100``).
        - Masks unphysical missing-value sentinels (``-9999.9``, ``-9999``, ``-999.9``) -> ``NaN``.
        """
        if df is None or df.empty:
            return df
        out = convert_dataframe_units(df, inplace=False)
        temp_vars = {
            "2m_temperature",
            "2m_temperature_max",
            "2m_temperature_min",
            "2m_dewpoint_temperature",
            "skin_temperature",
            "sea_surface_temperature",
            "canopy_temperature",
            "temperature_probe",
        }
        pres_vars = {
            "surface_pressure",
            "mean_sea_level_pressure",
            "atmospheric_pressure",
            "logger_internal_pressure",
        }
        for col in out.columns:
            var_key = str(col[-1]) if isinstance(col, tuple) else str(col)
            if _is_metadata_or_qc_column(var_key):
                continue
            if not pd.api.types.is_numeric_dtype(out[col]):
                continue
            out[col] = mask_sentinel_values(out[col])
            canon = str(canonicalize_variable_name(var_key, source=norm_source))
            base_canon = _SENSOR_SUFFIX_RE.sub(r"\g<base>", canon)
            valid_vals = out[col].dropna()
            if valid_vals.empty:
                continue
            med = float(valid_vals.median())
            if (canon in temp_vars or base_canon in temp_vars) and med > 150.0:
                out[col] = out[col].astype(np.float64) - 273.15
            elif (canon in pres_vars or base_canon in pres_vars) and 100.0 <= med <= 1200.0:
                out[col] = out[col].astype(np.float64) * 100.0
        return out

    def _prepare_observations(self) -> None:
        """
        Prepare observations by loading data from local Parquet files or Zarr stores.
        Harmonizes weather variable nomenclature and physical units (`MW-02`), excludes
        station metadata/QC columns (`MW-10`), supports TAHMO ordinal-slot Zarrs (`MW-11`),
        preserves GHCN station IDs (`MW-12`), scopes Parquet files to active years and
        aggregation (`MW-30`), deduplicates with conservative physics (`MW-33`), and
        writes caches atomically (`MW-41`).
        """
        yearly_dfs: List[pd.DataFrame] = []
        extracted_meta: Dict[str, pd.DataFrame] = {}

        for src in self.source_obs:
            norm_s = _normalize_source_name(src)
            src_dir = self._resolve_obs_source_dir(src)
            zds = self._obs_zarr.get(src) if src in self._obs_zarr else self._obs_zarr.get(norm_s)
            p_files = self._filter_obs_parquet_files(src_dir, norm_s)
            use_zarr = (self.prefer_zarr and zds is not None) or (zds is not None and not p_files)
            src_frames: List[pd.DataFrame] = []

            if use_zarr and zds is not None:
                df_z = _read_obs_zarr_to_long_frame(zds, norm_s, years=self.years)
                if df_z.empty:
                    df_z = _read_obs_zarr_to_long_frame(zds, norm_s, years=None)
                if not df_z.empty:
                    src_frames.append(df_z)

            if not src_frames:
                for year in self.years:
                    p_path = src_dir / f"{year}.parquet"
                    if p_path.exists():
                        df_y = _unflatten_station_parquet_if_needed(pd.read_parquet(p_path), norm_s, p_path.stem)
                        src_frames.append(df_y)
                    elif zds is not None:
                        df_z_yr = _read_obs_zarr_to_long_frame(zds, norm_s, years=[year])
                        if not df_z_yr.empty:
                            src_dir.mkdir(parents=True, exist_ok=True)
                            try:
                                atomic_write_parquet(df_z_yr, p_path, index=False)
                            except Exception as err:
                                logger.debug("Could not cache Zarr year %s to %s: %s", year, p_path, err)
                            src_frames.append(df_z_yr)

            if not src_frames and p_files:
                for pf in p_files:
                    try:
                        df_p = pd.read_parquet(pf)
                        df_p = _normalize_time_column(df_p)
                        if "time" not in df_p.columns:
                            continue
                        df_p = _unflatten_station_parquet_if_needed(df_p, norm_s, pf.stem)
                        src_frames.append(df_p)
                    except Exception as err:
                        logger.warning("Could not read local parquet file %s: %s", pf, err)

            for df_src in src_frames:
                if df_src is None or df_src.empty:
                    continue
                df_src = canonicalize_station_columns(df_src, warn_legacy=False)
                df_src = _normalize_time_column(df_src)

                # Capture any station coordinates/names embedded in the observation Parquet (`MW-10`)
                st_meta = _extract_station_metadata_from_obs_df(df_src, default_network=norm_s)
                if not st_meta.empty:
                    if norm_s in extracted_meta:
                        extracted_meta[norm_s] = pd.concat([extracted_meta[norm_s], st_meta])
                        extracted_meta[norm_s] = extracted_meta[norm_s][~extracted_meta[norm_s].index.duplicated(keep="first")]
                    else:
                        extracted_meta[norm_s] = st_meta

                # Drop metadata & QC columns before canonicalization and pivoting (`MW-10`)
                keep_cols = [
                    c for c in df_src.columns
                    if c in ("time", "station_id", "sensor_id") or not _is_metadata_or_qc_column(c)
                ]
                df_src = df_src[keep_cols].copy()

                # Source-aware variable canonicalization and unit harmonization (`MW-02`, `MW-32`)
                param_rename: Dict[str, str] = {}
                for c in df_src.columns:
                    if c in ("time", "station_id", "sensor_id"):
                        continue
                    canon = str(canonicalize_variable_name(c, source=norm_s))
                    if canon != c:
                        param_rename[c] = canon
                if param_rename:
                    # Coalesce duplicate target column names rather than creating duplicate columns
                    new_df_cols: Dict[str, pd.Series] = {}
                    for orig_col in df_src.columns:
                        target_col = param_rename.get(orig_col, orig_col)
                        if target_col in new_df_cols and target_col not in ("time", "station_id", "sensor_id"):
                            new_df_cols[target_col] = new_df_cols[target_col].combine_first(df_src[orig_col])
                        else:
                            new_df_cols[target_col] = df_src[orig_col]
                    df_src = pd.DataFrame(new_df_cols, index=df_src.index)

                df_src = self._harmonize_obs_units(df_src, norm_source=norm_s)
                yearly_dfs.append(_tag_source(df_src, norm_s))

        self._extracted_obs_station_meta = extracted_meta

        # Backfill missing station coordinates in stations_table from embedded observation metadata (`MW-10`)
        if extracted_meta and hasattr(self, "stations_table") and self.stations_table is not None and not self.stations_table.empty:
            emb_all = pd.concat(list(extracted_meta.values()))
            emb_all = emb_all[~emb_all.index.duplicated(keep="first")]
            for col in ("latitude", "longitude", "elevation", "name", "country"):
                if col in emb_all.columns:
                    if col not in self.stations_table.columns:
                        self.stations_table[col] = np.nan if col in ("latitude", "longitude", "elevation") else None
                    common_ids = self.stations_table.index.intersection(emb_all.index)
                    if len(common_ids) > 0:
                        self.stations_table.loc[common_ids, col] = self.stations_table.loc[common_ids, col].fillna(
                            emb_all.loc[common_ids, col]
                        )

        if not yearly_dfs:
            self.observations = ObservationDataFrame(
                index=pd.DatetimeIndex([], name="time"),
                columns=pd.MultiIndex.from_arrays([[], []], names=["station_id", "parameter"]),
            )
            self.mask = ObservationDataFrame(
                index=pd.DatetimeIndex([], name="time"),
                columns=pd.MultiIndex.from_arrays([[], []], names=["station_id", "parameter"]),
            )
            return

        full_df = pd.concat(yearly_dfs, ignore_index=True, sort=False)
        full_df = canonicalize_station_columns(full_df, warn_legacy=False)
        full_df = _normalize_time_column(full_df)
        full_df = self._extract_column_sources(full_df)

        param_cols = [c for c in full_df.columns if not _is_metadata_or_qc_column(c)]
        obs_df = _pivot_observations_to_multiindex(full_df, param_cols=param_cols)

        # Filter parameters if requested
        if self.requested_parameters is not None:
            req_list = [self.requested_parameters] if isinstance(self.requested_parameters, str) else list(self.requested_parameters)
            valid_cols = []
            for col in obs_df.columns:
                p = col[1]
                for req in req_list:
                    req_canon = str(canonicalize_variable_name(req))
                    if p == req or p == req_canon or p.startswith(req + "_") or p.startswith(req_canon + "_"):
                        valid_cols.append(col)
                        break
                    elif req.lower() in CANONICAL_VARIABLE_METADATA.get(p, {}).get("aliases", []):
                        valid_cols.append(col)
                        break
            if valid_cols:
                obs_df = obs_df.loc[:, valid_cols]
        elif hasattr(self, "parameters_table") and not self.parameters_table.empty:
            param_set = set(self.parameters)
            canon_param_set = {str(canonicalize_variable_name(p)) for p in param_set} | param_set
            valid_cols = [
                col for col in obs_df.columns
                if col[1] in canon_param_set or any(col[1].startswith(f"{base}_") for base in canon_param_set)
            ]
            if valid_cols:
                obs_df = obs_df.loc[:, valid_cols]

        if self.freq:
            agg_dict = self._build_aggregation_dict(obs_df.columns)
            resampled_dfs = []
            res_obj = obs_df.resample(self.freq)

            methods: Dict[str, List[Any]] = {}
            for col, m in agg_dict.items():
                methods.setdefault(m, []).append(col)

            for method, cols in methods.items():
                if method == "sum":
                    resampled_dfs.append(res_obj[cols].sum(min_count=1))
                elif method == "max":
                    resampled_dfs.append(res_obj[cols].max())
                elif method == "min":
                    resampled_dfs.append(res_obj[cols].min())
                else:
                    resampled_dfs.append(res_obj[cols].mean())

            obs_df = pd.concat(resampled_dfs, axis=1).sort_index(axis=1)

        if self.pad_missing_values:
            obs_df = df_add_missing_columns(obs_df, self.stations, self.parameters)

        self.mask = ObservationDataFrame(~obs_df.isna())
        self.mask.columns.names = ["station_id", "parameter"]

        if self.imputation_method is None:
            pass
        elif callable(self.imputation_method):
            obs_df = self.imputation_method(obs_df)
        elif isinstance(self.imputation_method, str):
            method = self.imputation_method.lower()
            if method == "locf":
                limit = self.imputation_limit if self.imputation_limit is not None else 6
                obs_df = obs_df.ffill(limit=limit)
            elif method == "temporal_linear":
                limit = self.imputation_limit if self.imputation_limit is not None else 3
                obs_df = obs_df.interpolate(method="time", limit=limit)
            elif method == "diurnal_climatology":
                obs_df = obs_df.groupby([obs_df.index.month, obs_df.index.hour]).transform(
                    lambda x: x.fillna(x.median())
                )
            elif method == "zero":
                obs_df = obs_df.fillna(0)
            else:
                raise ValueError(f"Unknown imputation method: {method}")

        self.observations = ObservationDataFrame(obs_df)
        self.observations.columns.names = ["station_id", "parameter"]
        self._update_station_dates_and_sensor_counts()
        self._save_station_metadata_registries()

    def load_topography(
        self,
        filename: str = "africa_topography",
        merge_stations: bool = False,
        variables: Optional[Union[str, Sequence[str]]] = None,
    ) -> Optional[Union[xr.Dataset, pd.DataFrame]]:
        """
        Load static topographic priors from disk or Hugging Face, optionally
        merging station metadata with topographic priors (DEM, Slope, Aspect, TPI_2000M, etc.).

        Supports reading from:
            1. Local Zarr directory: {root_dir}/topography/{filename}.zarr
            2. Local zipped Zarr: {root_dir}/topography/{filename}.zarr.zip
            3. Local NetCDF file: {root_dir}/topography/{filename}.nc
            4. Remote Hugging Face Zarr: datasets/{repo_id}/data/topography/{filename}.zarr
            5. Remote Hugging Face NetCDF: datasets/{repo_id}/data/topography/{filename}.nc

        Applies cyclical encoding to Aspect (degrees -> sin/cos pairs), inspecting
        ``units`` (avoiding double conversion of radians) and masking flat/nodata
        sentinels (-1, -9999) to NaN prior to trigonometric transformation.

        Mathematical docstring:
            Topographic grid shape: (latitude, longitude) for 2D fields.
            Station feature shape: (N_stations, C_topo_features) when merge_stations=True.

        Args:
            filename (str): Name of the topography file (without extension). Defaults to 'africa_topography'.
            merge_stations (bool): If True, merges interpolated static priors into
                self.stations_table / self.installation and returns updated station DataFrame.
            variables (Optional[Union[str, Sequence[str]]]): Subset of variables to load.

        Returns:
            Optional[Union[xr.Dataset, pd.DataFrame]]: Topographic dataset or merged station DataFrame.
        """
        local_dir = Path(self.root_dir) / "topography"
        raw_candidates = [
            local_dir / f"{filename}.zarr",
            local_dir / f"{filename}.zarr.zip",
            local_dir / f"{filename}.nc",
            local_dir / "africa_topography.zarr",
            local_dir / "africa_topography.zarr.zip",
            local_dir / "africa_topography.nc",
            local_dir / "africa_static_priors.nc",
            local_dir / "east_africa_static_priors.nc",
        ]
        candidate_local = list(dict.fromkeys(raw_candidates))

        def _open_local_zarr(z_path: Path) -> xr.Dataset:
            for open_kw in (
                {"chunks": {}, "consolidated": False, "decode_timedelta": False, "zarr_format": 3},
                {"chunks": {}, "consolidated": True, "decode_timedelta": False},
                {"chunks": {}, "consolidated": False, "decode_timedelta": False},
            ):
                try:
                    return xr.open_zarr(str(z_path), **open_kw)
                except Exception:
                    continue
            return xr.open_zarr(str(z_path), chunks={})

        def _open_local_nc(nc_path: Path) -> xr.Dataset:
            for nc_engine in ("h5netcdf", None):
                try:
                    kw: Dict[str, Any] = {"chunks": {}}
                    if nc_engine is not None:
                        kw["engine"] = nc_engine
                    return xr.open_dataset(str(nc_path), **kw)
                except Exception:
                    continue
            return xr.open_dataset(str(nc_path))

        ds: Optional[xr.Dataset] = None
        for p in candidate_local:
            if p.exists():
                try:
                    if p.suffix == ".zip":
                        ds_cand = self._open_zipped_zarr(str(p), lazy=True)
                    elif p.is_dir() or str(p).endswith(".zarr"):
                        ds_cand = _open_local_zarr(p)
                    else:
                        ds_cand = _open_local_nc(p)
                    if ds_cand is not None and len(ds_cand.data_vars) == 0:
                        ds_cand.close()
                        logger.warning("Ignoring empty local topography store at %s", p)
                        continue
                    ds = ds_cand
                    if ds is not None:
                        break
                except Exception as e:
                    logger.warning("Failed to open local topography cache at %s: %s", p, e)

        # First-Time Fetch or Stream from Hugging Face
        if ds is None and self.use_hf:
            if self.fs is None:
                self.fs = fsspec.filesystem("hf", token=self.token)

            last_hf_error: Optional[Exception] = None
            hf_zarr_candidates = list(dict.fromkeys([filename, "africa_topography"]))

            # 1. Try streaming remote Zarr store directly via fsspec mapper
            for hf_fn in hf_zarr_candidates:
                hf_zarr_path = f"datasets/{self.repo_id}/data/topography/{hf_fn}.zarr"
                try:
                    if callable(getattr(self.fs, "exists", None)) and not self.fs.exists(hf_zarr_path):
                        continue
                    mapper = self.fs.get_mapper(hf_zarr_path)
                    ds_cand = None
                    for open_kw in (
                        {"chunks": {}, "consolidated": False, "decode_timedelta": False, "zarr_format": 3},
                        {"chunks": {}, "consolidated": True, "decode_timedelta": False},
                        {"chunks": {}, "consolidated": False, "decode_timedelta": False},
                    ):
                        try:
                            ds_cand = xr.open_zarr(mapper, **open_kw)
                            break
                        except Exception:
                            continue
                    if ds_cand is None:
                        ds_cand = xr.open_zarr(mapper, chunks={}, consolidated=False)
                    if len(ds_cand.data_vars) == 0:
                        ds_cand.close()
                        continue
                    ds = ds_cand
                    break
                except Exception as e:
                    last_hf_error = e
                    logger.debug("Remote Zarr stream failed for %s: %s", hf_zarr_path, e)

            # 2. Try remote NetCDF file via atomic sibling write
            if ds is None:
                hf_nc_candidates = list(dict.fromkeys([filename, "africa_topography", "africa_static_priors"]))
                for hf_fn in hf_nc_candidates:
                    hf_nc_path = f"hf://datasets/{self.repo_id}/data/topography/{hf_fn}.nc"
                    local_dest = local_dir / f"{hf_fn}.nc"
                    try:
                        if callable(getattr(self.fs, "exists", None)) and not self.fs.exists(hf_nc_path):
                            continue

                        def _download_nc(tmp_path: Path, src_uri: str = hf_nc_path) -> None:
                            def _do_get() -> None:
                                self.fs.get(src_uri, str(tmp_path))
                                if not tmp_path.exists() or tmp_path.stat().st_size == 0:
                                    raise IOError(f"Downloaded empty topography file from {src_uri}")

                            retry_with_backoff(
                                _do_get,
                                max_retries=2,
                                base_delay=0.05,
                                retry_on=(ConnectionError, TimeoutError, OSError),
                            )

                        atomic_write_file(_download_nc, local_dest)
                        ds_cand = _open_local_nc(local_dest)
                        if len(ds_cand.data_vars) == 0:
                            ds_cand.close()
                            raise ValueError(f"Downloaded topography NetCDF at {local_dest} has no data variables.")
                        ds = ds_cand
                        break
                    except FileNotFoundError as exc:
                        last_hf_error = exc
                        continue
                    except Exception as exc:
                        logger.warning("Failed downloading remote topography %s: %s", hf_nc_path, exc)
                        raise

            if ds is None and last_hf_error is not None:
                raise last_hf_error

        if ds is None:
            if merge_stations and hasattr(self, "stations_table"):
                return self.stations_table
            return None

        # Strip non-spatial raster band coordinates and enforce WGS 84 coordinate compliance
        if "band" in ds.dims and ds.sizes.get("band", 0) == 1:
            ds = ds.squeeze("band", drop=True)
        ds = ds.drop_vars(["band"], errors="ignore")
        ds = enforce_wgs84_crs(ds, standardize_names=True, wrap_lon_to_180=True, sort_coords=True)
        if "spatial_ref" in ds.data_vars:
            ds = ds.set_coords("spatial_ref")

        # Cyclical Encoding: inspect units and mask flat/nodata sentinels (-1, -9999)
        aspect_vars = [
            v for v in list(ds.data_vars)
            if "aspect" in v.lower()
            and not v.lower().endswith("_sin")
            and not v.lower().endswith("_cos")
        ]
        for var_name in aspect_vars:
            da = ds[var_name]
            fill_val = da.attrs.get("_FillValue", da.attrs.get("missing_value", None))
            invalid_mask = (da == -1) | (da <= -9999)
            if fill_val is not None:
                try:
                    if not np.isnan(float(fill_val)):
                        invalid_mask = invalid_mask | (da == float(fill_val))
                except (TypeError, ValueError):
                    pass
            da_clean = da.where(~invalid_mask)
            ds[var_name] = da_clean

            units_str = str(da.attrs.get("units", "")).strip().lower()
            if units_str in ("rad", "radian", "radians"):
                aspect_rad = da_clean
            else:
                aspect_rad = da_clean * (np.pi / 180.0)
            ds[f"{var_name}_sin"] = np.sin(aspect_rad)
            ds[f"{var_name}_cos"] = np.cos(aspect_rad)

        # Variable filtering if requested
        req_filter = (
            variables
            if (variables is not None and variables != "all")
            else (
                self.extended_topo_vars
                if (self.extended_topo_vars is not None and self.extended_topo_vars != "all")
                else None
            )
        )
        if req_filter is not None:
            keep_vars = self._match_topo_variables(list(ds.data_vars), req_filter)
            if not keep_vars:
                raise ValueError(f"None of the requested topography variables {req_filter} are available.")
            ds = ds[keep_vars]

        self._topo_ds = ds

        if merge_stations and hasattr(self, "stations_table") and not self.stations_table.empty:
            self.interpolate_topography(variables=variables)
            return self.stations_table

        return ds

    def interpolate_topography(self, variables: Optional[Union[str, Sequence[str]]] = None) -> None:
        """
        Interpolate topography data to the station locations.
        Station metadata augmentation
        (populating stations.parquet and installation.parquet with static terrain attributes).

        Mathematical docstring:
            Input stations_table: (N_stations, C_meta) with WGS84 coordinates.
            Input topography grid: (N_lat, N_lon) pre-cropped lazily to station bbox.
            Output stations_table: (N_stations, C_meta + C_topo + 1) with boolean ``topo_valid``
                mask and NaN preserved for missing/out-of-bounds elevations.

        Args:
            variables: Optional subset of variables to interpolate onto stations.
        """
        if not hasattr(self, "stations_table") or self.stations_table is None or self.stations_table.empty:
            return

        valid_stations = self.stations_table.dropna(subset=["latitude", "longitude"])
        if valid_stations.empty:
            return

        if self._topo_ds is None:
            self._topo_ds = self.load_topography()

        if self._topo_ds is None:
            return

        topo_ds = self._topo_ds
        lat_dim, lon_dim = find_spatial_dimensions(topo_ds)
        if lat_dim is None or lon_dim is None:
            return
        if topo_ds.sizes.get(lat_dim, 0) == 0 or topo_ds.sizes.get(lon_dim, 0) == 0:
            return

        # Pre-crop lazily to the station bounding box before materializing chunks
        lat_vals_st = pd.to_numeric(valid_stations["latitude"], errors="coerce")
        lon_vals_st = pd.to_numeric(valid_stations["longitude"], errors="coerce")
        station_bbox = SpatialBoundingBox(
            lat_min=max(-90.0, float(lat_vals_st.min()) - 0.5),
            lat_max=min(90.0, float(lat_vals_st.max()) + 0.5),
            lon_min=max(-180.0, float(lon_vals_st.min()) - 0.5),
            lon_max=min(180.0, float(lon_vals_st.max()) + 0.5),
        )
        topo_crop = slice_bbox_lon_aware(topo_ds, station_bbox, lat_dim=lat_dim, lon_dim=lon_dim)
        lat_dim, lon_dim = find_spatial_dimensions(topo_crop)
        if lat_dim is None or lon_dim is None:
            return

        # Determine target variables (case-insensitive _sin/_cos support, exclude grid_mapping)
        available_vars = [v for v in topo_crop.data_vars if v not in ("spatial_ref", "crs")]
        req_filter = (
            variables
            if (variables is not None and variables != "all")
            else (
                self.extended_topo_vars
                if (self.extended_topo_vars is not None and self.extended_topo_vars != "all")
                else None
            )
        )
        if req_filter is not None:
            target_vars = self._match_topo_variables(available_vars, req_filter)
        else:
            target_vars = available_vars

        if not target_vars:
            return

        non_spatial_drop = [
            "lat", "lon", "latitude", "longitude", "station",
            "y", "x", "band", "spatial_ref", "crs",
        ]

        grid_lat_n = topo_crop.sizes.get(lat_dim, 0)
        grid_lon_n = topo_crop.sizes.get(lon_dim, 0)
        if grid_lat_n == 0 or grid_lon_n == 0:
            self.stations_table["topo_valid"] = False
            return

        # Wrap station longitudes from [0, 360) if needed
        st_lats_arr = lat_vals_st.to_numpy(dtype=np.float64)
        st_lons_arr = lon_vals_st.to_numpy(dtype=np.float64)
        st_lons_arr = np.where(st_lons_arr > 180.0, st_lons_arr - 360.0, st_lons_arr)

        grid_lats = np.asarray(topo_crop[lat_dim].values, dtype=np.float64)
        grid_lons = np.asarray(topo_crop[lon_dim].values, dtype=np.float64)
        lat_tol = float(np.median(np.abs(np.diff(grid_lats)))) if grid_lats.size > 1 else 0.5
        lon_tol = float(np.median(np.abs(np.diff(grid_lons)))) if grid_lons.size > 1 else 0.5
        in_domain = (
            (st_lats_arr >= float(np.nanmin(grid_lats)) - lat_tol)
            & (st_lats_arr <= float(np.nanmax(grid_lats)) + lat_tol)
            & (st_lons_arr >= float(np.nanmin(grid_lons)) - lon_tol)
            & (st_lons_arr <= float(np.nanmax(grid_lons)) + lon_tol)
        )

        lats = xr.DataArray(
            st_lats_arr,
            dims="station",
            coords={"station": ("station", valid_stations.index.values)},
        )
        lons = xr.DataArray(
            st_lons_arr,
            dims="station",
            coords={"station": ("station", valid_stations.index.values)},
        )

        # Nearest Neighbor for Categorical Variables (expanded aliases)
        categorical_exact = {
            "landcover", "land_cover", "land_use", "landuse", "lc",
            "soil_type", "soiltype", "soil_class", "soil_texture",
            "land_sea_mask", "land_mask", "lsm", "biome",
        }
        nearest_vars = [
            v for v in target_vars
            if v.lower() in categorical_exact
            or any(kw in v.lower() for kw in ("land_cover", "landcover", "soil_type", "soiltype", "land_mask"))
        ]
        if nearest_vars:
            sampled_nearest = topo_crop[nearest_vars].sel({lat_dim: lats, lon_dim: lons}, method="nearest")
            if hasattr(sampled_nearest, "compute"):
                sampled_nearest = sampled_nearest.compute()
            df_nearest = sampled_nearest.to_dataframe().drop(
                columns=non_spatial_drop, errors="ignore"
            )
            if not bool(np.all(in_domain)):
                df_nearest.loc[~in_domain, :] = np.nan
        else:
            df_nearest = pd.DataFrame(index=valid_stations.index)

        # Bilinear Interpolation for Continuous Physical Fields
        continuous_vars = [v for v in target_vars if v not in nearest_vars]
        if continuous_vars:
            sampled_bilinear = topo_crop[continuous_vars].interp({lat_dim: lats, lon_dim: lons}, method="linear")
            if hasattr(sampled_bilinear, "compute"):
                sampled_bilinear = sampled_bilinear.compute()
            df_bilinear = sampled_bilinear.to_dataframe().drop(
                columns=non_spatial_drop, errors="ignore"
            )
            if not bool(np.all(in_domain)):
                df_bilinear.loc[~in_domain, :] = np.nan
        else:
            df_bilinear = pd.DataFrame(index=valid_stations.index)

        # Combine and preserve NaN for missing/ocean/out-of-bounds terrain
        df_topo = pd.concat([df_nearest, df_bilinear], axis=1)
        df_topo = df_topo.drop(columns=non_spatial_drop, errors="ignore")

        if continuous_vars:
            valid_check_cols = [c for c in continuous_vars if c in df_topo.columns]
            topo_valid_vals = df_topo[valid_check_cols].notna().all(axis=1) & pd.Series(in_domain, index=df_topo.index)
        elif not df_topo.empty:
            topo_valid_vals = df_topo.notna().any(axis=1) & pd.Series(in_domain, index=df_topo.index)
        else:
            topo_valid_vals = pd.Series(False, index=valid_stations.index)

        self.stations_table["topo_valid"] = topo_valid_vals.reindex(
            self.stations_table.index, fill_value=False
        ).astype(bool)

        overlap_cols = [c for c in df_topo.columns if c in self.stations_table.columns]
        for col in overlap_cols:
            self.stations_table[col] = self.stations_table[col].fillna(df_topo[col])
        new_cols = [c for c in df_topo.columns if c not in self.stations_table.columns]
        if new_cols:
            self.stations_table = self.stations_table.join(df_topo[new_cols])

        # Coalesce dem / DEM / elevation without duplicate columns or 0.0 fabrication
        dem_candidates = [c for c in ("dem", "DEM") if c in self.stations_table.columns]
        if dem_candidates:
            coalesced_dem: Optional[pd.Series] = None
            for dc in dem_candidates:
                col_s = pd.to_numeric(self.stations_table[dc], errors="coerce")
                coalesced_dem = col_s if coalesced_dem is None else coalesced_dem.fillna(col_s)
            if "DEM" in self.stations_table.columns and "dem" in self.stations_table.columns:
                self.stations_table = self.stations_table.drop(columns=["DEM"])
            if coalesced_dem is not None:
                target_dem_col = "dem" if "dem" in self.stations_table.columns else dem_candidates[0]
                self.stations_table[target_dem_col] = coalesced_dem

        dem_key = "dem" if "dem" in self.stations_table.columns else ("DEM" if "DEM" in self.stations_table.columns else None)
        if dem_key is not None:
            if "elevation" in self.stations_table.columns:
                elev_num = pd.to_numeric(self.stations_table["elevation"], errors="coerce")
                dem_num = pd.to_numeric(self.stations_table[dem_key], errors="coerce")
                self.stations_table["elevation"] = elev_num.fillna(dem_num)
                self.stations_table[dem_key] = dem_num.fillna(self.stations_table["elevation"])
            else:
                self.stations_table["elevation"] = pd.to_numeric(self.stations_table[dem_key], errors="coerce")

        # Persist station metadata with static topography features
        self._save_station_metadata_registries()


    def validate_stations(self, stations: Optional[Union[str, List[str]]] = None) -> List[str]:
        """
        Validate that requested stations are available in the dataset inventory.
        Issues a soft advisory warning if missing stations are requested, continuing
        with available stations rather than terminating execution.

        Mathematical docstring:
            Input stations: Sequence of length N_requested.
            Output stations: List of length N_valid <= N_requested.

        Args:
            stations: Sequence of station codes, single station code, "all", or None.

        Returns:
            List[str]: Valid station identifiers present in the dataset.
        """
        if stations is None or stations == "all":
            if hasattr(self, "stations_table") and self.stations_table is not None:
                return list(self.stations_table.index)
            return []

        if isinstance(stations, str):
            stations = [stations]

        available = set()
        if hasattr(self, "stations_table") and self.stations_table is not None:
            available.update(self.stations_table.index)
        if hasattr(self, "observations") and self.observations is not None and not self.observations.empty:
            if isinstance(self.observations.columns, pd.MultiIndex):
                available.update(self.observations.columns.get_level_values(0).unique())

        valid = [s for s in stations if s in available]

        if len(valid) < len(stations):
            missing = sorted(list(set(stations) - set(valid)))
            logger.warning("Requested station(s) not in dataset or unpermitted: %s. Continuing with available stations.", missing)
            warnings.warn(f"Requested station(s) not in dataset: {missing}. Continuing with available stations.", UserWarning, stacklevel=2)

        return valid

    def get_spatial_split(
        self,
        test_fraction: float = 0.2,
        n_clusters: int = 5,
        seed: int = 42,
        stations: Optional[Union[str, List[str]]] = None,
        n_folds: Optional[int] = None,
    ) -> Union[Dict[str, List[str]], List[Dict[str, List[str]]]]:
        """
        Generate geographically stratified train/test station splits.

        Uses KMeans clustering on (latitude, longitude) to partition stations into
        spatial clusters, then samples the test set proportionally from each cluster.
        This ensures held-out test stations are spatially representative across the
        entire African domain, not clustered in one corner.

        Args:
            test_fraction (float): Fraction of stations to hold out (0.0 to 1.0).
            n_clusters (int): Number of geographic clusters to stratify across.
                Higher values give finer spatial balance. Should not exceed the
                number of stations.
            seed (int): Random seed for reproducibility.
            stations (Optional[Union[str, List[str]]]): Subset of stations to split.
                If None, uses all available stations with valid coordinates.
            n_folds (Optional[int]): If set, returns a list of n_folds non-overlapping
                spatial cross-validation folds instead of a single split.

        Returns:
            If n_folds is None:
                Dict with keys "train" and "test", each mapping to a list of station IDs.
            If n_folds is set:
                List of n_folds dicts, each with "train" and "test" station ID lists.
                Every station appears in the test set of exactly one fold.

        Example:
            split = ds.get_spatial_split(test_fraction=0.2, n_clusters=5)
            train_obs = ds.get_observations(stations=split["train"])
            test_obs  = ds.get_observations(stations=split["test"])
        """
        from sklearn.cluster import KMeans

        valid = self.validate_stations(stations)
        coords = self.stations_table.loc[valid].dropna(subset=["latitude", "longitude"])
        if coords.empty:
            raise ValueError("No stations with valid latitude/longitude found.")

        n_stations = len(coords)
        actual_clusters = min(n_clusters, n_stations)

        # Cluster stations geographically
        X = coords[["latitude", "longitude"]].values
        km = KMeans(n_clusters=actual_clusters, random_state=seed, n_init=10)
        labels = km.fit_predict(X)

        rng = np.random.default_rng(seed)

        if n_folds is not None:
            # Spatial K-Fold Cross-Validation
            # Assign each station a fold index, stratified by cluster
            fold_assignments = np.full(n_stations, -1, dtype=int)
            for cluster_id in range(actual_clusters):
                cluster_mask = labels == cluster_id
                cluster_indices = np.where(cluster_mask)[0]
                rng.shuffle(cluster_indices)
                # Round-robin assign to folds
                for i, idx in enumerate(cluster_indices):
                    fold_assignments[idx] = i % n_folds

            station_ids = coords.index.values
            folds = []
            for fold_idx in range(n_folds):
                test_mask = fold_assignments == fold_idx
                folds.append({
                    "train": station_ids[~test_mask].tolist(),
                    "test": station_ids[test_mask].tolist(),
                })
            return folds

        # Single train/test split, stratified by cluster
        train_ids, test_ids = [], []
        station_ids = coords.index.values

        for cluster_id in range(actual_clusters):
            cluster_mask = labels == cluster_id
            cluster_stations = np.array(station_ids[cluster_mask], copy=True)
            rng.shuffle(cluster_stations)

            n_test = max(1, int(len(cluster_stations) * test_fraction))
            test_ids.extend(cluster_stations[:n_test].tolist())
            train_ids.extend(cluster_stations[n_test:].tolist())

        return {"train": train_ids, "test": test_ids}


    def _apply_lapse_rate_correction_xr(
        self, 
        temp_k: xr.DataArray, 
        grid_elev: xr.DataArray, 
        station_elev: xr.DataArray,
        lapse_rate_k_per_m: xr.DataArray
    ) -> xr.DataArray:
        """
        Applies a dynamic empirical lapse rate to correct temperature using Xarray native broadcasting.
        """
        elev_diff = station_elev - grid_elev
        return (temp_k - (lapse_rate_k_per_m * elev_diff)).assign_attrs(temp_k.attrs)

    def _apply_barometric_correction_xr(
        self,
        pressure_pa: xr.DataArray,
        temp_k: xr.DataArray,
        grid_elev: xr.DataArray,
        station_elev: xr.DataArray,
        lapse_rate_k_per_m: xr.DataArray,
    ) -> xr.DataArray:
        """
        Apply the standard hydrostatic barometric formula with a dynamic lapse rate (`MW-57`),
        using an isothermal exponential fallback when ``Gamma == 0``:

        .. math::
            P_{\\text{station}} = P_{\\text{grid}}
            \\left(\\frac{T_{\\text{grid}} - \\Gamma (z_{\\text{station}} - z_{\\text{grid}})}{T_{\\text{grid}}}\\right)^{\\frac{g}{R \\Gamma}}

        with base ratio clamped strictly ``> 0`` to prevent non-finite roots at extreme altitude deltas.
        """
        g = 9.80665  # Gravitational acceleration (m s^-2)
        R = 287.05   # Specific gas constant for dry air (J kg^-1 K^-1)
        # Ensure Kelvin even if temperature was stored in degrees Celsius
        temp_k_abs = xr.where(temp_k < 150.0, temp_k + 273.15, temp_k)
        elev_diff = station_elev - grid_elev

        # Dynamic exponent g / (R * Gamma)
        dynamic_exponent = xr.where(lapse_rate_k_per_m != 0, g / (R * lapse_rate_k_per_m), 1.0)

        # Standard Hydrostatic Equation (Gamma != 0): P_s = P_g * ((T_g - Gamma * dz) / T_g) ** (g / (R * Gamma))
        base_ratio = ((temp_k_abs - (lapse_rate_k_per_m * elev_diff)) / temp_k_abs).clip(min=1e-6)
        standard_correction = base_ratio ** dynamic_exponent

        # Isothermal Equation (Gamma == 0): P_s = P_g * exp(-g * dz / (R * T_g))
        isothermal_correction = np.exp((-g * elev_diff) / (R * temp_k_abs))

        corr_factor = xr.where(lapse_rate_k_per_m != 0, standard_correction, isothermal_correction)
        return (pressure_pa * corr_factor).assign_attrs(pressure_pa.attrs)

    def _get_optimal_extraction_method(
        self,
        variable_name: str,
        overrides: Optional[Dict[str, str]] = None,
    ) -> str:
        """
        Dynamically route a variable to its physically appropriate extraction method using
        canonical variable names and token sets (`MW-34`) rather than brittle substring checks.
        """
        # 1. Manual user override always takes precedence
        if overrides and variable_name in overrides:
            return overrides[variable_name]

        var_lower = str(variable_name).strip().lower()
        tokens = {tok for tok in re.split(r"[^a-z0-9]+", var_lower) if tok}
        canon = str(canonicalize_variable_name(variable_name)).lower()

        # 2. Categorical Static Variables -> Nearest Neighbor
        categorical_static = {
            "landcover", "land_cover", "land_use", "landuse", "lc",
            "soil_type", "soiltype", "soil_class", "soil_texture",
            "land_sea_mask", "land_mask", "lsm", "biome",
        }
        if (
            var_lower in categorical_static
            or canon in categorical_static
            or any(kw in var_lower for kw in ("land_cover", "landcover", "soil_type", "soiltype", "land_mask"))
        ):
            return "nearest"

        # 3. Continuous Static / Topographic Variables -> Linear (checked before precip so TPI_2000M never hits 'tp')
        static_tokens = {"dem", "elevation", "slope", "aspect", "tpi", "std", "derivative", "distancetowater", "orography"}
        if (
            tokens.intersection(static_tokens)
            or any(kw in var_lower for kw in ("tpi_", "std_", "distance_to_water", "distancetowater", "derivative"))
        ):
            return "linear"

        # 4. Hydrostatic State (Pressure) -> Barometric Correction (checked before precip so surface_pressure never hits 'pr')
        pressure_canonical = {"surface_pressure", "mean_sea_level_pressure", "atmospheric_pressure", "station_pressure"}
        pressure_tokens = {"pressure", "sp", "msl", "mslp", "ps", "slp", "stp", "ap"}
        if var_lower in pressure_canonical or canon in pressure_canonical or tokens.intersection(pressure_tokens):
            return "hydrostatic"

        # 5. Thermodynamic State (Temperature) -> Lapse Rate Correction
        temp_canonical = {
            "2m_temperature", "2m_dewpoint_temperature", "temperature_2m", "air_temperature",
            "skin_temperature", "2m_temperature_max", "2m_temperature_min",
        }
        temp_tokens = {"temperature", "temp", "t2m", "2t", "d2m", "2d", "dewpoint", "skt"}
        if var_lower in temp_canonical or canon in temp_canonical or tokens.intersection(temp_tokens):
            return "thermodynamic"

        # 6. Extreme / Turbulent Variables (Wind Gusts) -> Patch Max
        gust_tokens = {"gust", "fg10", "10fg", "wsfg", "wg"}
        if canon == "wind_speed_of_gust" or tokens.intersection(gust_tokens):
            return "patch_max"

        # 7. Mass Conservation (Precipitation) -> Patch Flat (strict canonical/token match)
        precip_canonical = {
            "total_precipitation", "convective_precipitation", "large_scale_precipitation",
            "precipitation_rate", "rainfall_amount", "cumulative_precipitation",
            "uncalibrated_precipitation", "high_quality_precipitation",
        }
        precip_tokens = {"precip", "precipitation", "precipitationcal", "precipitationuncal", "hqprecipitation", "rain", "rainfall", "prcp", "tp", "pr", "cp", "lsp", "prectot"}
        if var_lower in precip_canonical or canon in precip_canonical or tokens.intersection(precip_tokens):
            return "patch_flat"

        # 8. Vectorial Variables & 3D Profiles -> Standard Bilinear
        linear_tokens = {"u10", "v10", "10u", "10v", "u100", "v100", "u10m", "v10m", "humidity", "rh", "geopotential", "u", "v", "q", "r", "z", "wind"}
        if tokens.intersection(linear_tokens) or any(kw in var_lower for kw in ("u_component", "v_component", "humidity", "geopotential")):
            return "linear"

        return "nearest"

    @staticmethod
    def infer_variable_types(
        variables: Sequence[str]
    ) -> Dict[str, Literal["PHYSICAL", "PRECIPITATION", "STATIC", "FLUX"]]:
        """
        Classifies variables into physical (Gaussian), precipitation (Tweedie),
        static (Topography), or flux (Radiation/Accumulation) based on standard meteorological nomenclature.

        Args:
            variables: List of variable names to classify.

        Returns:
            Dictionary mapping variable name to its scientific type.
        """
        known_static = {v.lower() for v in MasharikiWeatherDataset.AVAILABLE_TOPOGRAPHY_VARS}
        known_static |= {f"{v}_sin" for v in known_static} | {f"{v}_cos" for v in known_static}
        known_static |= {
            "elevation", "land_cover", "landcover", "soil_type", "soiltype",
            "soil_class", "soil_texture", "land_mask", "land_sea_mask", "lsm",
            "orography", "topo_valid",
        }

        types: Dict[str, Literal["PHYSICAL", "PRECIPITATION", "STATIC", "FLUX"]] = {}
        for var in variables:
            v_lower = var.lower()
            v_tokens = set(re.split(r"[^a-z0-9]+", v_lower))
            # 1. Static / Topographic / Categorical variables (checked before 'tp' in 'tpi_2000m')
            if (
                v_lower in known_static
                or any(
                    kw in v_lower
                    for kw in (
                        "dem", "slope", "aspect", "tpi_", "std_", "derivative",
                        "distancetowater", "distance_to_water", "landcover", "land_cover",
                        "soil_type", "soiltype", "mask", "veg", "topo", "terrain",
                        "orography", "elevation",
                    )
                )
                or ("soil" in v_lower and not any(dyn in v_lower for dyn in ("moisture", "water", "temp")))
            ):
                types[var] = "STATIC"
            # 2. Thermodynamic Stability (Intensive Physical state, not cumulative flux)
            elif any(kw in v_lower for kw in ("cape", "cin", "convective_available_potential_energy", "convective_inhibition")):
                types[var] = "PHYSICAL"
            # 3. Precipitation (Non-Gaussian, zero-inflated mass flux)
            elif (
                any(kw in v_lower for kw in ("precip", "rain", "convective_precip", "convective_rain", "convective_snow", "snow"))
                or "tp" in v_tokens
                or "pr" in v_tokens
            ):
                types[var] = "PRECIPITATION"
            # 4. Fluxes and Accumulated Variables
            elif any(kw in v_lower for kw in ("radiation", "rad", "ssrd", "flux")):
                types[var] = "FLUX"
            # 5. Physical / Thermodynamic variables (Gaussian-like)
            else:
                types[var] = "PHYSICAL"
        return types

    @staticmethod
    def _compute_oob_station_mask(
        coords: pd.DataFrame,
        grid_lats: np.ndarray,
        grid_lons: np.ndarray,
        max_dist_deg: Optional[float] = None,
    ) -> np.ndarray:
        """
        Compute boolean mask of shape ``(N_stations,)`` where ``True`` indicates the
        station lies within ``max_dist_deg`` of at least one grid cell (`MW-28`).
        """
        st_lats = coords["latitude"].to_numpy(dtype=np.float64)
        st_lons = coords["longitude"].to_numpy(dtype=np.float64)
        g_lats = np.asarray(grid_lats, dtype=np.float64)
        g_lons = np.asarray(grid_lons, dtype=np.float64)

        if max_dist_deg is None:
            dlat = float(np.median(np.abs(np.diff(np.sort(g_lats))))) if g_lats.size > 1 else 0.5
            dlon = float(np.median(np.abs(np.diff(np.sort(g_lons))))) if g_lons.size > 1 else 0.5
            lat_tol = max(1.5 * dlat, 1e-6)
            lon_tol = max(1.5 * dlon, 1e-6)
        else:
            lat_tol = float(max_dist_deg)
            lon_tol = float(max_dist_deg)

        min_lat_dist = np.min(np.abs(g_lats[:, None] - st_lats[None, :]), axis=0)
        min_lon_dist = np.min(np.abs(g_lons[:, None] - st_lons[None, :]), axis=0)
        return (min_lat_dist <= lat_tol) & (min_lon_dist <= lon_tol)

    def _extract_continuous_fields_xr(
        self,
        ds: xr.Dataset,
        coords: pd.DataFrame,
        continuous_methods: List[str],
        method_groups: Dict[str, List[str]],
        grid_lats: np.ndarray,
        grid_lons: np.ndarray,
        lat_dim: str,
        lon_dim: str,
        has_dem: bool,
        *,
        max_dist_deg: Optional[float] = None,
        pressure_levels: Optional[List[int]] = None,
    ) -> xr.Dataset:
        c_vars: List[str] = []
        for m in continuous_methods:
            c_vars.extend(method_groups[m])

        # Normalize 'pressure_level' -> 'level' if present (`MW-13`, `MW-34`)
        work_ds = ds
        if "pressure_level" in work_ds.dims or "pressure_level" in work_ds.coords:
            if "level" not in work_ds.dims and "level" not in work_ds.coords:
                work_ds = work_ds.rename({"pressure_level": "level"})

        # Define spatial bounding box around in-domain stations
        lat_idx_1 = int(np.abs(grid_lats - coords["latitude"].min()).argmin())
        lat_idx_2 = int(np.abs(grid_lats - coords["latitude"].max()).argmin())
        lon_idx_1 = int(np.abs(grid_lons - coords["longitude"].min()).argmin())
        lon_idx_2 = int(np.abs(grid_lons - coords["longitude"].max()).argmin())

        l_min, l_max = min(lat_idx_1, lat_idx_2), max(lat_idx_1, lat_idx_2)
        ln_min, ln_max = min(lon_idx_1, lon_idx_2), max(lon_idx_1, lon_idx_2)

        lat_slice = slice(max(0, l_min - 2), min(len(grid_lats), l_max + 3))
        lon_slice = slice(max(0, ln_min - 2), min(len(grid_lons), ln_max + 3))

        # Auxiliary Variable Management: Fetch 3D levels ONLY for [850, 700] when computing EELR (`MW-38`)
        fetch_vars = list(dict.fromkeys(c_vars))
        needs_physics = has_dem and ("thermodynamic" in method_groups or "hydrostatic" in method_groups)

        sfc_z_var = (
            "geopotential_at_surface"
            if "geopotential_at_surface" in work_ds.data_vars
            else ("z" if "z" in work_ds.data_vars and "level" not in work_ds["z"].dims else None)
        )
        if needs_physics and sfc_z_var and sfc_z_var not in fetch_vars:
            fetch_vars.append(sfc_z_var)

        temp_aliases_hydrostatic = (
            "2m_temperature",
            "t2m",
            "2t",
            "temperature_2m",
            "air_temperature",
            "temperature",
            "temp",
        )
        if needs_physics and "hydrostatic" in method_groups:
            temp_aux = next(
                (v for v in work_ds.data_vars if str(v).lower() in temp_aliases_hydrostatic and "level" not in work_ds[v].dims),
                None,
            )
            if temp_aux and temp_aux not in fetch_vars:
                fetch_vars.append(temp_aux)

        # Slice pressure levels on target dataset if requested (leaving EELR separate so we never load all 37 levels!)
        target_ds = work_ds[fetch_vars].isel({lat_dim: lat_slice, lon_dim: lon_slice})
        if pressure_levels is not None and "level" in target_ds.coords:
            v_levels = [lvl for lvl in pressure_levels if lvl in target_ds["level"].values]
            if v_levels:
                target_ds = target_ds.sel(level=v_levels)
        local_ds = target_ds.load()

        # Xarray spatial interpolation (runs purely in-memory on Numpy arrays)
        lats = xr.DataArray(coords.latitude.values, dims="station", coords={"station": coords.index.values})
        lons = xr.DataArray(coords.longitude.values, dims="station", coords={"station": coords.index.values})

        sampled_continuous = local_ds.interp({lat_dim: lats, lon_dim: lons}, method="linear")

        # PHYSICAL CORRECTIONS
        if needs_physics and sfc_z_var and sfc_z_var in sampled_continuous.data_vars:
            g = 9.80665
            grid_elev = sampled_continuous[sfc_z_var] / g
            station_elev = xr.DataArray(coords["dem"].values, dims=["station"], coords={"station": coords.index.values})

            # Calculate Dynamic Empirical Lapse Rate (EELR) slicing ONLY level=[850, 700] before .load() (`MW-38`)
            eelr: Optional[xr.DataArray] = None
            t3d_var = next((v for v in ("temperature", "t", "pressure_level_temperature") if v in work_ds.data_vars and "level" in work_ds[v].dims), None)
            z3d_var = next((v for v in ("geopotential", "z") if v in work_ds.data_vars and "level" in work_ds[v].dims), None)
            if t3d_var and z3d_var and "level" in work_ds.coords:
                avail_levels = set(np.asarray(work_ds["level"].values).tolist())
                if 850 in avail_levels and 700 in avail_levels:
                    eelr_ds = (
                        work_ds[[t3d_var, z3d_var]]
                        .sel(level=[850, 700])
                        .isel({lat_dim: lat_slice, lon_dim: lon_slice})
                        .load()
                    )
                    eelr_sampled = eelr_ds.interp({lat_dim: lats, lon_dim: lons}, method="linear")
                    t_850 = eelr_sampled[t3d_var].sel(level=850)
                    t_700 = eelr_sampled[t3d_var].sel(level=700)
                    z_850 = eelr_sampled[z3d_var].sel(level=850) / g
                    z_700 = eelr_sampled[z3d_var].sel(level=700) / g
                    dz = z_700 - z_850
                    raw_eelr = xr.where(dz != 0, (t_850 - t_700) / dz, 0.0065)
                    eelr = raw_eelr.clip(min=0.0, max=0.0098).fillna(0.0065)

            if eelr is None:
                eelr = xr.full_like(grid_elev, 0.0065)

            # Snapshot grid-level temperature before thermodynamic correction mutates it (`MW-57`)
            temp_col = next(
                (v for v in sampled_continuous.data_vars if str(v).lower() in temp_aliases_hydrostatic and "level" not in sampled_continuous[v].dims),
                None,
            )
            grid_temp_for_hydrostatic = sampled_continuous[temp_col].copy() if temp_col else None
            elev_valid = station_elev.notnull() & grid_elev.notnull()

            # Apply Thermodynamic Corrections only where station & grid elevations are finite
            if "thermodynamic" in method_groups:
                for temp_var in method_groups["thermodynamic"]:
                    corrected_temp = self._apply_lapse_rate_correction_xr(
                        sampled_continuous[temp_var], grid_elev, station_elev, eelr
                    )
                    sampled_continuous[temp_var] = xr.where(
                        elev_valid, corrected_temp, sampled_continuous[temp_var], keep_attrs=True
                    )

            # Apply Hydrostatic Corrections only where station & grid elevations are finite
            if "hydrostatic" in method_groups and grid_temp_for_hydrostatic is not None:
                for pres_var in method_groups["hydrostatic"]:
                    corrected_pres = self._apply_barometric_correction_xr(
                        sampled_continuous[pres_var], grid_temp_for_hydrostatic, grid_elev, station_elev, eelr
                    )
                    sampled_continuous[pres_var] = xr.where(
                        elev_valid, corrected_pres, sampled_continuous[pres_var], keep_attrs=True
                    )

        # Mask out-of-bounds stations explicitly (`MW-28`)
        in_domain = self._compute_oob_station_mask(coords, grid_lats, grid_lons, max_dist_deg=max_dist_deg)
        if not bool(np.all(in_domain)):
            in_domain_da = xr.DataArray(in_domain, dims="station", coords={"station": coords.index.values})
            sampled_continuous = sampled_continuous.where(in_domain_da)

        # Cleanup auxiliary variables not directly requested by user
        vars_to_drop = [v for v in sampled_continuous.data_vars if v not in c_vars]
        sampled_continuous = sampled_continuous.drop_vars(vars_to_drop)
        return sampled_continuous

    def _extract_nearest_fields_xr(
        self,
        ds: xr.Dataset,
        coords: pd.DataFrame,
        n_vars: List[str],
        grid_lats: np.ndarray,
        grid_lons: np.ndarray,
        lat_dim: str,
        lon_dim: str,
        *,
        max_dist_deg: Optional[float] = None,
    ) -> xr.Dataset:
        lat_idx = [int(np.abs(grid_lats - lat).argmin()) for lat in coords["latitude"]]
        lon_idx = [int(np.abs(grid_lons - lon).argmin()) for lon in coords["longitude"]]

        lat_idx_da = xr.DataArray(lat_idx, dims="station")
        lon_idx_da = xr.DataArray(lon_idx, dims="station")

        sampled_nearest = ds[n_vars].isel({lat_dim: lat_idx_da, lon_dim: lon_idx_da})
        sampled_nearest = sampled_nearest.assign_coords(station=("station", coords.index.values)).load()

        in_domain = self._compute_oob_station_mask(coords, grid_lats, grid_lons, max_dist_deg=max_dist_deg)
        if not bool(np.all(in_domain)):
            in_domain_da = xr.DataArray(in_domain, dims="station", coords={"station": coords.index.values})
            sampled_nearest = sampled_nearest.where(in_domain_da)

        return sampled_nearest

    def _extract_patch_fields_xr(
        self,
        ds: xr.Dataset,
        coords: pd.DataFrame,
        patch_methods: List[str],
        method_groups: Dict[str, List[str]],
        grid_lats: np.ndarray,
        grid_lons: np.ndarray,
        lat_dim: str,
        lon_dim: str,
        patch_radius: int,
        *,
        max_dist_deg: Optional[float] = None,
    ) -> xr.Dataset:
        p_vars: List[str] = []
        for m in patch_methods:
            p_vars.extend(method_groups[m])

        ds_vars = ds[p_vars]

        # 1. Calculate optimal center nodes in O(1)
        lat_diff = np.abs(grid_lats[:, None] - coords["latitude"].values)
        center_lat_idx = lat_diff.argmin(axis=0)

        lon_diff = np.abs(grid_lons[:, None] - coords["longitude"].values)
        center_lon_idx = lon_diff.argmin(axis=0)

        # 2. Build 3x3 Vectorized Patch Meshes natively across all stations
        patch_mesh = np.arange(-patch_radius, patch_radius + 1)

        lat_idx = np.clip(center_lat_idx[:, None] + patch_mesh, 0, len(grid_lats) - 1)
        lon_idx = np.clip(center_lon_idx[:, None] + patch_mesh, 0, len(grid_lons) - 1)

        # 3. Construct the Advanced Pointwise Xarray Target Coordinates
        stations_coord = coords.index.values
        lat_da = xr.DataArray(lat_idx, dims=["station", "patch_y"], coords={"station": stations_coord})
        lon_da = xr.DataArray(lon_idx, dims=["station", "patch_x"], coords={"station": stations_coord})

        # 4. Fetch patches into memory
        all_patches = ds_vars.isel({lat_dim: lat_da, lon_dim: lon_da}).load()

        # Mask out-of-bounds stations before reduction/unrolling (`MW-28`)
        in_domain = self._compute_oob_station_mask(coords, grid_lats, grid_lons, max_dist_deg=max_dist_deg)
        if not bool(np.all(in_domain)):
            in_domain_da = xr.DataArray(in_domain, dims="station", coords={"station": stations_coord})
            all_patches = all_patches.where(in_domain_da)

        # 5. Process Unrollings natively in RAM O(1)
        processed_patches = []
        if "patch_max" in patch_methods:
            reduced_max = all_patches[method_groups["patch_max"]].max(dim=["patch_y", "patch_x"], skipna=True)
            processed_patches.append(reduced_max)

        if "patch_flat" in patch_methods:
            flat_ds = all_patches[method_groups["patch_flat"]]
            stacked = flat_ds.stack(spatial=["patch_y", "patch_x"])

            flat_vars = {}
            for var in stacked.data_vars:
                var_da = stacked[var]
                for i in range(len(stacked.spatial)):
                    new_name = f"{var}_px{i}"
                    flat_vars[new_name] = var_da.isel(spatial=i).drop_vars(
                        ["spatial", lat_dim, lon_dim, "patch_y", "patch_x"], errors="ignore"
                    )

            reduced_flat = xr.Dataset(flat_vars)
            processed_patches.append(reduced_flat)

        sampled_patch = xr.merge(processed_patches)
        return sampled_patch

    def get_gridded_for_stations(
        self,
        groups: List[str],
        stations: Optional[Union[str, List[str]]] = None,
        years: Optional[Union[int, List[int]]] = None,
        variables: Optional[List[str]] = None,
        method_overrides: Optional[Dict[str, str]] = None,
        patch_radius: int = 1,
        interpolation: Optional[str] = None,
        first_date: Optional[Union[str, pd.Timestamp]] = None,
        last_date: Optional[Union[str, pd.Timestamp]] = None,
        pressure_levels: Optional[List[int]] = None,
        max_dist_deg: Optional[float] = None,
        legacy_missing_mask: bool = False,
    ) -> Tuple[Dict[str, pd.DataFrame], Dict[str, pd.DataFrame]]:
        """
        Extract gridded weather data for a list of stations with canonical unit harmonization
        (`MW-02`), pressure-level support (`MW-13`), out-of-bounds masking (`MW-28`),
        and unified boolean validity masks (`MW-34`, `DEC-036`).

        Returns:
            Tuple[Dict[str, pd.DataFrame], Dict[str, pd.DataFrame]]:
                - First Dict: Contains native temporal resolution DataFrames for each group.
                - Second Dict: Contains matched boolean mask DataFrames where ``True = valid``
                  and ``False = missing`` (or legacy ``1 = missing`` integer mask when
                  deprecated ``legacy_missing_mask=True`` is explicitly passed).
        """
        if legacy_missing_mask:
            warnings.warn(
                "legacy_missing_mask=True (1=missing integer mask) is deprecated and will be "
                "removed in 0.4.0; default boolean validity mask uses True=valid, False=missing (DEC-036).",
                DeprecationWarning,
                stacklevel=2,
            )

        self._validate_groups(groups)
        valid_stations = self.validate_stations(stations)
        if not valid_stations:
            return GriddedResult({}, {})

        if interpolation:
            if method_overrides is None:
                method_overrides = {}
            interp_map = {
                "patch": "patch_flat",
                "peak_preserving": "patch_max",
                "bilinear": "linear",
                "nearest": "nearest",
            }
            mapped_method = interp_map.get(interpolation, interpolation)
            if variables:
                for var in variables:
                    if var not in method_overrides:
                        method_overrides[var] = mapped_method

        target_years = [years] if isinstance(years, int) else (years or self.years)
        target_years = self._validate_years(target_years)

        coords = self.stations_table.loc[valid_stations].dropna(subset=["latitude", "longitude"]).copy()
        if coords.empty:
            return GriddedResult({}, {})

        station_bbox = SpatialBoundingBox(
            lat_min=float(coords["latitude"].min()),
            lat_max=float(coords["latitude"].max()),
            lon_min=float(coords["longitude"].min()),
            lon_max=float(coords["longitude"].max()),
        )

        elev_aliases = [c for c in ["DEM", "dem", "elevation", "Elevation", "z"] if c in coords.columns]
        if not elev_aliases:
            has_dem = False
            print("Warning: Station DEM/Elevation not found. Topographic corrections will be bypassed.")
        else:
            coalesced_dem: Optional[pd.Series] = None
            for alias in elev_aliases:
                col_data = coords[alias]
                if isinstance(col_data, pd.DataFrame):
                    col_data = col_data.bfill(axis=1).iloc[:, 0]
                numeric_col = pd.to_numeric(col_data, errors="coerce")
                coalesced_dem = numeric_col if coalesced_dem is None else coalesced_dem.fillna(numeric_col)
            coords = coords.drop(columns=elev_aliases)
            coords["dem"] = coalesced_dem
            has_dem = bool(coords["dem"].notna().any())
            if not has_dem:
                print("Warning: All station elevations are NaN. Topographic corrections will be bypassed.")

        extracted_dfs: Dict[str, pd.DataFrame] = {}
        mask_dfs: Dict[str, pd.DataFrame] = {}
        for group in groups:
            yearly_dfs: List[pd.DataFrame] = []

            # Fast-fail: validate that requested variables exist in this group and close peek handle (`MW-38`)
            if variables:
                peek_ds = None
                for peek_year in target_years:
                    peek_ds = self._open_gridded_zarr(group, peek_year, lazy=True)
                    if peek_ds is not None:
                        break
                if peek_ds is not None:
                    try:
                        available_vars = [v for v in peek_ds.data_vars if v not in ("spatial_ref", "crs")]
                    finally:
                        try:
                            peek_ds.close()
                        except Exception:
                            pass
                    missing_vars = [v for v in variables if v not in available_vars]
                    if len(missing_vars) == len(variables):
                        raise ValueError(
                            f"None of the requested variables {variables} exist in "
                            f"'{group}'. Available variables: {available_vars}"
                        )
                    if missing_vars:
                        print(
                            f"Warning: Variables {missing_vars} not found in '{group}'. "
                            f"Proceeding with: {[v for v in variables if v in available_vars]}"
                        )

            for year in tqdm(target_years, desc=f"Extracting {group}"):
                ds_handle = self._open_gridded_zarr(group, year, lazy=True)
                if ds_handle is None:
                    continue

                try:
                    ds = ds_handle
                    # Normalize CADS 'pressure_level' -> 'level' (`MW-13`, `MW-34`)
                    if "pressure_level" in ds.dims or "pressure_level" in ds.coords:
                        if "level" not in ds.dims and "level" not in ds.coords:
                            ds = ds.rename({"pressure_level": "level"})

                    has_time = "time" in ds.dims or "time" in ds.coords
                    # Validate constraints dynamically passing station bbox (`MW-28`)
                    if has_time:
                        validate_gridded_dataset(
                            ds,
                            product_name=group,
                            requested_freq=self.freq,
                            bbox=station_bbox,
                        )
                    else:
                        lat_chk, lon_chk = find_spatial_dimensions(ds)
                        if lat_chk is None or lon_chk is None:
                            raise ValueError(f"[{group}] Timeless gridded dataset is missing spatial dimensions.")

                    # Apply direct inclusive temporal constraints (`MW-25`)
                    if has_time and (first_date or last_date):
                        f_dt, l_dt = parse_date_bounds(
                            first_date if first_date is not None else ds["time"].values[0],
                            last_date if last_date is not None else ds["time"].values[-1],
                            inclusive_date_only=True,
                        )
                        ds = ds.sel(time=slice(f_dt if first_date else None, l_dt if last_date else None))

                    if has_time and len(ds.time) == 0:
                        continue

                    requested_vars = variables if variables else [v for v in ds.data_vars if v not in ("spatial_ref", "crs")]
                    valid_vars = [v for v in requested_vars if v in ds.data_vars]
                    if not valid_vars:
                        continue

                    # Group variables by their scientifically correct extraction method
                    method_groups: Dict[str, List[str]] = {}
                    for var in valid_vars:
                        method = self._get_optimal_extraction_method(var, method_overrides)
                        method_groups.setdefault(method, []).append(var)

                    lat_dim = "lat" if "lat" in ds.coords else "latitude"
                    lon_dim = "lon" if "lon" in ds.coords else "longitude"
                    grid_lats = ds[lat_dim].values
                    grid_lons = ds[lon_dim].values

                    # Filter non-continuous dataset by pressure_levels (continuous keeps [850, 700] for EELR first!)
                    ds_for_non_cont = ds
                    if pressure_levels is not None and "level" in ds_for_non_cont.coords:
                        v_levels = [lvl for lvl in pressure_levels if lvl in ds_for_non_cont["level"].values]
                        if v_levels:
                            ds_for_non_cont = ds_for_non_cont.sel(level=v_levels)

                    group_results: List[xr.Dataset] = []

                    # --- CONTINUOUS FIELDS (Linear, Thermodynamic, Hydrostatic) ---
                    continuous_methods = [m for m in ["linear", "thermodynamic", "hydrostatic"] if m in method_groups]
                    if continuous_methods:
                        sampled_continuous = self._extract_continuous_fields_xr(
                            ds,
                            coords,
                            continuous_methods,
                            method_groups,
                            grid_lats,
                            grid_lons,
                            lat_dim,
                            lon_dim,
                            has_dem,
                            max_dist_deg=max_dist_deg,
                            pressure_levels=pressure_levels,
                        )
                        group_results.append(sampled_continuous)

                    # --- NEAREST FIELDS (LandCover, Categorical) ---
                    if "nearest" in method_groups:
                        sampled_nearest = self._extract_nearest_fields_xr(
                            ds_for_non_cont,
                            coords,
                            method_groups["nearest"],
                            grid_lats,
                            grid_lons,
                            lat_dim,
                            lon_dim,
                            max_dist_deg=max_dist_deg,
                        )
                        group_results.append(sampled_nearest)

                    # --- PATCH FIELDS (Precipitation / Wind Gusts) ---
                    patch_methods = [m for m in ["patch_max", "patch_flat"] if m in method_groups]
                    if patch_methods:
                        sampled_patch = self._extract_patch_fields_xr(
                            ds_for_non_cont,
                            coords,
                            patch_methods,
                            method_groups,
                            grid_lats,
                            grid_lons,
                            lat_dim,
                            lon_dim,
                            patch_radius,
                            max_dist_deg=max_dist_deg,
                        )
                        group_results.append(sampled_patch)

                    # --- Merge, Mask Sentinels (`MW-15`), & Convert to Canonical Units (`MW-02`) ---
                    nuisance_coords = [
                        lat_dim, lon_dim, "latitude", "longitude", "y", "x", "step",
                        "number", "surface", "valid_time", "height",
                        "spatial", "band", "spatial_ref", "crs", "patch_y", "patch_x",
                    ]

                    clean_results: List[xr.Dataset] = []
                    for res_ds in group_results:
                        drop_c = [c for c in nuisance_coords if c in res_ds.coords or c in res_ds.data_vars]
                        clean_results.append(res_ds.drop_vars(drop_c, errors="ignore"))

                    merged_yearly_ds = xr.merge(clean_results, compat="override")

                    # Mask unphysical sentinel fill values (e.g. IMERG -9999.9) (`MW-15`)
                    for dv in list(merged_yearly_ds.data_vars):
                        merged_yearly_ds[dv] = mask_sentinel_values(merged_yearly_ds[dv])

                    # Canonical physical unit conversion (K -> degC, m -> mm, hPa -> Pa, etc.) (`MW-02`)
                    step_seconds: Optional[float] = 1800.0 if group.lower() == "imerg" else None
                    merged_yearly_ds = convert_dataset_units(merged_yearly_ds, step_seconds=step_seconds)

                    df = merged_yearly_ds.to_dataframe().reset_index()

                    cols_to_drop = [c for c in nuisance_coords if c in df.columns]
                    df = df.drop(columns=cols_to_drop, errors="ignore")

                    # If 'level' exists, merge level into parameter string (e.g., 'temperature_850')
                    if "level" in df.columns:
                        actual_val_vars: List[str] = []
                        level_vars: List[str] = []
                        for col in df.columns:
                            if col in valid_vars:
                                actual_val_vars.append(col)
                                if "level" in merged_yearly_ds[col].dims:
                                    level_vars.append(col)
                            else:
                                for base_var in valid_vars:
                                    if col.startswith(f"{base_var}_px"):
                                        actual_val_vars.append(col)
                                        if "level" in merged_yearly_ds[col].dims:
                                            level_vars.append(col)
                                        break

                        id_vars = [c for c in df.columns if c not in actual_val_vars and c != "level"]
                        df_melt = df.melt(id_vars=id_vars + ["level"], value_vars=actual_val_vars, var_name="base_param")

                        is_level_var = df_melt["base_param"].isin(level_vars)
                        df_3d = df_melt[is_level_var].copy()
                        dedup_cols = [c for c in ["time", "station", "base_param"] if c in df_melt.columns]
                        df_2d = df_melt[~is_level_var].drop_duplicates(subset=dedup_cols).copy()
                        df_melt = pd.concat([df_3d, df_2d])

                        lvl_suffix = np.where(
                            df_melt["level"].notna() & df_melt["base_param"].isin(level_vars),
                            "_" + df_melt["level"].fillna(0).astype(int).astype(str),
                            "",
                        )
                        df_melt["parameter"] = df_melt["base_param"].astype(str) + lvl_suffix
                        idx_cols = [c for c in ["time", "station"] if c in df_melt.columns]
                        df = df_melt.pivot_table(index=idx_cols, columns="parameter", values="value").reset_index()

                    yearly_dfs.append(df)
                    if not has_time:
                        break
                finally:
                    try:
                        ds_handle.close()
                    except Exception:
                        pass

            if not yearly_dfs:
                continue

            group_df = pd.concat(yearly_dfs, ignore_index=True)
            pivot_col = "station" if "station" in group_df.columns else "station_id"
            param_cols = [c for c in group_df.columns if c not in ["time", pivot_col]]

            if "time" in group_df.columns:
                group_df = _normalize_time_column(group_df)
                group_df = _deduplicate_obs_frame(
                    group_df[["time", pivot_col] + param_cols],
                    ["time", pivot_col],
                    param_cols,
                )
                pivoted_df = group_df.pivot(index="time", columns=pivot_col, values=param_cols)
                pivoted_df = pivoted_df.reorder_levels([1, 0], axis=1).sort_index(axis=1).sort_index()
                pivoted_df.columns.names = ["station_id", "parameter"]
            else:
                static_df = group_df.drop_duplicates(subset=[pivot_col]).set_index(pivot_col)[param_cols]
                stacked = static_df.stack(future_stack=True)
                pivoted_df = stacked.to_frame().T
                pivoted_df.index = pd.Index(["static"], name="time")
                pivoted_df.columns = pd.MultiIndex.from_tuples(
                    [(st, param) for st, param in pivoted_df.columns],
                    names=["station_id", "parameter"],
                )
                pivoted_df = pivoted_df.sort_index(axis=1)

            # Unified boolean validity mask: True = valid, False = missing (`MW-34`, `DEC-036`)
            if legacy_missing_mask:
                mask_df = pivoted_df.isna().astype(int)
            else:
                mask_df = (~pivoted_df.isna()).astype(bool)

            extracted_dfs[group] = pivoted_df
            mask_dfs[group] = mask_df

        return GriddedResult(extracted_dfs, mask_dfs)

    @staticmethod
    def spatial_sel(
        ds: xr.Dataset,
        lat_slice: Optional[slice] = None,
        lon_slice: Optional[slice] = None,
    ) -> xr.Dataset:
        """
        Order-aware and ``[0, 360)``-aware spatial selection utility (`MW-28`).

        Detects ascending vs descending coordinate orientation on ``lat``/``latitude``/``y``
        and ``lon``/``longitude``/``x`` and delegates prime-meridian / ``[0, 360)`` bounding
        boxes to ``slice_bbox_lon_aware``.
        """
        lat_dim, lon_dim = find_spatial_dimensions(ds)
        if lat_dim is None:
            lat_dim = "lat" if "lat" in ds.coords else ("latitude" if "latitude" in ds.coords else None)
        if lon_dim is None:
            lon_dim = "lon" if "lon" in ds.coords else ("longitude" if "longitude" in ds.coords else None)

        # Normalize flipped user slice bounds to (lo, hi) first
        lat_lo = lat_hi = None
        if lat_slice is not None and lat_dim is not None:
            if lat_slice.start is not None and lat_slice.stop is not None and lat_slice.start > lat_slice.stop:
                warnings.warn(
                    f"Flipped latitude slice detected ({lat_slice.start} to {lat_slice.stop}). Auto-correcting.",
                    UserWarning,
                )
                lat_lo, lat_hi = float(lat_slice.stop), float(lat_slice.start)
            else:
                lat_lo = float(lat_slice.start) if lat_slice.start is not None else None
                lat_hi = float(lat_slice.stop) if lat_slice.stop is not None else None

        lon_lo = lon_hi = None
        if lon_slice is not None and lon_dim is not None:
            if lon_slice.start is not None and lon_slice.stop is not None and lon_slice.start > lon_slice.stop:
                warnings.warn(
                    f"Flipped longitude slice detected ({lon_slice.start} to {lon_slice.stop}). Auto-correcting.",
                    UserWarning,
                )
                lon_lo, lon_hi = float(lon_slice.stop), float(lon_slice.start)
            else:
                lon_lo = float(lon_slice.start) if lon_slice.start is not None else None
                lon_hi = float(lon_slice.stop) if lon_slice.stop is not None else None

        # Use [0, 360)-safe slice_bbox_lon_aware when full bounding box is supplied
        if (
            lat_dim is not None
            and lon_dim is not None
            and lat_lo is not None
            and lat_hi is not None
            and lon_lo is not None
            and lon_hi is not None
        ):
            box = SpatialBoundingBox(lat_min=lat_lo, lat_max=lat_hi, lon_min=lon_lo, lon_max=lon_hi)
            return slice_bbox_lon_aware(ds, box, lat_dim=lat_dim, lon_dim=lon_dim)

        sel_dict: Dict[str, slice] = {}
        if lat_slice is not None and lat_dim is not None:
            lat_vals = np.asarray(ds[lat_dim].values)
            is_lat_desc = lat_vals.size > 1 and lat_vals[0] > lat_vals[-1]
            sel_dict[lat_dim] = slice(lat_hi, lat_lo) if is_lat_desc else slice(lat_lo, lat_hi)

        if lon_slice is not None and lon_dim is not None:
            lon_vals = np.asarray(ds[lon_dim].values)
            if lon_vals.size > 0 and float(np.nanmax(lon_vals)) > 180.0 and lon_lo is not None and lon_hi is not None and lon_lo < 0:
                lat_vals_all = np.asarray(ds[lat_dim].values) if lat_dim else np.array([-90.0, 90.0])
                box = SpatialBoundingBox(
                    lat_min=float(np.nanmin(lat_vals_all)),
                    lat_max=float(np.nanmax(lat_vals_all)),
                    lon_min=lon_lo,
                    lon_max=lon_hi,
                )
                return slice_bbox_lon_aware(ds, box, lat_dim=lat_dim or "lat", lon_dim=lon_dim)
            is_lon_desc = lon_vals.size > 1 and lon_vals[0] > lon_vals[-1]
            sel_dict[lon_dim] = slice(lon_hi, lon_lo) if is_lon_desc else slice(lon_lo, lon_hi)

        return ds.sel(sel_dict) if sel_dict else ds

    def _export_df(self, df: pd.DataFrame, as_numpy: bool = False, copy: bool = False, fill_value=None) -> FrameArray:
        if fill_value is not None:
            df = df.fillna(fill_value)
            
        if as_numpy:
            # Enforce fixed lexicographic ordering before numpy flatten
            # to prevent station/parameter axis scrambling
            df = df.sort_index(axis=1)
            stations = df.columns.unique(0)
            parameters = df.columns.unique(1)
            if len(stations) > 0 and len(parameters) > 0:
                res = df.values.reshape(-1, len(stations), len(parameters))
            else:
                res = np.empty((len(df), 0, 0))
            return res
        return df.copy() if copy else df

    def _extract_column_sources(self, full_df: pd.DataFrame) -> pd.DataFrame:
        """
        Record all originating observation source(s) of every ``(station, parameter)`` series
        without overwriting shared station/parameter provenance (`MW-33`).

        Args:
            full_df: Long-format frame with columns time, station_id, parameters
                and the '__source__' tag column.

        Returns:
            Frame without the '__source__' column. Provenance is stored in
            ``self._column_sources`` and ``self._column_sources_multi``.
        """
        if "__source__" not in full_df.columns:
            return full_df
        values = [c for c in full_df.columns if not _is_metadata_or_qc_column(c)]
        sources: Dict[Tuple[str, str], str] = {}
        sources_multi: Dict[Tuple[str, str], Set[str]] = {}
        if values and "station_id" in full_df.columns:
            if "sensor_id" in full_df.columns:
                work = full_df.copy()
                work["_sid_norm"] = work["sensor_id"].fillna("").astype(str)
                present = work.groupby(["station_id", "_sid_norm", "__source__"])[values].count() > 0
                for (station, sid, src), row in present.iterrows():
                    norm_src = _normalize_source_name(str(src))
                    for col in row.index[row.to_numpy()]:
                        canon_col = str(canonicalize_variable_name(col, source=norm_src))
                        pname = canon_col if sid in ("", "primary") else f"{canon_col}_{sid}"
                        key = (str(station), pname)
                        sources.setdefault(key, norm_src)
                        sources_multi.setdefault(key, set()).add(norm_src)
            else:
                present = full_df.groupby(["station_id", "__source__"])[values].count() > 0
                for (station, src), row in present.iterrows():
                    norm_src = _normalize_source_name(str(src))
                    for col in row.index[row.to_numpy()]:
                        canon_col = str(canonicalize_variable_name(col, source=norm_src))
                        key = (str(station), canon_col)
                        sources.setdefault(key, norm_src)
                        sources_multi.setdefault(key, set()).add(norm_src)
        self._column_sources = sources
        self._column_sources_multi = sources_multi
        return full_df.drop(columns=["__source__"])

    def _source_columns(self, source: str) -> pd.MultiIndex:
        """
        Select the (station, parameter) columns of self.observations that came from one source.

        Args:
            source: Observation source name ('tahmo', 'ghcn', 'cds_insitu').

        Returns:
            MultiIndex of (station_id, parameter) pairs, length N_cols_source.
        """
        columns = self.observations.columns
        multi_map: Dict[Tuple[str, str], Set[str]] = getattr(self, "_column_sources_multi", None) or {}
        mapping = getattr(self, "_column_sources", None) or {}
        norm_source = _normalize_source_name(source)
        if not multi_map and not mapping:
            if len(self.source_obs) == 1 and _normalize_source_name(self.source_obs[0]) == norm_source:
                return columns
            return columns[:0]
        keep: List[int] = []
        for i, col in enumerate(columns):
            key = (str(col[0]), str(col[1]))
            if key in multi_map:
                if norm_source in multi_map[key]:
                    keep.append(i)
            elif _normalize_source_name(mapping.get(key, "")) == norm_source:
                keep.append(i)
        return columns[keep]

    @staticmethod
    def _empty_observation_frame() -> "ObservationDataFrame":
        """
        Return an empty frame with a naive 'time' index and (station_id, parameter) columns.
        """
        index = pd.DatetimeIndex([], name="time")
        columns = pd.MultiIndex.from_arrays([[], []], names=["station_id", "parameter"])
        return ObservationDataFrame(index=index, columns=columns)

    @staticmethod
    def _standardize_frame(df: pd.DataFrame) -> pd.DataFrame:
        """
        Enforce a tz-naive DatetimeIndex named 'time' and columns named (station_id, parameter).

        Args:
            df: Frame of shape (T, N_cols) with two-level columns.

        Returns:
            Frame of shape (T, N_cols) with standardized index and column names.
        """
        index = pd.DatetimeIndex(df.index)
        if index.tz is not None:
            index = index.tz_convert("UTC").tz_localize(None)
        df.index = index.rename("time")
        df.columns = df.columns.set_names(["station_id", "parameter"])
        return df.sort_index()

    def get_source_observations(
        self,
        source: str,
        stations: Optional[Union[str, List[str]]] = None,
        parameters: Optional[Union[str, List[str]]] = None,
        first_date: Optional[Union[str, pd.Timestamp]] = None,
        last_date: Optional[Union[str, pd.Timestamp]] = None,
        return_mask: bool = False,
        as_numpy: bool = False,
        split: Optional[Literal["train", "test"]] = None,
        copy: bool = False,
    ) -> Union[ObservationDataFrame, np.ndarray, Tuple[Union[ObservationDataFrame, np.ndarray], Union[ObservationDataFrame, np.ndarray]]]:
        """
        Return observations restricted to a single registered observation source (`MW-59`).

        Shapes: ``(T, N_stations_source * C_parameters_source)`` as DataFrame, or
        ``(T, N_stations_source, C_parameters_source)`` when ``as_numpy=True``.
        """
        obs, mask = self.get_observations(
            stations=stations,
            parameters=parameters,
            first_date=first_date,
            last_date=last_date,
            return_mask=True,
            as_numpy=False,
            split=split,
            copy=True,
        )
        if not isinstance(obs, pd.DataFrame) or obs.empty:
            obs = self._empty_observation_frame()
            mask = self._empty_observation_frame()
        else:
            cols = self._source_columns(source)
            keep = obs.columns.intersection(cols, sort=False)
            obs = obs.loc[:, keep]
            mask = mask.loc[:, keep] if isinstance(mask, pd.DataFrame) and not mask.empty else ~obs.isna()
            obs = ObservationDataFrame(self._standardize_frame(obs))
            mask = ObservationDataFrame(self._standardize_frame(mask))
        if as_numpy:
            if obs.empty:
                obs_out, mask_out = np.empty((0, 0, 0)), np.empty((0, 0, 0), dtype=bool)
            else:
                full = pd.MultiIndex.from_product(
                    [obs.columns.unique(0), obs.columns.unique(1)], names=obs.columns.names
                )
                obs_out = self._export_df(obs.reindex(columns=full), as_numpy=True, copy=copy)
                mask_out = self._export_df(mask.reindex(columns=full, fill_value=False), as_numpy=True, copy=copy)
        else:
            obs_out, mask_out = (obs.copy(), mask.copy()) if copy else (obs, mask)
        return (obs_out, mask_out) if return_mask else obs_out

    _get_source_observations = get_source_observations

    def get_tahmo_observations(
        self,
        stations: Optional[Union[str, List[str]]] = None,
        parameters: Optional[Union[str, List[str]]] = None,
        first_date: Optional[Union[str, pd.Timestamp]] = None,
        last_date: Optional[Union[str, pd.Timestamp]] = None,
        return_mask: bool = False,
        as_numpy: bool = False,
        split: Optional[Literal["train", "test"]] = None,
        copy: bool = False,
    ) -> Union[ObservationDataFrame, np.ndarray, Tuple[Union[ObservationDataFrame, np.ndarray], Union[ObservationDataFrame, np.ndarray]]]:
        """Get TAHMO station observations only; delegates to ``get_source_observations('tahmo', ...)``."""
        return self.get_source_observations(
            "tahmo", stations, parameters, first_date, last_date, return_mask, as_numpy, split, copy
        )

    def get_cds_insitu_observations(
        self,
        stations: Optional[Union[str, List[str]]] = None,
        parameters: Optional[Union[str, List[str]]] = None,
        first_date: Optional[Union[str, pd.Timestamp]] = None,
        last_date: Optional[Union[str, pd.Timestamp]] = None,
        return_mask: bool = False,
        as_numpy: bool = False,
        split: Optional[Literal["train", "test"]] = None,
        copy: bool = False,
    ) -> Union[ObservationDataFrame, np.ndarray, Tuple[Union[ObservationDataFrame, np.ndarray], Union[ObservationDataFrame, np.ndarray]]]:
        """Get Copernicus CDS in-situ station observations only; delegates to ``get_source_observations('cds_insitu', ...)``."""
        return self.get_source_observations(
            "cds_insitu", stations, parameters, first_date, last_date, return_mask, as_numpy, split, copy
        )

    def get_ghcn_observations(
        self,
        stations: Optional[Union[str, List[str]]] = None,
        parameters: Optional[Union[str, List[str]]] = None,
        first_date: Optional[Union[str, pd.Timestamp]] = None,
        last_date: Optional[Union[str, pd.Timestamp]] = None,
        return_mask: bool = False,
        as_numpy: bool = False,
        split: Optional[Literal["train", "test"]] = None,
        copy: bool = False,
    ) -> Union[ObservationDataFrame, np.ndarray, Tuple[Union[ObservationDataFrame, np.ndarray], Union[ObservationDataFrame, np.ndarray]]]:
        """Get GHCN station observations only; delegates to ``get_source_observations('ghcn', ...)``."""
        return self.get_source_observations(
            "ghcn", stations, parameters, first_date, last_date, return_mask, as_numpy, split, copy
        )

    @staticmethod
    def align_observations(
        strands: Dict[str, pd.DataFrame],
        how: Literal["outer", "inner"] = "outer",
        freq: Optional[str] = None,
    ) -> pd.DataFrame:
        """
        Merge per-source observation frames onto a common tz-naive UTC time index with
        canonical physical unit harmonization (`MW-02`) and optional conservative frequency
        resampling (`MW-33`).

        Mathematical docstring:
            Inputs: ``{name: (T_k, N_k * C_k)}``.
            Output: ``(T_aligned, sum_k N_k * C_k)`` with tz-naive UTC DatetimeIndex named
            ``'time'`` and 3-level MultiIndex columns ``('source', 'station_id', 'parameter')``.

        Args:
            strands: Mapping from source name to its observation DataFrame.
            how: ``'outer'`` keeps the union of timestamps; ``'inner'`` keeps the intersection.
            freq: Optional target pandas frequency string (e.g. ``'1h'``, ``'1D'``). When
                supplied, each strand is resampled conservatively (``sum`` for accumulations,
                ``mean`` for state/rate variables, ``max`` for gusts) before concatenation
                to prevent high-frequency/daily outer-join RAM blowup.

        Returns:
            Concatenated DataFrame with three-level columns ``(source, station_id, parameter)``.
        """
        if freq is not None:
            try:
                norm_freq = pd.tseries.frequencies.to_offset(freq).freqstr
            except ValueError as exc:
                raise ValueError(f"Invalid frequency string for align_observations: {freq!r}") from exc
        else:
            norm_freq = None

        prepared: Dict[str, pd.DataFrame] = {}
        for name, df in strands.items():
            if df is None or df.empty:
                continue
            work = df.copy()
            idx = pd.DatetimeIndex(pd.to_datetime(work.index, utc=True)).tz_convert("UTC").tz_localize(None)
            work.index = idx.rename("time")
            work = work.sort_index()
            work = MasharikiWeatherDataset._harmonize_obs_units(work, norm_source=_normalize_source_name(name))

            if norm_freq is not None:
                res_obj = work.resample(norm_freq)
                method_buckets: Dict[str, List[Any]] = {}
                for col in work.columns:
                    var_name = str(col[-1]) if isinstance(col, tuple) else str(col)
                    agg = _physical_agg_for_column(var_name)
                    method_buckets.setdefault(agg, []).append(col)
                parts: List[pd.DataFrame] = []
                for agg, cols in method_buckets.items():
                    if agg == "sum":
                        parts.append(res_obj[cols].sum(min_count=1))
                    elif agg == "max":
                        parts.append(res_obj[cols].max())
                    elif agg == "min":
                        parts.append(res_obj[cols].min())
                    else:
                        parts.append(res_obj[cols].mean())
                work = pd.concat(parts, axis=1).sort_index(axis=1)
            prepared[name] = work

        if not prepared:
            cols = pd.MultiIndex.from_tuples([], names=["source", "station_id", "parameter"])
            return pd.DataFrame(index=pd.DatetimeIndex([], name="time"), columns=cols)

        out = pd.concat(prepared, axis=1, join=how, keys=list(prepared.keys()))
        out.columns = out.columns.set_names(["source", "station_id", "parameter"])
        index = pd.DatetimeIndex(out.index)
        if index.tz is not None:
            index = index.tz_convert("UTC").tz_localize(None)
        out.index = index.rename("time")
        return out.sort_index()

    def get_observations(
        self,
        stations: Optional[Union[str, List[str]]] = None,
        parameters: Optional[Union[str, List[str]]] = None,
        first_date: Optional[Union[str, pd.Timestamp]] = None,
        last_date: Optional[Union[str, pd.Timestamp]] = None,
        return_mask: bool = False,
        as_numpy: bool = False,
        split: Optional[Literal["train", "test"]] = None,
        copy: bool = False,
    ) -> Union[ObservationDataFrame, np.ndarray, Tuple[Union[ObservationDataFrame, np.ndarray], Union[ObservationDataFrame, np.ndarray]]]:
        """
        Get observation time series and quality masks across stations and parameters.

        Enforces strict temporal split isolation (`MW-25`):
        - ``split="train"`` selects rows strictly ``< test_set_start`` (without subtracting 1 minute).
        - ``split="test"`` selects rows ``>= test_set_start``.
        - Passing ``split`` alongside ``first_date`` or ``last_date`` raises ``ValueError``.
        - Date-only ``last_date`` strings/dates expand inclusively to ``23:59:59.999999``.
        """
        valid_stations = self.validate_stations(stations)
        if not valid_stations:
            out_obs = np.empty((0, 0, 0)) if as_numpy else ObservationDataFrame()
            out_mask = np.empty((0, 0, 0), dtype=bool) if as_numpy else ObservationDataFrame()
            return (out_obs, out_mask) if return_mask else out_obs

        stations_loc = slice(None) if stations is None else valid_stations

        if split is not None:
            if split not in ("train", "test"):
                raise ValueError(f"Invalid split value: {split}. Expected 'train' or 'test'.")
            if first_date is not None or last_date is not None:
                raise ValueError("Cannot provide both 'split' and 'first_date' / 'last_date'.")

        if not hasattr(self, "observations") or self.observations is None or self.observations.empty:
            out_obs = np.empty((0, 0, 0)) if as_numpy else ObservationDataFrame()
            out_mask = np.empty((0, 0, 0), dtype=bool) if as_numpy else ObservationDataFrame()
            return (out_obs, out_mask) if return_mask else out_obs

        # Normalize observation index comparison cleanly for both naive and tz-aware legacy frames
        obs_index = pd.DatetimeIndex(self.observations.index)
        obs_index_naive = obs_index.tz_convert("UTC").tz_localize(None) if obs_index.tz is not None else obs_index

        if split == "train":
            split_ts = parse_utc_naive(self.test_set_start)
            row_mask = obs_index_naive < split_ts
        elif split == "test":
            split_ts = parse_utc_naive(self.test_set_start)
            row_mask = obs_index_naive >= split_ts
        else:
            row_mask = np.ones(len(obs_index_naive), dtype=bool)
            if first_date is not None:
                f_ts = parse_utc_naive(first_date)
                row_mask &= obs_index_naive >= f_ts
            if last_date is not None:
                _, l_ts = parse_date_bounds(
                    first_date if first_date is not None else last_date,
                    last_date,
                    inclusive_date_only=True,
                )
                row_mask &= obs_index_naive <= l_ts

        # Match parameters across canonical, alias, and sensor-qualified names
        if parameters is not None:
            req_params = [parameters] if isinstance(parameters, str) else list(parameters)
            col_params = self.observations.columns.get_level_values(1).unique()
            matched_params = []
            for req in req_params:
                req_canon = str(canonicalize_variable_name(req))
                for c in col_params:
                    if c == req or c == req_canon or c.startswith(req + "_") or c.startswith(req_canon + "_"):
                        matched_params.append(c)
                    elif req.lower() in CANONICAL_VARIABLE_METADATA.get(c, {}).get("aliases", []):
                        matched_params.append(c)
                    elif c.lower() in CANONICAL_VARIABLE_METADATA.get(req_canon, {}).get("aliases", []):
                        matched_params.append(c)
            matched_params = list(dict.fromkeys(matched_params))
            if not matched_params:
                logger.warning("None of requested parameters %s found in dataset.", req_params)
                warnings.warn(f"None of requested parameters {req_params} found in dataset.", UserWarning, stacklevel=2)
                out_obs = np.empty((0, 0, 0)) if as_numpy else ObservationDataFrame()
                out_mask = np.empty((0, 0, 0), dtype=bool) if as_numpy else ObservationDataFrame()
                return (out_obs, out_mask) if return_mask else out_obs
            parameters_loc = matched_params
        else:
            parameters_loc = slice(None)

        obs_slice = self.observations.loc[row_mask, (stations_loc, parameters_loc)]
        mask_slice = (
            self.mask.loc[row_mask, (stations_loc, parameters_loc)]
            if hasattr(self, "mask") and not self.mask.empty
            else (~obs_slice.isna())
        )

        obs_out = self._export_df(obs_slice, as_numpy=as_numpy, copy=copy)
        mask_out = self._export_df(mask_slice, as_numpy=as_numpy, copy=copy)

        if not as_numpy:
            obs_out = ObservationDataFrame(obs_out)
            mask_out = ObservationDataFrame(mask_out)

        return (obs_out, mask_out) if return_mask else obs_out

    def load_gridded_datasets(
        self,
        groups: List[str],
        years: Optional[Union[int, List[int]]] = None,
        *,
        cache_local: bool = False,
        force: bool = False,
        optimize: bool = False,
        swap: Optional[bool] = None,
        num_workers: int = 16,
    ) -> Dict[str, xr.Dataset]:
        """
        Load gridded datasets for the requested groups and years, optionally caching
        remote Hugging Face stores locally on disk (`cache_local=True`) (`MW-41`, `MW-59`).

        Args:
            groups: List of gridded group names to load.
            years: Optional year or list of years.
            cache_local: If ``True``, downloads and caches remote stores locally before opening.
            force: When ``cache_local=True``, overwrites existing cached stores if ``True``.
            optimize: When ``cache_local=True``, writes daily-rechunked Zarr v3 stores.
            swap: When ``cache_local=True`` and ``optimize=True``, removes raw tier after swap.
            num_workers: Parallel Dask threads for local caching.

        Returns:
            Dictionary mapping group name to lazy ``xr.Dataset``.
        """
        self._validate_groups(groups)
        target_years = [years] if isinstance(years, int) else (years or self.years)
        target_years = self._validate_years(target_years)

        if cache_local:
            self._download_hf_gridded_datasets(
                groups=groups,
                years=target_years,
                force=force,
                optimize=optimize,
                swap=swap,
                num_workers=num_workers,
            )

        gridded_dict: Dict[str, xr.Dataset] = {}

        for group in groups:
            datasets = []
            for year in target_years:
                ds = self._open_gridded_zarr(group, year, lazy=True)
                if ds is not None:
                    datasets.append(ds)

            if datasets:
                if len(datasets) == 1:
                    gridded_dict[group] = datasets[0]
                else:
                    gridded_dict[group] = xr.concat(
                        datasets,
                        dim="time",
                        coords="minimal",
                        data_vars="minimal",
                        compat="override",
                        join="override",
                    )

        return gridded_dict

    VALID_CONSTRAINT_GROUPS = ["chirps", "tamsat"]







def _filter_supported_kwargs(
    callable_obj: Callable[..., Any],
    candidate_kwargs: Dict[str, Any],
    *,
    exclude: Optional[Set[str]] = None,
    include_var_keyword: bool = False,
) -> Dict[str, Any]:
    """Filter keyword arguments to those accepted by callable_obj's signature."""
    excluded = exclude or set()
    filtered = {k: v for k, v in candidate_kwargs.items() if k not in excluded}
    if hasattr(callable_obj, "assert_called"):
        return filtered
    try:
        sig = inspect.signature(callable_obj)
    except (TypeError, ValueError):
        return {}
    if include_var_keyword:
        for param in sig.parameters.values():
            if param.kind == inspect.Parameter.VAR_KEYWORD:
                return filtered
    return {k: v for k, v in filtered.items() if k in sig.parameters}


def _clip_dataframe_to_date_bounds(
    df: pd.DataFrame,
    start_date: Union[str, datetime, date, pd.Timestamp],
    end_date: Union[str, datetime, date, pd.Timestamp],
) -> pd.DataFrame:
    """
    Clip a returned station observation DataFrame strictly to inclusive
    ``[s_dt, e_dt_inclusive]`` tz-naive UTC bounds (`MW-03`, `MW-25`).
    """
    if df is None or df.empty:
        return df
    s_dt, e_dt = parse_date_bounds(start_date, end_date, inclusive_date_only=True)
    if "time" in df.columns:
        t_vals = pd.to_datetime(df["time"], utc=True, errors="coerce").dt.tz_convert("UTC").dt.tz_localize(None)
        mask = (t_vals >= s_dt) & (t_vals <= e_dt)
        return df.loc[mask].copy()
    if isinstance(df.index, pd.DatetimeIndex):
        idx_naive = df.index.tz_convert("UTC").tz_localize(None) if df.index.tz is not None else df.index
        mask = (idx_naive >= s_dt) & (idx_naive <= e_dt)
        return df.loc[mask].copy()
    return df


def extract_stations(
    source: str = "tahmo",
    start_date: Union[str, datetime, date, pd.Timestamp] = "2023-01-01",
    end_date: Union[str, datetime, date, pd.Timestamp] = "2023-01-05",
    bbox: Optional[Union[SpatialBoundingBox, Sequence[float]]] = None,
    variables: Optional[Sequence[str]] = None,
    output_dir: Optional[Union[str, Path]] = None,
    save_parquet: bool = True,
    api_key: Optional[str] = None,
    api_secret: Optional[str] = None,
    show_progress: bool = True,
    resume: bool = True,
    overwrite: bool = False,
    keep_cache: bool = False,
    dry_run: bool = False,
    **kwargs: Any,
) -> Union[pd.DataFrame, Dict[str, Path], ExtractionEstimate]:
    """
    Extract in-situ ground station observations across Africa via ``SourceRegistry`` (`MW-60`).

    Key guarantees:
    - Does not expand explicit ``stations`` requests to ``AFRICA_BBOX`` when ``bbox is None`` (`MW-06`).
    - Clips returned DataFrames strictly to ``[start_date, end_date]`` (`MW-03`, `MW-25`).
    - Supports built-in (``tahmo``, ``ghcn``, ``cds_insitu``) and third-party registered
      station extractors without modifying core dispatchers (`MW-60`).
    """
    explicit_stations = kwargs.get("stations") or kwargs.get("station_ids")
    s_box: Optional[SpatialBoundingBox]
    if bbox is not None:
        s_box = parse_spatial_bbox(bbox)
    elif explicit_stations:
        # Preserve None when explicit station IDs are supplied (`MW-06`)
        s_box = None
    else:
        s_box = AFRICA_BBOX

    raw_src = str(source).lower().strip()
    norm_src = _normalize_source_name(raw_src)
    if not SourceRegistry.has(norm_src) or SourceRegistry.get(norm_src).modality != "station":
        station_sources = SourceRegistry.list_sources(modality="station")
        raise ValueError(
            f"Unsupported station data source: '{source}'. "
            f"Supported station sources are: {station_sources}."
        )

    spec = SourceRegistry.get(norm_src)

    if dry_run:
        return estimate_extraction(
            source=raw_src,
            start_date=start_date,
            end_date=end_date,
            bbox=s_box,
            variables=variables,
            stations=explicit_stations,
        )

    out_dir = Path(output_dir) if output_dir is not None else (resolve_data_root() / "obs")
    out_dir.mkdir(parents=True, exist_ok=True)
    resilience_kwargs: Dict[str, Any] = {
        "show_progress": show_progress,
        "resume": resume,
        "overwrite": overwrite,
        "keep_cache": keep_cache,
    }

    extractor_cls = _resolve_live_extractor_class(norm_src)

    if norm_src == "tahmo":
        max_workers = clamp_max_workers(kwargs.pop("max_workers", None), default=4, source="tahmo")
        init_resilience = _filter_supported_kwargs(extractor_cls.__init__, resilience_kwargs)
        init_kwargs = _filter_supported_kwargs(
            extractor_cls.__init__,
            kwargs,
            exclude={"output_dir", "api_key", "api_secret", "max_workers"},
        )
        extractor = extractor_cls(
            output_dir=out_dir,
            api_key=api_key,
            api_secret=api_secret,
            max_workers=max_workers,
            **init_resilience,
            **init_kwargs,
        )
        extract_resilience = _filter_supported_kwargs(extractor.extract, resilience_kwargs)
        extract_kwargs = _filter_supported_kwargs(
            extractor.extract,
            kwargs,
            exclude={"start_date", "end_date", "bbox", "variables", "save_parquet", "max_workers"},
        )
        res = extractor.extract(
            start_date=start_date,
            end_date=end_date,
            bbox=s_box,
            variables=variables,
            save_parquet=save_parquet,
            max_workers=max_workers,
            **extract_resilience,
            **extract_kwargs,
        )
        if save_parquet:
            return {str(k): Path(v) for k, v in res.items()}
        if isinstance(res, pd.DataFrame):
            return _clip_dataframe_to_date_bounds(res, start_date, end_date)
        if not res:
            return pd.DataFrame()
        dfs = []
        for code, df_st in res.items():
            if isinstance(df_st, pd.DataFrame) and not df_st.empty:
                df_copy = df_st.copy()
                if "station_id" not in df_copy.columns:
                    df_copy["station_id"] = code
                dfs.append(df_copy)
        combined = pd.concat(dfs, axis=0) if dfs else pd.DataFrame()
        return _clip_dataframe_to_date_bounds(combined, start_date, end_date)

    if norm_src == "ghcn":
        res_type = "hourly" if "hour" in raw_src else kwargs.pop("resolution", "daily")
        max_workers = clamp_max_workers(kwargs.pop("max_workers", None), default=4, source="ghcnd")
        init_resilience = _filter_supported_kwargs(extractor_cls.__init__, resilience_kwargs)
        init_workers = _filter_supported_kwargs(extractor_cls.__init__, {"max_workers": max_workers})
        init_kwargs = _filter_supported_kwargs(
            extractor_cls.__init__,
            kwargs,
            exclude={"output_dir", "resolution", "max_workers"},
        )
        extractor = extractor_cls(
            output_dir=out_dir,
            resolution=res_type,
            **init_workers,
            **init_resilience,
            **init_kwargs,
        )
        extract_resilience = _filter_supported_kwargs(extractor.extract, resilience_kwargs)
        extract_kwargs = _filter_supported_kwargs(
            extractor.extract,
            kwargs,
            exclude={"start_date", "end_date", "bbox", "variables", "save_parquet"},
        )
        res = extractor.extract(
            start_date=start_date,
            end_date=end_date,
            bbox=s_box,
            variables=variables,
            save_parquet=save_parquet,
            **extract_resilience,
            **extract_kwargs,
        )
        if save_parquet:
            if isinstance(res, (str, Path)):
                return {f"ghcn_{res_type}": Path(res)}
            if isinstance(res, dict):
                return {str(k): Path(v) for k, v in res.items()}
            return {"ghcn": Path(res)}
        out_df = res if isinstance(res, pd.DataFrame) else pd.read_parquet(res)
        return _clip_dataframe_to_date_bounds(out_df, start_date, end_date)

    if norm_src == "cds_insitu":
        init_resilience = _filter_supported_kwargs(extractor_cls.__init__, resilience_kwargs)
        init_kwargs = _filter_supported_kwargs(
            extractor_cls.__init__,
            kwargs,
            exclude={"output_dir"},
        )
        extractor = extractor_cls(output_dir=out_dir, **init_resilience, **init_kwargs)
        extract_resilience = _filter_supported_kwargs(extractor.extract, resilience_kwargs)
        extract_kwargs = _filter_supported_kwargs(
            extractor.extract,
            kwargs,
            exclude={"start_date", "end_date", "bbox", "variables"},
        )
        paths = extractor.extract(
            start_date=start_date,
            end_date=end_date,
            bbox=s_box if s_box is not None else AFRICA_BBOX,
            variables=variables,
            **extract_resilience,
            **extract_kwargs,
        )
        if save_parquet:
            return {f"cds_insitu_{Path(p).stem}": Path(p) for p in paths}
        dfs = [pd.read_parquet(p) for p in paths if Path(p).exists()]
        combined = pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()
        return _clip_dataframe_to_date_bounds(combined, start_date, end_date)

    # Generic plugin station extractor dispatch (`MW-60`)
    init_candidates = dict(kwargs)
    init_candidates["output_dir"] = out_dir
    if api_key is not None:
        init_candidates["api_key"] = api_key
    if api_secret is not None:
        init_candidates["api_secret"] = api_secret
    init_candidates.update(resilience_kwargs)
    init_kwargs = _filter_supported_kwargs(extractor_cls.__init__, init_candidates, include_var_keyword=True)
    extractor = extractor_cls(**init_kwargs)

    extract_candidates = dict(kwargs)
    extract_candidates.update({
        "start_date": start_date,
        "end_date": end_date,
        "bbox": s_box,
        "variables": variables,
        "save_parquet": save_parquet,
    })
    extract_candidates.update(resilience_kwargs)
    extract_kwargs = _filter_supported_kwargs(extractor.extract, extract_candidates, include_var_keyword=True)
    res = extractor.extract(**extract_kwargs)
    if save_parquet:
        if isinstance(res, dict):
            return {str(k): Path(v) for k, v in res.items()}
        if isinstance(res, (list, tuple)):
            return {f"{spec.name}_{Path(p).stem}": Path(p) for p in res}
        if isinstance(res, (str, Path)):
            return {spec.name: Path(res)}
        return res
    if isinstance(res, pd.DataFrame):
        return _clip_dataframe_to_date_bounds(res, start_date, end_date)
    if isinstance(res, (str, Path)) and Path(res).exists():
        return _clip_dataframe_to_date_bounds(pd.read_parquet(res), start_date, end_date)
    return res


def pull_station_data(
    source: str = "tahmo",
    start_date: Union[str, datetime, date, pd.Timestamp] = "2023-01-01",
    end_date: Union[str, datetime, date, pd.Timestamp] = "2023-01-05",
    bbox: Optional[Union[SpatialBoundingBox, Sequence[float]]] = None,
    variables: Optional[Sequence[str]] = None,
    output_dir: Optional[Union[str, Path]] = None,
    save_parquet: bool = True,
    api_key: Optional[str] = None,
    api_secret: Optional[str] = None,
    **kwargs: Any,
) -> Union[pd.DataFrame, Dict[str, Path], ExtractionEstimate]:
    """
    Deprecated 1-release shim (`DEC-032`, `MW-59`). Use ``extract_stations(...)`` instead.
    Slated for removal in release ``0.4.0``.
    """
    warnings.warn(
        "pull_station_data() is deprecated and will be removed in 0.4.0; "
        "use extract_stations() instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    return extract_stations(
        source=source,
        start_date=start_date,
        end_date=end_date,
        bbox=bbox,
        variables=variables,
        output_dir=output_dir,
        save_parquet=save_parquet,
        api_key=api_key,
        api_secret=api_secret,
        **kwargs,
    )


def extract_gridded(
    source: str = "era5",
    start_date: Union[str, datetime, date, pd.Timestamp] = "2023-01-01",
    end_date: Union[str, datetime, date, pd.Timestamp] = "2023-01-05",
    bbox: Optional[Union[SpatialBoundingBox, Sequence[float]]] = None,
    variables: Optional[Sequence[str]] = None,
    levels: Optional[Sequence[int]] = None,
    output_dir: Optional[Union[str, Path]] = None,
    save_zarr: bool = True,
    use_legacy: Optional[bool] = None,
    use_cds_arco: Optional[bool] = None,
    use_google_arco: Optional[bool] = None,
    data_format: str = "netcdf4",
    use_arco: Optional[bool] = None,
    force_cds: Optional[bool] = None,
    chunk_days: int = 5,
    chunking: Optional[str] = None,
    stream: Optional[str] = None,
    cds_key: Optional[str] = None,
    cds_url: Optional[str] = None,
    cds_arco_url: Optional[str] = None,
    username: Optional[str] = None,
    password: Optional[str] = None,
    show_progress: bool = True,
    resume: bool = True,
    overwrite: bool = False,
    keep_cache: bool = False,
    dry_run: bool = False,
    **kwargs: Any,
) -> Union[xr.Dataset, Path, List[Path], ExtractionEstimate]:
    """
    Extract gridded atmospheric reanalysis, satellite, and numerical model fields via
    ``SourceRegistry`` (`MW-18`, `MW-26`, `MW-38`, `MW-41`, `MW-60`).

    Returns:
        ``xr.Dataset`` if ``save_zarr=False``, ``Path`` (or ``List[Path]`` for multi-year
        stores) if ``save_zarr=True``, or ``ExtractionEstimate`` if ``dry_run=True``.
    """
    s_box: SpatialBoundingBox = AFRICA_BBOX
    if bbox is not None:
        parsed = parse_spatial_bbox(bbox)
        if parsed is not None:
            s_box = parsed

    raw_src = str(source).lower().strip()
    norm_src = _normalize_source_name(raw_src)
    _validate_source_parameters(source=source, variables=variables, stacklevel=2)

    if not SourceRegistry.has(norm_src) or SourceRegistry.get(norm_src).modality not in ("gridded", "point"):
        gridded_sources = SourceRegistry.list_sources(modality="gridded") + SourceRegistry.list_sources(modality="point")
        raise ValueError(
            f"Unsupported gridded source: '{source}'. "
            f"Supported gridded/point sources include: {gridded_sources}."
        )

    spec = SourceRegistry.get(norm_src)

    # Resolve prefer_arco without silently discarding kwargs['prefer_arco'] (`MW-18`)
    prefer_arco = use_arco if use_arco is not None else kwargs.pop("prefer_arco", None)

    if dry_run:
        effective_dry_arco = (
            prefer_arco
            if prefer_arco is not None
            else (use_cds_arco if use_cds_arco is not None else use_google_arco)
        )
        return estimate_extraction(
            source=raw_src,
            start_date=start_date,
            end_date=end_date,
            bbox=s_box,
            variables=variables,
            levels=levels,
            chunk_days=chunk_days,
            use_arco=effective_dry_arco,
        )

    out_dir = Path(output_dir) if output_dir is not None else (resolve_data_root() / "gridded")
    out_dir.mkdir(parents=True, exist_ok=True)
    resilience_kwargs: Dict[str, Any] = {
        "show_progress": show_progress,
        "resume": resume,
        "overwrite": overwrite,
        "keep_cache": keep_cache,
    }

    extractor_cls = _resolve_live_extractor_class(norm_src)

    if norm_src == "era5":
        init_resilience = _filter_supported_kwargs(extractor_cls.__init__, resilience_kwargs)
        init_kwargs = _filter_supported_kwargs(
            extractor_cls.__init__,
            kwargs,
            exclude={
                "output_dir",
                "use_legacy",
                "use_cds_arco",
                "use_google_arco",
                "data_format",
                "prefer_arco",
                "force_cds",
                "cds_key",
                "cds_url",
                "cds_arco_url",
                "chunking",
                "stream",
            },
        )
        extractor = extractor_cls(
            output_dir=out_dir,
            use_legacy=use_legacy,
            use_cds_arco=use_cds_arco,
            use_google_arco=use_google_arco,
            data_format=data_format,
            prefer_arco=prefer_arco,
            force_cds=force_cds,
            cds_key=cds_key,
            cds_url=cds_url,
            cds_arco_url=cds_arco_url,
            chunking=kwargs.get("chunking", chunking),
            stream=kwargs.get("stream", stream),
            **init_resilience,
            **init_kwargs,
        )
        extract_resilience = _filter_supported_kwargs(extractor.extract, resilience_kwargs)
        extract_kwargs = _filter_supported_kwargs(
            extractor.extract,
            kwargs,
            exclude={
                "start_date",
                "end_date",
                "bbox",
                "variables",
                "levels",
                "save_zarr",
                "use_legacy",
                "use_cds_arco",
                "use_google_arco",
                "data_format",
                "force_cds",
                "prefer_arco",
                "chunk_days",
                "chunking",
                "stream",
                "cds_key",
                "cds_url",
                "cds_arco_url",
            },
        )
        res = extractor.extract(
            start_date=start_date,
            end_date=end_date,
            bbox=s_box,
            variables=variables,
            levels=levels,
            save_zarr=save_zarr,
            use_legacy=use_legacy,
            use_cds_arco=use_cds_arco,
            use_google_arco=use_google_arco,
            data_format=data_format,
            force_cds=force_cds,
            prefer_arco=prefer_arco,
            chunk_days=chunk_days,
            chunking=kwargs.get("chunking", chunking),
            stream=kwargs.get("stream", stream),
            cds_key=cds_key,
            cds_url=cds_url,
            cds_arco_url=cds_arco_url,
            **extract_resilience,
            **extract_kwargs,
        )
        if isinstance(res, list):
            return [Path(p) for p in res]
        return Path(res) if isinstance(res, (str, Path)) else res

    if norm_src == "imerg":
        init_resilience = _filter_supported_kwargs(extractor_cls.__init__, resilience_kwargs)
        init_kwargs = _filter_supported_kwargs(
            extractor_cls.__init__,
            kwargs,
            exclude={"output_dir", "username", "password"},
        )
        extractor = extractor_cls(
            output_dir=out_dir,
            username=username,
            password=password,
            **init_resilience,
            **init_kwargs,
        )
        extract_resilience = _filter_supported_kwargs(extractor.extract, resilience_kwargs)
        extract_kwargs = _filter_supported_kwargs(
            extractor.extract,
            kwargs,
            exclude={"start_date", "end_date", "bbox", "variables", "convert_to_zarr", "username", "password"},
        )
        res = extractor.extract(
            start_date=start_date,
            end_date=end_date,
            bbox=s_box,
            variables=variables,
            convert_to_zarr=save_zarr,
            username=username,
            password=password,
            **extract_resilience,
            **extract_kwargs,
        )
        # Check res.ok on IMERGResult (`MW-41`)
        if hasattr(res, "ok") and res.ok is False:
            failed_detail = getattr(res, "failed_months", None) or getattr(res, "errors", None) or "unknown error"
            raise RuntimeError(f"IMERG extraction failed (res.ok=False): {failed_detail}")
        if save_zarr:
            stores = list(getattr(res, "zarr_stores", None) or [])
            if len(stores) > 1:
                return [Path(p) for p in stores]
            if len(stores) == 1:
                return Path(stores[0])
            return Path(res.zarr_dir or out_dir)
        return res.open()

    # Generic registered gridded or point extractor dispatch via SourceRegistry (`MW-60`)
    init_candidates: Dict[str, Any] = dict(kwargs)
    init_candidates["output_dir"] = out_dir
    if "cache_dir" not in init_candidates:
        init_candidates["cache_dir"] = out_dir / "cache"
    init_candidates.update(resilience_kwargs)
    init_kwargs = _filter_supported_kwargs(extractor_cls.__init__, init_candidates, include_var_keyword=True)
    extractor = extractor_cls(**init_kwargs)

    # Third-party gridded extractor returning xr.Dataset or Path directly
    if spec.modality == "gridded":
        extract_candidates: Dict[str, Any] = dict(kwargs)
        extract_candidates.update({
            "start_date": start_date,
            "end_date": end_date,
            "bbox": s_box,
            "variables": variables,
            "levels": levels,
            "save_zarr": save_zarr,
        })
        extract_candidates.update(resilience_kwargs)
        extract_kwargs = _filter_supported_kwargs(extractor.extract, extract_candidates, include_var_keyword=True)
        res = extractor.extract(**extract_kwargs)
        if isinstance(res, list):
            return [Path(p) for p in res]
        return Path(res) if isinstance(res, (str, Path)) else res

    # Point-query auxiliary reanalysis/satellite extractor -> xr.Dataset or yearly Zarr stores
    extract_resilience = _filter_supported_kwargs(extractor.extract, resilience_kwargs)
    extract_kwargs = _filter_supported_kwargs(
        extractor.extract,
        kwargs,
        exclude={"start_date", "end_date", "bbox", "variables", "save_parquet"},
        include_var_keyword=True,
    )

    def _fetch_ds(s_arg: Any, e_arg: Any) -> xr.Dataset:
        call_kw: Dict[str, Any] = {
            "start_date": s_arg,
            "end_date": e_arg,
            "bbox": s_box,
            "variables": variables,
            "save_parquet": False,
        }
        call_kw.update(extract_resilience)
        call_kw.update(extract_kwargs)
        filtered_call = _filter_supported_kwargs(extractor.extract, call_kw, include_var_keyword=True)
        df_or_path = extractor.extract(**filtered_call)
        if isinstance(df_or_path, xr.Dataset):
            return df_or_path
        df_out = df_or_path if isinstance(df_or_path, pd.DataFrame) else pd.read_parquet(df_or_path)
        if isinstance(df_out.columns, pd.MultiIndex):
            df_out = df_out.copy()
            df_out.columns = ["_".join(str(x) for x in c) for c in df_out.columns]
        return df_out.to_xarray()

    if not save_zarr:
        return _fetch_ds(start_date, end_date)

    # Normalize caller timestamps to tz-naive UTC before comparing against Zarr coverage (`MW-26`)
    s_ts, e_ts = parse_date_bounds(start_date, end_date, inclusive_date_only=True)
    created_zarrs: List[Path] = []
    for yr in range(s_ts.year, e_ts.year + 1):
        y_start = max(s_ts, pd.Timestamp(f"{yr}-01-01 00:00:00"))
        y_end = min(e_ts, pd.Timestamp(f"{yr}-12-31 23:59:59.999999"))
        zarr_path = out_dir / f"{yr}.zarr"
        windows_to_fetch: List[Tuple[pd.Timestamp, pd.Timestamp]] = [(y_start, y_end)]
        append_existing = False

        if resume and not overwrite:
            cov = inspect_zarr_coverage(zarr_path)
            if cov is not None:
                ex_min, ex_max, ex_vars, _ = cov
                vars_ok = variables is None or all(str(v) in ex_vars for v in variables)
                if vars_ok:
                    deltas, needs_rebuild = compute_missing_zarr_windows(y_start, y_end, ex_min, ex_max)
                    if not needs_rebuild and not deltas:
                        created_zarrs.append(zarr_path)
                        continue
                    if not needs_rebuild and deltas:
                        windows_to_fetch = list(deltas)
                        append_existing = True

        for w_start, w_end in windows_to_fetch:
            ds_yr = _fetch_ds(w_start, w_end)
            if append_existing and zarr_path.exists():
                append_to_zarr(ds_yr, zarr_path, append_dim="time")
            else:
                atomic_write_zarr(ds_yr, zarr_path, zarr_format=3, consolidated=False)
                append_existing = True
        created_zarrs.append(zarr_path)

    if len(created_zarrs) > 1:
        return created_zarrs
    return created_zarrs[0] if created_zarrs else out_dir / f"{s_ts.year}.zarr"


def pull_gridded_data(
    source: str = "era5",
    start_date: Union[str, datetime, date, pd.Timestamp] = "2023-01-01",
    end_date: Union[str, datetime, date, pd.Timestamp] = "2023-01-05",
    bbox: Optional[Union[SpatialBoundingBox, Sequence[float]]] = None,
    variables: Optional[Sequence[str]] = None,
    levels: Optional[Sequence[int]] = None,
    output_dir: Optional[Union[str, Path]] = None,
    save_zarr: bool = True,
    use_legacy: Optional[bool] = None,
    use_cds_arco: Optional[bool] = None,
    use_google_arco: Optional[bool] = None,
    data_format: str = "netcdf4",
    use_arco: Optional[bool] = None,
    force_cds: Optional[bool] = None,
    chunk_days: int = 5,
    chunking: Optional[str] = None,
    stream: Optional[str] = None,
    cds_key: Optional[str] = None,
    cds_url: Optional[str] = None,
    cds_arco_url: Optional[str] = None,
    username: Optional[str] = None,
    password: Optional[str] = None,
    **kwargs: Any,
) -> Union[xr.Dataset, Path, List[Path], ExtractionEstimate]:
    """
    Deprecated 1-release shim (`DEC-032`, `MW-59`). Use ``extract_gridded(...)`` instead.
    Slated for removal in release ``0.4.0``.
    """
    warnings.warn(
        "pull_gridded_data() is deprecated and will be removed in 0.4.0; "
        "use extract_gridded() instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    return extract_gridded(
        source=source,
        start_date=start_date,
        end_date=end_date,
        bbox=bbox,
        variables=variables,
        levels=levels,
        output_dir=output_dir,
        save_zarr=save_zarr,
        use_legacy=use_legacy,
        use_cds_arco=use_cds_arco,
        use_google_arco=use_google_arco,
        data_format=data_format,
        use_arco=use_arco,
        force_cds=force_cds,
        chunk_days=chunk_days,
        chunking=chunking,
        stream=stream,
        cds_key=cds_key,
        cds_url=cds_url,
        cds_arco_url=cds_arco_url,
        username=username,
        password=password,
        **kwargs,
    )


def pull_weather_data(
    start_date: Union[str, datetime, pd.Timestamp],
    end_date: Union[str, datetime, pd.Timestamp],
    bbox: Optional[Union[SpatialBoundingBox, Sequence[float]]] = None,
    station_source: Optional[Union[str, Sequence[str]]] = None,
    gridded_source: Optional[Union[str, Sequence[str]]] = None,
    station_variables: Optional[Sequence[str]] = None,
    gridded_variables: Optional[Sequence[str]] = None,
    output_dir: Optional[Union[str, Path]] = None,
    concurrent_sources: bool = False,
    **kwargs: Any,
) -> Dict[str, Any]:
    """
    Unified master entrypoint to pull multi-source meteorological observations and
    gridded atmospheric fields across Africa in a single function call.

    Delegates directly to canonical ``extract_stations`` and ``extract_gridded`` (`MW-59`).
    """
    root_p = resolve_data_root(output_dir)
    obs_root = root_p / "obs"
    gridded_root = root_p / "gridded"
    target_bbox = parse_spatial_bbox(bbox) if bbox is not None else AFRICA_BBOX

    save_parquet_val = kwargs.pop("save_parquet", True)
    save_zarr_val = kwargs.pop("save_zarr", True)

    st_sources: List[str] = (
        ([station_source] if isinstance(station_source, str) else list(station_source))
        if station_source is not None
        else []
    )
    gr_sources: List[str] = (
        ([gridded_source] if isinstance(gridded_source, str) else list(gridded_source))
        if gridded_source is not None
        else []
    )
    total_sources = len(st_sources) + len(gr_sources)
    if total_sources == 0:
        raise ValueError("At least one of 'station_source' or 'gridded_source' must be specified.")

    station_results: Dict[str, Any] = {}
    gridded_results: Dict[str, Any] = {}

    if concurrent_sources and total_sources > 1:
        outer_workers, per_source_workers = allocate_worker_budget(
            total_sources,
            kwargs.get("max_workers"),
        )
        task_kwargs = dict(kwargs)
        req_mw = task_kwargs.get("max_workers")
        if req_mw is not None:
            task_kwargs["max_workers"] = min(max(1, int(req_mw)), per_source_workers)
        else:
            task_kwargs["max_workers"] = per_source_workers

        def _run_station(st_src: str) -> Any:
            st_out = obs_root / _normalize_source_name(st_src)
            return extract_stations(
                source=st_src,
                start_date=start_date,
                end_date=end_date,
                bbox=target_bbox,
                variables=station_variables,
                output_dir=st_out,
                save_parquet=save_parquet_val,
                **task_kwargs,
            )

        def _run_gridded(gr_src: str) -> Any:
            gr_out = gridded_root / _normalize_source_name(gr_src)
            return extract_gridded(
                source=gr_src,
                start_date=start_date,
                end_date=end_date,
                bbox=target_bbox,
                variables=gridded_variables,
                output_dir=gr_out,
                save_zarr=save_zarr_val,
                **task_kwargs,
            )

        with concurrent.futures.ThreadPoolExecutor(max_workers=outer_workers) as executor:
            future_map: Dict[concurrent.futures.Future[Any], Tuple[str, str]] = {}
            for st_src in st_sources:
                fut = executor.submit(_run_station, st_src)
                future_map[fut] = ("station", st_src)
            for gr_src in gr_sources:
                fut = executor.submit(_run_gridded, gr_src)
                future_map[fut] = ("gridded", gr_src)

            for fut in concurrent.futures.as_completed(future_map):
                kind, src_name = future_map[fut]
                try:
                    res_val = fut.result()
                except Exception as e:
                    logger.error("Failed pulling %s data from %s: %s", kind, src_name, e)
                    res_val = None
                if kind == "station":
                    station_results[src_name] = res_val
                else:
                    gridded_results[src_name] = res_val
    else:
        for st_src in st_sources:
            st_out = obs_root / _normalize_source_name(st_src)
            try:
                st_data = extract_stations(
                    source=st_src,
                    start_date=start_date,
                    end_date=end_date,
                    bbox=target_bbox,
                    variables=station_variables,
                    output_dir=st_out,
                    save_parquet=save_parquet_val,
                    **kwargs,
                )
                station_results[st_src] = st_data
            except Exception as e:
                logger.error("Failed pulling station data from %s: %s", st_src, e)
                station_results[st_src] = None
            finally:
                gc.collect()

        for gr_src in gr_sources:
            gr_out = gridded_root / _normalize_source_name(gr_src)
            try:
                gr_data = extract_gridded(
                    source=gr_src,
                    start_date=start_date,
                    end_date=end_date,
                    bbox=target_bbox,
                    variables=gridded_variables,
                    output_dir=gr_out,
                    save_zarr=save_zarr_val,
                    **kwargs,
                )
                gridded_results[gr_src] = gr_data
            except Exception as e:
                logger.error("Failed pulling gridded data from %s: %s", gr_src, e)
                gridded_results[gr_src] = None
            finally:
                gc.collect()

    # Instantiate MasharikiWeatherDataset locally
    ds_inst: Optional[MasharikiWeatherDataset] = None
    try:
        active_sources = [s for s, res in station_results.items() if res is not None]
        if not active_sources and station_source:
            active_sources = [station_source] if isinstance(station_source, str) else list(station_source)
        ds_inst = MasharikiWeatherDataset(
            root_dir=str(root_p),
            source_obs=active_sources or ["tahmo"],
            use_hf=False,
        )
    except Exception as e:
        logger.debug("Automatic MasharikiWeatherDataset initialization skipped: %s", e)

    stations_out = (
        station_results
        if (isinstance(station_source, (list, tuple)) or not station_source)
        else station_results.get(station_source, station_results)
    )
    gridded_out = (
        gridded_results
        if (isinstance(gridded_source, (list, tuple)) or not gridded_source)
        else gridded_results.get(gridded_source, gridded_results)
    )

    return {
        "stations": stations_out,
        "gridded": gridded_out,
        "dataset": ds_inst,
    }
