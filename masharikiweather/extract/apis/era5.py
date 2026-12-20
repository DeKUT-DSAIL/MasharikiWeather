"""
ERA5 Atmospheric and Surface Reanalysis Extraction Engine.

Extracts high-resolution atmospheric reanalysis from ECMWF ERA5 with a
multi-backend architecture:
1. Cloud-native Google Cloud ARCO ERA5
   (gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3) via lazy xarray.
2. ECMWF CDS ARCO Zarr stores via obstore HTTPStore + ObjectStore.
3. Copernicus Climate Data Store (CDS API) legacy retrieval with independent
   per-stream adaptive temporal chunking, ZIP archive unpacking, CADS NetCDF4
   schema normalization, and atomic Zarr persistence.

All outputs obey WGS 84 (EPSG:4326) CF-1.8+ conventions, timezone-naive UTC
temporal coordinates, and canonical MasharikiWeather physical units when
``harmonize=True``.
"""

from __future__ import annotations

import calendar
import gc
import inspect
import logging
import os
import shutil
import time
import uuid
import warnings
import zipfile
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence, Set, Tuple, Union

import numpy as np
import pandas as pd
import xarray as xr

from .base import (
    AFRICA_BBOX,
    BaseGriddedExtractor,
    SpatialBoundingBox,
    TemporalRange,
    VariableNotAvailableError,
    enforce_wgs84_crs,
    find_spatial_dimensions,
    parse_date_bounds,
    parse_utc_naive,
    slice_bbox_lon_aware,
)
from .credentials import CredentialsError, CredentialsManager, get_cds_api_key
from .registry import SourceRegistry, register_source
from .resilience import (
    ExtractionEstimate,
    RateLimiter,
    _open_zarr_v3_first,
    append_to_zarr,
    atomic_write_zarr,
    compute_missing_zarr_windows,
    compute_parameter_hash,
    get_process_rss_mb,
    inspect_zarr_coverage,
    make_progress_bar,
    retry_with_backoff,
    unpack_if_zip,
)
from .storage import PathResolver
from .units import convert_dataset_units

logger = logging.getLogger("MasharikiWeather.ERA5")

# Canonical ERA5 URLs across Google Cloud and ECMWF CDS ARCO
DEFAULT_GOOGLE_ARCO_URL = "gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3"
ARCO_ERA5_ZARR_URL = DEFAULT_GOOGLE_ARCO_URL

# ECMWF CDS ARCO Zarr Stores Mapping Matrix
# Exact endpoints per CADL specification for Surface (sfc), Waves (wav), and Pressure Levels (pl)
ECMWF_CDS_ARCO_URLS: Dict[str, Dict[str, str]] = {
    "sfc": {
        "geo": "https://arco.datastores.ecmwf.int/cadl-arco-geo-002/arco/reanalysis_era5_single_levels/sfc/geoChunked.zarr",
        "time": "https://arco.datastores.ecmwf.int/cadl-arco-time-002/arco/reanalysis_era5_single_levels/sfc/timeChunked.zarr",
    },
    "wav": {
        "geo": "https://arco.datastores.ecmwf.int/cadl-arco-geo-003/arco/reanalysis_era5_single_levels/wav/geoChunked.zarr",
        "time": "https://arco.datastores.ecmwf.int/cadl-arco-time-003/arco/reanalysis_era5_single_levels/wav/timeChunked.zarr",
    },
    "pl": {
        "geo": "https://arco.datastores.ecmwf.int/cadl-arco-geo-048/arco/reanalysis_era5_pressure_levels/pl/geoChunked.zarr",
        "time": "https://arco.datastores.ecmwf.int/cadl-arco-time-048/arco/reanalysis_era5_pressure_levels/pl/timeChunked.zarr",
    },
}

DEFAULT_CDS_ARCO_SFC_GEO_URL = ECMWF_CDS_ARCO_URLS["sfc"]["geo"]
DEFAULT_CDS_ARCO_SFC_TIME_URL = ECMWF_CDS_ARCO_URLS["sfc"]["time"]
DEFAULT_CDS_ARCO_WAV_GEO_URL = ECMWF_CDS_ARCO_URLS["wav"]["geo"]
DEFAULT_CDS_ARCO_WAV_TIME_URL = ECMWF_CDS_ARCO_URLS["wav"]["time"]
DEFAULT_CDS_ARCO_PL_GEO_URL = ECMWF_CDS_ARCO_URLS["pl"]["geo"]
DEFAULT_CDS_ARCO_PL_TIME_URL = ECMWF_CDS_ARCO_URLS["pl"]["time"]

DEFAULT_CDS_ARCO_PL_URL = DEFAULT_CDS_ARCO_PL_GEO_URL
DEFAULT_CDS_ARCO_SFC_URL = DEFAULT_CDS_ARCO_SFC_GEO_URL

# Standard ERA5 variables
DEFAULT_SINGLE_LEVEL_FIELDS: List[str] = [
    # Surface Winds and Temperature
    "10m_u_component_of_wind",
    "10m_v_component_of_wind",
    "100m_u_component_of_wind",
    "100m_v_component_of_wind",
    "2m_temperature",
    "2m_dewpoint_temperature",
    # Pressure and Water Column
    "mean_sea_level_pressure",
    "surface_pressure",
    "total_column_water_vapour",
    "total_column_water",
    # Precipitation and Convection
    "total_precipitation",
    "convective_precipitation",
    "large_scale_precipitation",
    "convective_available_potential_energy",
    "convective_inhibition",
    # Radiation and Clouds
    "toa_incident_solar_radiation",
    "surface_solar_radiation_downwards",
    "total_cloud_cover",
    "high_cloud_cover",
    "medium_cloud_cover",
    "low_cloud_cover",
    # Ocean Boundaries
    "sea_surface_temperature",
    "sea_ice_cover",
    # Soil and Land State
    "volumetric_soil_water_layer_1",
    "volumetric_soil_water_layer_2",
    "soil_temperature_level_1",
    "soil_temperature_level_2",
    "snow_depth",
    # Invariant and Surface Static
    "land_sea_mask",
    "soil_type",
    "geopotential",
    "leaf_area_index_high_vegetation",
    "leaf_area_index_low_vegetation",
    # Extended Fluxes
    "potential_evaporation",
    "surface_net_solar_radiation",
    "top_net_thermal_radiation",
    "top_net_solar_radiation",
    "evaporation",
    "snowfall",
    "surface_net_thermal_radiation",
    "surface_thermal_radiation_downwards",
    "surface_sensible_heat_flux",
    "surface_latent_heat_flux",
]

DEFAULT_PRESSURE_LEVEL_FIELDS: List[str] = [
    "geopotential",
    "specific_humidity",
    "temperature",
    "u_component_of_wind",
    "v_component_of_wind",
    "vertical_velocity",
    "relative_humidity",
    "specific_cloud_liquid_water_content",
    "specific_cloud_ice_water_content",
]

DEFAULT_PRESSURE_LEVELS: List[int] = [
    50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 775, 800, 850, 925, 1000
]

DEFAULT_WAVE_FIELDS: List[str] = [
    "significant_height_of_combined_wind_waves_and_swell",
    "mean_wave_direction",
    "mean_wave_period",
]

# ERA5 Single-Level Variables Categorization for GRIB stepType differentiation
ERA5_INSTANTANEOUS_VARIABLES: Set[str] = {
    "10m_u_component_of_wind", "10m_v_component_of_wind",
    "100m_u_component_of_wind", "100m_v_component_of_wind",
    "2m_temperature", "2m_dewpoint_temperature",
    "mean_sea_level_pressure", "surface_pressure",
    "total_column_water_vapour", "total_column_water",
    "total_cloud_cover", "high_cloud_cover", "medium_cloud_cover", "low_cloud_cover",
    "sea_surface_temperature", "sea_ice_cover",
    "volumetric_soil_water_layer_1", "volumetric_soil_water_layer_2",
    "soil_temperature_level_1", "soil_temperature_level_2", "snow_depth",
    "land_sea_mask", "soil_type", "geopotential",
    "leaf_area_index_high_vegetation", "leaf_area_index_low_vegetation",
    "convective_available_potential_energy", "convective_inhibition",
}

ERA5_ACCUMULATED_VARIABLES: Set[str] = {
    "total_precipitation", "convective_precipitation", "large_scale_precipitation",
    "toa_incident_solar_radiation", "surface_solar_radiation_downwards",
    "potential_evaporation", "surface_net_solar_radiation",
    "top_net_thermal_radiation", "top_net_solar_radiation",
    "evaporation", "snowfall", "surface_net_thermal_radiation",
    "surface_thermal_radiation_downwards",
    "surface_sensible_heat_flux", "surface_latent_heat_flux",
}

# Bidirectional Cross-Source Harmonization Registry for ERA5
ERA5_CDS_SHORT_TO_CANONICAL: Dict[str, str] = {
    # Surface state variables
    "2t": "2m_temperature",
    "t2m": "2m_temperature",
    "temp": "2m_temperature",
    "2d": "2m_dewpoint_temperature",
    "d2m": "2m_dewpoint_temperature",
    "dewpoint": "2m_dewpoint_temperature",
    "10u": "10m_u_component_of_wind",
    "u10": "10m_u_component_of_wind",
    "10v": "10m_v_component_of_wind",
    "v10": "10m_v_component_of_wind",
    "100u": "100m_u_component_of_wind",
    "u100": "100m_u_component_of_wind",
    "100v": "100m_v_component_of_wind",
    "v100": "100m_v_component_of_wind",
    "sp": "surface_pressure",
    "msl": "mean_sea_level_pressure",
    "mslp": "mean_sea_level_pressure",
    "tcc": "total_cloud_cover",
    "hcc": "high_cloud_cover",
    "mcc": "medium_cloud_cover",
    "lcc": "low_cloud_cover",
    "tcwv": "total_column_water_vapour",
    "cape": "convective_available_potential_energy",
    "cin": "convective_inhibition",
    "sst": "sea_surface_temperature",
    "siconc": "sea_ice_cover",
    "swvl1": "volumetric_soil_water_layer_1",
    "swvl2": "volumetric_soil_water_layer_2",
    "stl1": "soil_temperature_level_1",
    "stl2": "soil_temperature_level_2",
    "sde": "snow_depth",
    "lsm": "land_sea_mask",
    "slt": "soil_type",
    "z": "geopotential",
    "lai_hv": "leaf_area_index_high_vegetation",
    "lai_lv": "leaf_area_index_low_vegetation",
    "blh": "boundary_layer_height",
    "cbh": "cloud_base_height",
    "fdir": "total_sky_direct_solar_radiation_at_surface",
    "fg10": "10m_wind_gust_since_previous_post_processing",
    "10fg": "10m_wind_gust_since_previous_post_processing",
    "skt": "skin_temperature",
    # Accumulated / Flux variables
    "tp": "total_precipitation",
    "precip": "total_precipitation",
    "precipitation": "total_precipitation",
    "prcp": "total_precipitation",
    "cp": "convective_precipitation",
    "lsp": "large_scale_precipitation",
    "ssrd": "surface_solar_radiation_downwards",
    "tisr": "toa_incident_solar_radiation",
    "strd": "surface_thermal_radiation_downwards",
    "sshf": "surface_sensible_heat_flux",
    "slhf": "surface_latent_heat_flux",
    "pev": "potential_evaporation",
    "ssr": "surface_net_solar_radiation",
    "ttr": "top_net_thermal_radiation",
    "tsr": "top_net_solar_radiation",
    "e": "evaporation",
    "sf": "snowfall",
    "str": "surface_net_thermal_radiation",
    # Pressure level variables
    "q": "specific_humidity",
    "t": "temperature",
    "u": "u_component_of_wind",
    "v": "v_component_of_wind",
    "w": "vertical_velocity",
    "r": "relative_humidity",
    "rh": "relative_humidity",
    "clwc": "specific_cloud_liquid_water_content",
    "ciwc": "specific_cloud_ice_water_content",
    # Wave variables
    "swh": "significant_height_of_combined_wind_waves_and_swell",
    "mwd": "mean_wave_direction",
    "mwp": "mean_wave_period",
}

# Canonical descriptive name to standard CDS short code
ERA5_CANONICAL_TO_CDS_SHORT: Dict[str, str] = {
    "2m_temperature": "2t",
    "2m_dewpoint_temperature": "2d",
    "10m_u_component_of_wind": "10u",
    "10m_v_component_of_wind": "10v",
    "100m_u_component_of_wind": "100u",
    "100m_v_component_of_wind": "100v",
    "total_precipitation": "tp",
    "convective_precipitation": "cp",
    "large_scale_precipitation": "lsp",
    "surface_pressure": "sp",
    "mean_sea_level_pressure": "msl",
    "surface_solar_radiation_downwards": "ssrd",
    "toa_incident_solar_radiation": "tisr",
    "total_cloud_cover": "tcc",
    "high_cloud_cover": "hcc",
    "medium_cloud_cover": "mcc",
    "low_cloud_cover": "lcc",
    "total_column_water_vapour": "tcwv",
    "convective_available_potential_energy": "cape",
    "convective_inhibition": "cin",
    "surface_thermal_radiation_downwards": "strd",
    "surface_sensible_heat_flux": "sshf",
    "surface_latent_heat_flux": "slhf",
    "sea_surface_temperature": "sst",
    "boundary_layer_height": "blh",
    "cloud_base_height": "cbh",
    "total_sky_direct_solar_radiation_at_surface": "fdir",
    "10m_wind_gust_since_previous_post_processing": "fg10",
    "skin_temperature": "skt",
    "sea_ice_cover": "siconc",
    "volumetric_soil_water_layer_1": "swvl1",
    "volumetric_soil_water_layer_2": "swvl2",
    "soil_temperature_level_1": "stl1",
    "soil_temperature_level_2": "stl2",
    "snow_depth": "sde",
    "land_sea_mask": "lsm",
    "soil_type": "slt",
    "geopotential": "z",
    "leaf_area_index_high_vegetation": "lai_hv",
    "leaf_area_index_low_vegetation": "lai_lv",
    "potential_evaporation": "pev",
    "surface_net_solar_radiation": "ssr",
    "top_net_thermal_radiation": "ttr",
    "top_net_solar_radiation": "tsr",
    "evaporation": "e",
    "snowfall": "sf",
    "surface_net_thermal_radiation": "str",
    "specific_humidity": "q",
    "temperature": "t",
    "pressure_level_temperature": "t",
    "u_component_of_wind": "u",
    "v_component_of_wind": "v",
    "vertical_velocity": "w",
    "relative_humidity": "r",
    "specific_cloud_liquid_water_content": "clwc",
    "specific_cloud_ice_water_content": "ciwc",
    # Wave variables
    "significant_height_of_combined_wind_waves_and_swell": "swh",
    "mean_wave_direction": "mwd",
    "mean_wave_period": "mwp",
}

# Fallback native ECMWF/CDS physical units applied when DataArray.attrs['units'] is missing
_ERA5_DEFAULT_RAW_UNITS: Dict[str, str] = {
    "2m_temperature": "K",
    "2m_dewpoint_temperature": "K",
    "skin_temperature": "K",
    "sea_surface_temperature": "K",
    "temperature": "K",
    "pressure_level_temperature": "K",
    "soil_temperature": "K",
    "soil_temperature_level_1": "K",
    "soil_temperature_level_2": "K",
    "total_precipitation": "m",
    "convective_precipitation": "m",
    "large_scale_precipitation": "m",
    "evaporation": "m",
    "potential_evaporation": "m",
    "snowfall": "m",
    "snow_depth": "m",
    "surface_pressure": "Pa",
    "mean_sea_level_pressure": "Pa",
}

_WAVE_VAR_IDENTIFIERS: Set[str] = {
    "swh",
    "mwd",
    "mwp",
    "significant_height_of_combined_wind_waves_and_swell",
    "mean_wave_direction",
    "mean_wave_period",
}

_PL_ONLY_VAR_IDENTIFIERS: Set[str] = (
    set(DEFAULT_PRESSURE_LEVEL_FIELDS)
    | {"q", "r", "rh", "t", "u", "v", "w", "clwc", "ciwc", "pressure_level_temperature"}
) - {"geopotential", "z"}

def _build_era5_supported_variables() -> Set[str]:
    """Build complete ERA5 supported variable and alias set from SourceRegistry."""
    supported: Set[str] = (
        set(DEFAULT_SINGLE_LEVEL_FIELDS)
        | set(DEFAULT_PRESSURE_LEVEL_FIELDS)
        | set(DEFAULT_WAVE_FIELDS)
        | set(ERA5_CDS_SHORT_TO_CANONICAL.keys())
        | set(ERA5_CDS_SHORT_TO_CANONICAL.values())
        | {
            "wind_speed_of_gust",
            "soil_moisture",
            "soil_temperature",
            "pressure_level_temperature",
            "sea_ice_area_fraction",
            "ci",
        }
    )
    if SourceRegistry.has("era5"):
        spec = SourceRegistry.get("era5")
        for key, var_spec in spec.variables.items():
            for token in (key, var_spec.canonical_name, *var_spec.aliases):
                cleaned = str(token).strip()
                if cleaned:
                    supported.add(cleaned)
                    supported.add(cleaned.lower())
    return supported


_ERA5_SUPPORTED_VARIABLES: Set[str] = _build_era5_supported_variables()


_REGISTRY_CANON_TO_ERA5: Dict[str, str] = {
    "pressure_level_temperature": "temperature",
    "soil_moisture": "volumetric_soil_water_layer_1",
    "soil_temperature": "soil_temperature_level_1",
    "wind_speed_of_gust": "10m_wind_gust_since_previous_post_processing",
}


_ERA5_NATIVE_CANONICAL_FIELDS: Set[str] = (
    set(DEFAULT_SINGLE_LEVEL_FIELDS)
    | set(DEFAULT_PRESSURE_LEVEL_FIELDS)
    | set(DEFAULT_WAVE_FIELDS)
)


def canonicalize_era5_variable(var: str) -> str:
    """
    Map an ERA5 variable identifier (short code or alias) to canonical ERA5 name.

    Parameters
    ----------
    var : str
        Variable identifier (e.g., ``'2t'``, ``'tp'``, ``'precip'``, ``'2m_temperature'``).

    Returns
    -------
    str
        Canonical ERA5 variable name.
    """
    cleaned = str(var).strip()
    if cleaned in ERA5_CDS_SHORT_TO_CANONICAL:
        return ERA5_CDS_SHORT_TO_CANONICAL[cleaned]
    low = cleaned.lower()
    if low in ERA5_CDS_SHORT_TO_CANONICAL:
        return ERA5_CDS_SHORT_TO_CANONICAL[low]
    if low in _ERA5_NATIVE_CANONICAL_FIELDS:
        return low
    if low in _REGISTRY_CANON_TO_ERA5:
        return _REGISTRY_CANON_TO_ERA5[low]
    if SourceRegistry.has("era5"):
        try:
            resolved_spec = SourceRegistry.resolve_variable("era5", cleaned)
        except Exception:
            resolved_spec = None
        if resolved_spec is not None:
            canon_name = resolved_spec.canonical_name
            return _REGISTRY_CANON_TO_ERA5.get(canon_name, canon_name)
    return cleaned


def era5_canonical_to_short(var: str) -> str:
    """
    Map a canonical descriptive variable name to its standard CDS short code.

    Parameters
    ----------
    var : str
        Canonical descriptive name (e.g., ``'2m_temperature'``, ``'total_precipitation'``).

    Returns
    -------
    str
        Standard CDS short code (e.g., ``'2t'``, ``'tp'``).
    """
    canon = canonicalize_era5_variable(var)
    return ERA5_CANONICAL_TO_CDS_SHORT.get(canon, ERA5_CANONICAL_TO_CDS_SHORT.get(var, var))


def get_era5_variable_candidates(var: str) -> List[str]:
    """
    Generate all possible identifier aliases for an ERA5 variable across canonical,
    legacy GRIB short codes, and CADL ARCO Zarr variable names.

    Mathematical docstring:
        Candidates(V) = {V, canonical(V)} U {k | ERA5_CDS_SHORT_TO_CANONICAL[k] == canonical(V)}
                        U {ERA5_CANONICAL_TO_CDS_SHORT[V]}

    Parameters
    ----------
    var : str
        Variable identifier (e.g., ``'2m_temperature'``, ``'2t'``, ``'t2m'``, ``'tp'``).

    Returns
    -------
    List[str]
        Ordered, deduplicated list of candidate variable identifiers.
    """
    canon = canonicalize_era5_variable(var)
    candidates: List[str] = [var, canon]
    for k, v in ERA5_CDS_SHORT_TO_CANONICAL.items():
        if v == canon:
            candidates.append(k)
    if var in ERA5_CANONICAL_TO_CDS_SHORT:
        candidates.append(ERA5_CANONICAL_TO_CDS_SHORT[var])
    if canon in ERA5_CANONICAL_TO_CDS_SHORT:
        candidates.append(ERA5_CANONICAL_TO_CDS_SHORT[canon])
    if canon == "temperature":
        candidates.append("pressure_level_temperature")
    elif canon == "volumetric_soil_water_layer_1":
        candidates.append("soil_moisture")
    elif canon == "soil_temperature_level_1":
        candidates.append("soil_temperature")
    elif canon == "10m_wind_gust_since_previous_post_processing":
        candidates.append("wind_speed_of_gust")
    return list(dict.fromkeys(candidates))


def harmonize_era5_dataset(
    ds: xr.Dataset,
    to_canonical: bool = True,
    *,
    convert_units: bool = True,
) -> xr.Dataset:
    """
    Bidirectionally harmonize variable names and physical units in an ERA5 ``xarray.Dataset``.

    When ``to_canonical=True`` and ``convert_units=True``, converts native ERA5
    physical units to MasharikiWeather canonical units via ``units.convert_dataset_units``
    (e.g., ``K -> degC`` for temperatures and ``m -> mm`` for precipitation depth).

    Mathematical docstring:
    Input ds: Dataset of shape ``(..., N_lat, N_lon)`` with raw ERA5 names/units.
    Output ds: Dataset of identical shape with canonical variable names and
               affine-transformed units ``y = a * x + b``.

    Parameters
    ----------
    ds : xr.Dataset
        Input dataset with either CDS short codes or canonical variable names.
    to_canonical : bool, default True
        If True, translates CDS short codes to canonical descriptive names.
        If False, translates canonical descriptive names back to CDS short codes.
    convert_units : bool, default True
        If True and ``to_canonical=True``, converts physical units (e.g., ``K -> degC``,
        ``m -> mm``) to canonical MasharikiWeather units.

    Returns
    -------
    xr.Dataset
        Dataset with harmonized variable names and (when enabled) canonical units.
    """
    mapping = ERA5_CDS_SHORT_TO_CANONICAL if to_canonical else ERA5_CANONICAL_TO_CDS_SHORT
    rename_map = {k: v for k, v in mapping.items() if k in ds.data_vars and k != v}
    out = ds.rename(rename_map) if rename_map else ds

    if to_canonical and convert_units and len(out.data_vars) > 0:
        fallback_units: Dict[str, str] = {}
        for var_name in out.data_vars:
            v_str = str(var_name)
            existing_unit = out[var_name].attrs.get("units")
            if existing_unit is not None and str(existing_unit).strip():
                continue
            if v_str in _ERA5_DEFAULT_RAW_UNITS:
                fallback_units[v_str] = _ERA5_DEFAULT_RAW_UNITS[v_str]
            else:
                canon_v = canonicalize_era5_variable(v_str)
                if canon_v in _ERA5_DEFAULT_RAW_UNITS:
                    fallback_units[v_str] = _ERA5_DEFAULT_RAW_UNITS[canon_v]
        out = convert_dataset_units(out, unit_map=fallback_units)

    return out


def _infer_chunking(
    bbox: Optional[SpatialBoundingBox] = None,
    start_date: Optional[Union[str, datetime, date, pd.Timestamp]] = None,
    end_date: Optional[Union[str, datetime, date, pd.Timestamp]] = None,
) -> str:
    """
    Infer optimal ECMWF CDS ARCO chunking (``'geo'`` or ``'time'``) from query geometry.

    Cost model:
    - Point or small spatial domains (``area_deg2 <= 25.0``) -> ``'geo'`` (time-series optimized).
    - Wide / continental spatial domains (``area_deg2 > 100.0``) over short or medium
      spans (``<= 366`` days) -> ``'time'`` (``timeChunked.zarr``, avoiding multi-decade
      spatial tile read amplification).
    - Wide spatial domains exceeding 366 days -> ``'geo'``; intermediate domains
      (``25.0 < area_deg2 <= 100.0``) use ``'time'`` for single snapshots (``<= 1h``)
      and ``'geo'`` otherwise.

    Mathematical docstring:
    Input: ``bbox`` spanning ``area_deg2 = dLat * dLon`` and ``[start_date, end_date]``
           spanning ``duration_days``.
    Output: ``'geo'`` or ``'time'``.
    """
    if bbox is not None:
        delta_lat = abs(float(bbox.lat_max) - float(bbox.lat_min))
        delta_lon = abs(float(bbox.lon_max) - float(bbox.lon_min))
        area_deg2 = delta_lat * delta_lon
    else:
        area_deg2 = 73.0 * 75.0

    if start_date is not None and end_date is not None:
        s_ts, e_ts = parse_date_bounds(start_date, end_date, inclusive_date_only=True, hourly_end=True)
        duration_seconds = max(0.0, (e_ts - s_ts).total_seconds())
        duration_days = duration_seconds / 86400.0
    elif start_date is not None:
        duration_seconds = 0.0
        duration_days = 0.0
    else:
        duration_seconds = 86400.0 * 5.0
        duration_days = 5.0

    if area_deg2 <= 25.0:
        return "geo"
    if area_deg2 > 100.0:
        return "time" if duration_days <= 366.0 else "geo"
    if duration_seconds <= 3600.0:
        return "time"
    return "geo"


def resolve_cds_arco_url(
    stream: Optional[str] = None,
    variables: Optional[Sequence[str]] = None,
    levels: Optional[Sequence[int]] = None,
    bbox: Optional[SpatialBoundingBox] = None,
    start_date: Optional[Union[str, datetime, date, pd.Timestamp]] = None,
    end_date: Optional[Union[str, datetime, date, pd.Timestamp]] = None,
    chunking: Optional[str] = None,
) -> Tuple[str, str, str]:
    """
    Resolve ECMWF CDS ARCO Zarr URL using the query-aware routing matrix.

    Disambiguates ``geopotential`` / ``z`` by routing to ``'sfc'`` unless explicit
    ``levels`` are requested.

    Mathematical docstring:
        Input: stream, variables, levels, bbox, (start_date, end_date), chunking override.
        Output: Tuple[target_url: str, stream_type: str, chunking_scheme: str]
        where:
            stream_type in ('sfc', 'wav', 'pl')
            chunking_scheme in ('geo', 'time')
    """
    has_explicit_levels = levels is not None and len(levels) > 0

    chosen_stream = "sfc"
    if stream is not None:
        s_norm = stream.lower().strip()
        if s_norm in ("sfc", "surface", "single", "single_levels"):
            chosen_stream = "sfc"
        elif s_norm in ("wav", "wave", "waves"):
            chosen_stream = "wav"
        elif s_norm in ("pl", "pressure", "pressure_levels"):
            chosen_stream = "pl"
        else:
            raise ValueError(f"Unknown stream '{stream}'. Must be 'sfc', 'wav', or 'pl'.")
    else:
        if has_explicit_levels:
            chosen_stream = "pl"
        elif (
            variables is not None
            and variables != "all"
            and not (isinstance(variables, (list, tuple)) and "all" in variables)
        ):
            all_req: Set[str] = set()
            for v in variables:
                all_req.update(get_era5_variable_candidates(v))

            has_wave = bool(all_req & _WAVE_VAR_IDENTIFIERS)
            has_pl = bool(all_req & _PL_ONLY_VAR_IDENTIFIERS)

            if has_pl:
                chosen_stream = "pl"
            elif has_wave:
                chosen_stream = "wav"
            else:
                chosen_stream = "sfc"

    if chunking is not None:
        c_norm = chunking.lower().strip()
        if c_norm in ("geo", "geo_chunked", "geochunked", "location"):
            chosen_chunking = "geo"
        elif c_norm in ("time", "time_chunked", "timechunked", "snapshot"):
            chosen_chunking = "time"
        elif c_norm in ("auto", "default"):
            chosen_chunking = _infer_chunking(bbox=bbox, start_date=start_date, end_date=end_date)
        else:
            raise ValueError(f"Unknown chunking '{chunking}'. Must be 'geo', 'time', or 'auto'.")
    else:
        chosen_chunking = _infer_chunking(bbox=bbox, start_date=start_date, end_date=end_date)

    target_url = ECMWF_CDS_ARCO_URLS[chosen_stream][chosen_chunking]
    return target_url, chosen_stream, chosen_chunking


def check_grib_dependencies() -> bool:
    """
    Verify ecCodes and cfgrib availability without directing users to Conda.

    Returns
    -------
    bool
        True if ecCodes and cfgrib are available, False otherwise.
    """
    try:
        import cfgrib  # noqa: F401
        import eccodes  # noqa: F401
        return True
    except (ImportError, RuntimeError) as err:
        logger.warning(
            "ecCodes / cfgrib C-bindings are not available in the current environment: %s. "
            "GRIB-based ERA5 CDS decoding will not function. "
            "Please build and run your environment using docs/Dockerfile "
            "(docker build -f docs/Dockerfile -t masharikiweather .), which includes precompiled ecCodes C-libraries.",
            err,
        )
        return False


class CopernicusCDSError(Exception):
    """Raised when Copernicus CDS API encounters request limits or failures."""
    pass


class _CDSCostLimitError(CopernicusCDSError):
    """Deterministic CDS cost/size limit error that must not sleep on retry."""

    status_code: int = 413


def _is_size_or_timeout_msg(msg_lower: str) -> bool:
    """Return True if an exception message indicates a CDS size, cost-limit, or timeout error."""
    return any(
        term in msg_lower
        for term in (
            "request is too large",
            "request size too large",
            "too large",
            "cost limit",
            "limit exceeded",
            "limit",
            "timeout",
            "timed out",
            "time out",
            "gateway",
            "504",
            "408",
            "quota",
            "exceeded",
        )
    )


def _is_deterministic_cost_limit_msg(msg_lower: str) -> bool:
    """Return True for deterministic CDS size/cost-limit errors (not transient HTTP 504/timeouts)."""
    return any(
        term in msg_lower
        for term in (
            "request is too large",
            "request size too large",
            "cost limit",
            "too large",
            "limit exceeded",
        )
    )


def generate_n_days_dict(
    start_date: Union[str, datetime, date, pd.Timestamp],
    end_date: Union[str, datetime, date, pd.Timestamp],
    n_days: int = 5,
) -> Dict[int, Dict[Tuple[str, str], List[str]]]:
    """
    Partition a temporal window into n-day chunks per year and month.
    Accurately handles month-start/end, year-start/end, and leap years (Feb 28 vs Feb 29).

    Parameters
    ----------
    start_date : Union[str, datetime, date, pd.Timestamp]
        Start of period.
    end_date : Union[str, datetime, date, pd.Timestamp]
        End of period.
    n_days : int, default 5
        Number of days per API query chunk to satisfy Copernicus request quotas.

    Returns
    -------
    Dict[int, Dict[Tuple[str, str], List[str]]]
        Dictionary mapping ``year -> {(week_start_str, week_end_str): [zero-padded day strings]}``.
    """
    start, end = parse_date_bounds(start_date, end_date, inclusive_date_only=True, hourly_end=True)
    current = start.floor("D")
    end_floor = end.floor("D")
    week_dict: Dict[int, Dict[Tuple[str, str], List[str]]] = {}

    while current <= end_floor:
        year = current.year
        month = current.month
        last_day_of_month = calendar.monthrange(year, month)[1]
        month_end = pd.Timestamp(datetime(year, month, last_day_of_month))

        chunk_end = min(current + timedelta(days=n_days - 1), month_end, end_floor)

        week_start_str = current.strftime("%d_%m")
        week_end_str = chunk_end.strftime("%d_%m")

        num_days = (chunk_end - current).days + 1
        days = [(current + timedelta(days=i)).day for i in range(num_days)]
        days_str = [str(d).zfill(2) for d in days]

        if year not in week_dict:
            week_dict[year] = {}

        week_dict[year][(week_start_str, week_end_str)] = days_str
        current = chunk_end + timedelta(days=1)

    return week_dict


def _open_dataset_lazy(path: str, engine: Optional[str] = None, **kwargs: Any) -> xr.Dataset:
    """Open an xarray Dataset with ``chunks={}`` lazy backing when dask is available."""
    open_kwargs = dict(kwargs)
    open_kwargs.setdefault("chunks", {})
    try:
        return xr.open_dataset(path, engine=engine, **open_kwargs) if engine else xr.open_dataset(path, **open_kwargs)
    except (ImportError, ValueError) as exc:
        if "dask" in str(exc).lower() and "chunks" not in kwargs:
            open_kwargs.pop("chunks", None)
            return xr.open_dataset(path, engine=engine, **open_kwargs) if engine else xr.open_dataset(path, **open_kwargs)
        raise


def _open_zarr_lazy(target: Any, **kwargs: Any) -> xr.Dataset:
    """Open a Zarr store with ``chunks={}`` lazy backing when dask is available."""
    open_kwargs = dict(kwargs)
    open_kwargs.setdefault("chunks", {})
    try:
        return xr.open_zarr(target, **open_kwargs)
    except (ImportError, ValueError) as exc:
        if "dask" in str(exc).lower() and "chunks" not in kwargs:
            open_kwargs.pop("chunks", None)
            return xr.open_zarr(target, **open_kwargs)
        raise


def _build_checkpoint_windows(
    start_ts: Union[str, datetime, date, pd.Timestamp],
    end_ts: Union[str, datetime, date, pd.Timestamp],
    checkpoint_days: int,
) -> List[Tuple[pd.Timestamp, pd.Timestamp]]:
    """
    Partition an hourly temporal interval ``[start_ts, end_ts]`` into consecutive,
    non-overlapping checkpoint windows aligned to whole days (multiples of 24 hours).

    Snaps boundaries to integer UTC hours (``start_hour = ceil(start_ts, 1h)`` and
    ``end_hour = floor(end_ts, 1h)``) so sub-hour timestamps never drop integer
    UTC hours straddling checkpoint boundaries.

    Mathematical docstring:
        Input: tz-naive UTC timestamps ``start_ts <= end_ts`` and integer
            ``checkpoint_days >= 1``.
        Output: ``List[Tuple[pd.Timestamp, pd.Timestamp]]`` of length ``K >= 1``
            where every non-final window spans exactly ``24 * checkpoint_days``
            integer hourly steps (``t_end_k = t_start_k + checkpoint_days * 24h - 1h``),
            ``t_start_{k+1} = t_end_k + 1h``, and ``t_end_K = floor(end_ts, 1h)``
            (or ``[(start_ts, end_ts)]`` when no integer UTC hour lies in
            ``[start_ts, end_ts]``).
    """
    if isinstance(checkpoint_days, bool) or not isinstance(checkpoint_days, int) or checkpoint_days <= 0:
        raise ValueError(f"checkpoint_days must be a positive integer, got {checkpoint_days!r}")

    s_ts = parse_utc_naive(start_ts)
    e_ts = parse_utc_naive(end_ts)
    if s_ts > e_ts:
        raise ValueError(f"start_ts ({s_ts}) cannot exceed end_ts ({e_ts})")

    cursor = s_ts.ceil("h")
    end_bound = e_ts.floor("h")
    if cursor > end_bound:
        return [(s_ts, e_ts)]

    step = pd.Timedelta(days=checkpoint_days)
    one_hour = pd.Timedelta(hours=1)
    windows: List[Tuple[pd.Timestamp, pd.Timestamp]] = []
    while cursor <= end_bound:
        candidate_end = cursor + step - one_hour
        w_end = min(end_bound, candidate_end)
        windows.append((cursor, w_end))
        if w_end >= end_bound:
            break
        cursor = w_end + one_hour
    return windows


def _coalesce_expver(ds: xr.Dataset) -> xr.Dataset:
    """
    Coalesce CADS ``expver`` dimension (preferring ERA5 consolidated ``1`` / ``'0001'``
    over ERA5T near-real-time ``5`` / ``'0005'``) and drop ``expver``.

    Mathematical docstring:
    Input ds: Dataset of shape ``(..., [expver], ...)``.
    Output ds: Dataset with ``expver`` coalesced along non-null values and removed.
    """
    if "expver" not in ds.dims:
        if "expver" in ds.variables:
            return ds.drop_vars("expver", errors="ignore")
        return ds

    raw_vals = list(ds["expver"].values)
    if len(raw_vals) <= 1:
        out = ds.isel(expver=0, drop=True) if len(raw_vals) == 1 else ds
        return out.drop_vars("expver", errors="ignore")

    def _expver_priority(val: Any) -> Tuple[int, str]:
        s = str(val).strip()
        if s in ("1", "0001"):
            return (0, s)
        if s in ("5", "0005"):
            return (1, s)
        return (2, s)

    ordered = sorted(raw_vals, key=_expver_priority)
    saved_attrs = {str(v): dict(ds[v].attrs) for v in ds.data_vars}
    coalesced = ds.sel(expver=ordered[0])
    if "expver" in coalesced.coords or "expver" in coalesced.variables:
        coalesced = coalesced.drop_vars("expver", errors="ignore")

    for ev in ordered[1:]:
        nxt = ds.sel(expver=ev).drop_vars("expver", errors="ignore")
        coalesced = coalesced.combine_first(nxt)

    for v_name, attrs in saved_attrs.items():
        if v_name in coalesced.data_vars and attrs:
            coalesced[v_name].attrs.update(attrs)

    return coalesced.drop_vars("expver", errors="ignore")


def _normalize_era5_coords_and_time(ds: xr.Dataset) -> xr.Dataset:
    """
    Standardize CADS/ECMWF coordinate names, coalesce ``expver``, normalize
    ``time`` to tz-naive UTC, sort monotonically, and deduplicate timestamps.
    """
    out = _coalesce_expver(ds)

    # Drop conflicting scalar 'time' before renaming 'valid_time' -> 'time'
    if "valid_time" in out.dims or ("valid_time" in out.coords and "time" not in out.dims):
        if "time" in out.variables and "time" not in out.dims:
            out = out.drop_vars("time", errors="ignore")
        if "time" in out.dims:
            if "valid_time" not in out.dims:
                out = out.drop_vars("valid_time", errors="ignore")
        elif "valid_time" in out.dims or "valid_time" in out.coords:
            out = out.rename({"valid_time": "time"})

    # Rename pressure level dimensions
    for pl_name in ("pressure_level", "pressureLevel"):
        if pl_name in out.dims or pl_name in out.coords:
            if "level" in out.variables and "level" not in out.dims:
                out = out.drop_vars("level", errors="ignore")
            if pl_name != "level" and "level" not in out.dims:
                out = out.rename({pl_name: "level"})

    # Standardize spatial coordinate names to 'lat' and 'lon'
    rename_map: Dict[str, str] = {}
    if "latitude" in out.dims or ("latitude" in out.coords and "lat" not in out.dims):
        if "lat" in out.variables and "lat" not in out.dims:
            out = out.drop_vars("lat", errors="ignore")
        if "lat" not in out.dims:
            rename_map["latitude"] = "lat"
    if "longitude" in out.dims or ("longitude" in out.coords and "lon" not in out.dims):
        if "lon" in out.variables and "lon" not in out.dims:
            out = out.drop_vars("lon", errors="ignore")
        if "lon" not in out.dims:
            rename_map["longitude"] = "lon"
    if rename_map:
        out = out.rename(rename_map)

    # Drop redundant non-dimension scalar variables
    drop_candidates = ["surface", "number", "step", "valid_time", "expver"]
    actual_drops = [v for v in drop_candidates if v in out.variables and v not in out.dims]
    if actual_drops:
        out = out.drop_vars(actual_drops, errors="ignore")

    # Normalize time to tz-naive UTC, sort ascending, and deduplicate
    if "time" in out.dims and out.sizes.get("time", 0) > 0 and "time" in out.coords:
        raw_t = out["time"].values
        parsed_t = pd.to_datetime(raw_t, utc=True)
        naive_t = pd.DatetimeIndex(parsed_t).tz_localize(None).to_numpy()
        if not np.array_equal(raw_t, naive_t):
            out = out.assign_coords(time=naive_t)
        if out.sizes["time"] > 1:
            out = out.sortby("time")
            t_vals = out["time"].values
            _, unique_idx = np.unique(t_vals, return_index=True)
            if len(unique_idx) < len(t_vals):
                out = out.isel(time=np.sort(unique_idx))

    return out


def flatten_accum_ds(ds: xr.Dataset) -> xr.Dataset:
    """
    Flatten accumulated fields along ``valid_time`` coordinate, dropping step/number dimensions.

    Mathematical docstring:
        Input tensor shape: ``(T_ref, Step, Lat, Lon)`` or ``(T_ref, Lat, Lon)``
        Output tensor shape: ``(T_valid, Lat, Lon)``
        where ``valid_time = time + step`` and ``T_valid`` are unique valid times.
    """
    if "step" in ds.dims:
        if "valid_time" not in ds.coords and "time" in ds.coords:
            ds = ds.assign_coords(valid_time=ds.time + ds.step)
        stacked = ds.stack(stack_time=("time", "step"))
        if "valid_time" in stacked.coords:
            stacked = stacked.assign_coords(valid_time=stacked["valid_time"])
            ds_flat = stacked.swap_dims({"stack_time": "valid_time"})
            ds_flat = ds_flat.drop_vars(["time", "step", "number", "stack_time"], errors="ignore")
            ds_flat = ds_flat.sortby("valid_time")
            _, unique_idx = np.unique(ds_flat["valid_time"], return_index=True)
            ds_flat = ds_flat.isel(valid_time=np.sort(unique_idx))
            return ds_flat
    return ds


def resample_era5(
    ds: xr.Dataset,
    freq: str,
) -> xr.Dataset:
    """
    Resample an ERA5 Dataset to a coarser temporal cadence (e.g., ``'3h'``, ``'6h'``, ``'1D'``).

    Conserves physical fluxes/accumulations via ``sum`` and intensive state variables
    via ``mean``. Static invariant variables without a time dimension are preserved.

    Mathematical docstring:
        Input tensor shape: ``(T_in, [Level], Lat, Lon)``
        Output tensor shape: ``(T_out, [Level], Lat, Lon)``
        where ``T_out = ceil(T_in / step_ratio)``.

    Parameters
    ----------
    ds : xr.Dataset
        Input ERA5 dataset at native 1-hourly temporal resolution.
    freq : str
        Target resampling frequency string (e.g., ``'3h'``, ``'6h'``, ``'1D'``).

    Returns
    -------
    xr.Dataset
        Resampled CF-compliant Dataset with conserved flux sums and state means.
    """
    if freq.lower() in ("1h", "h", "native"):
        return ds

    time_dim = "time" if "time" in ds.dims else ("valid_time" if "valid_time" in ds.dims else None)
    if time_dim is None:
        return ds

    accum_vars: List[str] = []
    gust_vars: List[str] = []
    state_vars: List[str] = []
    static_vars: List[str] = []

    accum_short_codes = {
        "tp",
        "cp",
        "lsp",
        "ssrd",
        "tisr",
        "strd",
        "sshf",
        "slhf",
        "pev",
        "ssr",
        "ttr",
        "tsr",
        "e",
        "sf",
        "str",
        "fdir",
    }
    gust_names = {
        "fg10",
        "10fg",
        "10m_wind_gust_since_previous_post_processing",
        "wind_speed_of_gust",
    }

    for v in ds.data_vars:
        v_str = str(v)
        v_lower = v_str.lower()
        if time_dim not in ds[v].dims:
            static_vars.append(v_str)
        elif v_lower in gust_names or "gust" in v_lower:
            gust_vars.append(v_str)
        elif v_str in ERA5_ACCUMULATED_VARIABLES or v_lower in accum_short_codes:
            accum_vars.append(v_str)
        elif any(
            kw in v_lower
            for kw in (
                "precip",
                "solar_radiation",
                "thermal_radiation",
                "heat_flux",
                "evaporation",
                "snowfall",
            )
        ) and not any(kw in v_lower for kw in ("cape", "cin", "convective_available", "convective_inhibition")):
            accum_vars.append(v_str)
        else:
            state_vars.append(v_str)

    resampled_parts: List[xr.Dataset] = []
    if accum_vars:
        resampled_parts.append(ds[accum_vars].resample({time_dim: freq}).sum(skipna=False))
    if gust_vars:
        resampled_parts.append(ds[gust_vars].resample({time_dim: freq}).max(skipna=False))
    if state_vars:
        resampled_parts.append(ds[state_vars].resample({time_dim: freq}).mean(skipna=False))
    if static_vars:
        resampled_parts.append(ds[static_vars])

    if not resampled_parts:
        return ds

    return xr.merge(resampled_parts, compat="override")


def _open_single_era5_grib(path: Path, **kwargs: Any) -> xr.Dataset:
    """
    Open a single ECMWF ERA5 GRIB file, separating instantaneous and accumulated fields.
    """
    p_str = str(path)
    sub_ds: List[xr.Dataset] = []

    ds_inst: Optional[xr.Dataset] = None
    try:
        ds_inst = _open_dataset_lazy(
            p_str,
            engine="cfgrib",
            decode_timedelta=True,
            backend_kwargs={"filter_by_keys": {"stepType": "instant"}},
            **kwargs,
        )
        if len(ds_inst.data_vars) > 0:
            sub_ds.append(ds_inst)
        else:
            ds_inst.close()
            ds_inst = None
    except Exception:
        if ds_inst is not None:
            ds_inst.close()
        ds_inst = None

    ds_accum: Optional[xr.Dataset] = None
    try:
        ds_accum = _open_dataset_lazy(
            p_str,
            engine="cfgrib",
            decode_timedelta=True,
            backend_kwargs={"filter_by_keys": {"stepType": "accum"}},
            **kwargs,
        )
        if len(ds_accum.data_vars) > 0:
            if "time" in ds_accum.coords and "step" in ds_accum.coords and "valid_time" not in ds_accum.coords:
                ds_accum = ds_accum.assign_coords(valid_time=ds_accum.time + ds_accum.step)
            ds_accum = flatten_accum_ds(ds_accum)
            sub_ds.append(ds_accum)
        else:
            ds_accum.close()
            ds_accum = None
    except Exception:
        if ds_accum is not None:
            ds_accum.close()
        ds_accum = None

    if not sub_ds:
        try:
            ds_plain = _open_dataset_lazy(p_str, engine="cfgrib", decode_timedelta=True, **kwargs)
            sub_ds.append(ds_plain)
        except Exception as exc:
            raise RuntimeError(f"Failed opening GRIB file {path} with cfgrib: {exc}") from exc

    def _norm_grib_time(d: xr.Dataset) -> xr.Dataset:
        if "valid_time" in d.dims or ("valid_time" in d.coords and "time" not in d.dims):
            if "time" in d.variables and "time" not in d.dims:
                d = d.drop_vars("time", errors="ignore")
            if "time" not in d.dims and ("valid_time" in d.dims or "valid_time" in d.coords):
                d = d.rename({"valid_time": "time"})
        return d

    if ds_inst is not None and ds_accum is not None and len(ds_inst.data_vars) > 0 and len(ds_accum.data_vars) > 0:
        inst_norm = _norm_grib_time(ds_inst)
        accum_norm = _norm_grib_time(ds_accum)
        if "time" in inst_norm.coords and "time" in accum_norm.coords:
            inst_times = inst_norm["time"].values
            accum_times = accum_norm["time"].values
            common = np.intersect1d(inst_times, accum_times)
            if len(common) > 0:
                inst_sel = inst_norm.sel(time=common)
                accum_sel = accum_norm.sel(time=common)
                merged = xr.merge([inst_sel, accum_sel], compat="override")
            else:
                merged = xr.merge([_norm_grib_time(s) for s in sub_ds], compat="override")
        else:
            merged = xr.merge([_norm_grib_time(s) for s in sub_ds], compat="override")
    else:
        merged = sub_ds[0] if len(sub_ds) == 1 else xr.merge([_norm_grib_time(s) for s in sub_ds], compat="override")

    normalized = _normalize_era5_coords_and_time(merged)
    return _attach_composite_close(normalized, sub_ds)


def open_era5_grib(
    paths: Union[str, Path, Sequence[Union[str, Path]]],
    harmonize: bool = False,
    **kwargs: Any,
) -> xr.Dataset:
    """
    Open ECMWF ERA5 GRIB file(s) with separate handling for instantaneous and accumulated fields.

    Mathematical docstring:
    Input: single GRIB file path or sequence of file paths.
    Output: ``xr.Dataset`` with dimensions ``(time, [level], lat, lon)`` and combined ``data_vars``.

    Parameters
    ----------
    paths : Union[str, Path, Sequence[Union[str, Path]]]
        Path or sequence of paths to GRIB files.
    harmonize : bool, default False
        If True, harmonizes CDS short names and converts native units to canonical units.
    **kwargs : Any
        Additional keyword arguments forwarded to ``xr.open_dataset``.

    Returns
    -------
    xr.Dataset
        Unified CF-compliant Dataset containing both instantaneous and accumulated fields.
    """
    try:
        import cfgrib  # noqa: F401
        import eccodes  # noqa: F401
    except (ImportError, RuntimeError) as exc:
        raise ImportError(
            f"ecCodes / cfgrib C-bindings are not available in the current environment: {exc}. "
            "GRIB-based ERA5 CDS decoding will not function. "
            "Please build and run your environment using docs/Dockerfile "
            "(docker build -f docs/Dockerfile -t masharikiweather .), which includes precompiled ecCodes C-libraries."
        ) from exc

    file_list = [Path(p) for p in paths] if isinstance(paths, (list, tuple)) else [Path(paths)]
    if not file_list:
        raise ValueError("No GRIB files provided to open_era5_grib.")

    expanded_files: List[Path] = []
    for fpath in file_list:
        if fpath.is_file() and zipfile.is_zipfile(fpath):
            unpack_dir = fpath.parent / f".unpacked_{fpath.stem}_{compute_parameter_hash({'p': str(fpath)}, length=8)}"
            expanded_files.extend(unpack_if_zip(fpath, dest_dir=unpack_dir))
        else:
            expanded_files.append(fpath)

    datasets: List[xr.Dataset] = []
    try:
        for f in expanded_files:
            datasets.append(_open_single_era5_grib(f, **kwargs))
        combined = _merge_era5_datasets(datasets)

        if harmonize:
            combined = harmonize_era5_dataset(combined, to_canonical=True)

        if find_spatial_dimensions(combined) != (None, None):
            combined = enforce_wgs84_crs(combined, standardize_names=False, wrap_lon_to_180=True, sort_coords=True)

        return _attach_composite_close(combined, datasets)
    except BaseException:
        for src in datasets:
            try:
                src.close()
            except Exception:
                pass
        raise


def _open_single_era5_netcdf(path: Path, **kwargs: Any) -> xr.Dataset:
    """Open a single NetCDF4 file downloaded from CDS lazily and normalize CADS schema."""
    p_str = str(path)
    ds: Optional[xr.Dataset] = None
    engine_errors: List[str] = []
    for eng in ("netcdf4", "h5netcdf", None):
        try:
            ds = _open_dataset_lazy(p_str, engine=eng, **kwargs)
            break
        except Exception as exc:
            engine_errors.append(f"{eng or 'auto'}: {exc}")
            continue
    if ds is None:
        raise RuntimeError(
            f"Failed opening NetCDF file {path} with available engines ({'; '.join(engine_errors)})."
        )

    try:
        normalized = _normalize_era5_coords_and_time(ds)
    except BaseException:
        try:
            ds.close()
        except Exception:
            pass
        raise
    return _attach_composite_close(normalized, [ds])


def _attach_composite_close(target: xr.Dataset, sources: Sequence[xr.Dataset]) -> xr.Dataset:
    """Attach a close callback to ``target`` that closes ``target`` and all ``sources``."""
    prev_close = getattr(target, "_close", None)
    distinct_sources = [src for src in sources if src is not target]

    def _close_all() -> None:
        try:
            if callable(prev_close):
                prev_close()
        finally:
            for src in distinct_sources:
                try:
                    src.close()
                except Exception:
                    pass

    if hasattr(target, "set_close"):
        target.set_close(_close_all)
    return target


def _disambiguate_single_vs_pressure_geopotential(parts: Sequence[xr.Dataset]) -> List[xr.Dataset]:
    """
    Preserve both single-level and pressure-level geopotential when merging ERA5 streams.

    Renames single-level ``geopotential`` / ``z`` (without a pressure-level dimension)
    to ``surface_geopotential`` whenever a pressure-level dataset in ``parts`` also
    contains ``geopotential`` / ``z``.
    """
    level_dims = ("level", "pressure_level", "isobaricInhPa")
    has_pressure_geopot = any(
        v in ds.data_vars and any(d in ds[v].dims for d in level_dims)
        for ds in parts
        for v in ("geopotential", "z")
    )
    if not has_pressure_geopot:
        return list(parts)

    disambiguated: List[xr.Dataset] = []
    for ds in parts:
        renames: Dict[str, str] = {}
        for v in ("geopotential", "z"):
            if (
                v in ds.data_vars
                and not any(d in ds[v].dims for d in level_dims)
                and "surface_geopotential" not in ds.data_vars
            ):
                renames[v] = "surface_geopotential"
        disambiguated.append(ds.rename(renames) if renames else ds)
    return disambiguated


def _merge_era5_datasets(datasets: Sequence[xr.Dataset]) -> xr.Dataset:
    """Merge and concatenate normalized ERA5 datasets along ``time`` without duplicate timestamps."""
    try:
        if len(datasets) == 1:
            combined = datasets[0]
        else:
            sample_vars = set(datasets[0].data_vars)
            same_vars = all(set(d.data_vars) == sample_vars for d in datasets)
            if same_vars and "time" in datasets[0].dims:
                combined = xr.concat(
                    list(datasets),
                    dim="time",
                    data_vars="minimal",
                    coords="minimal",
                    compat="override",
                )
            else:
                grouped: Dict[Tuple[str, ...], List[xr.Dataset]] = {}
                for d in datasets:
                    key = tuple(sorted(str(v) for v in d.data_vars))
                    grouped.setdefault(key, []).append(d)
                merged_groups: List[xr.Dataset] = []
                for group_ds in grouped.values():
                    if len(group_ds) == 1:
                        merged_groups.append(group_ds[0])
                    elif "time" in group_ds[0].dims:
                        merged_groups.append(
                            xr.concat(
                                group_ds,
                                dim="time",
                                data_vars="minimal",
                                coords="minimal",
                                compat="override",
                            )
                        )
                    else:
                        merged_groups.append(xr.merge(group_ds, compat="override"))
                if len(merged_groups) == 1:
                    combined = merged_groups[0]
                else:
                    merged_groups = _disambiguate_single_vs_pressure_geopotential(merged_groups)
                    combined = xr.merge(merged_groups, compat="override")

        normalized = _normalize_era5_coords_and_time(combined)
        return _attach_composite_close(normalized, datasets)
    except BaseException:
        for src in datasets:
            try:
                src.close()
            except Exception:
                pass
        raise


def open_era5_netcdf(
    paths: Union[str, Path, Sequence[Union[str, Path]]],
    harmonize: bool = False,
    **kwargs: Any,
) -> xr.Dataset:
    """
    Open ECMWF ERA5 NetCDF file(s) with CADS schema normalization, ZIP unpacking,
    lazy ``chunks={}`` backing, and time deduplication.

    Mathematical docstring:
    Input: NetCDF4 (or ZIP-wrapped NetCDF4) file path(s).
    Output: ``xr.Dataset`` of shape ``(T_unique, [Level], Lat, Lon)`` with
            tz-naive UTC timestamps, coalesced ``expver``, and WGS 84 coordinates.

    Parameters
    ----------
    paths : Union[str, Path, Sequence[Union[str, Path]]]
        Path or sequence of paths to NetCDF (``.nc``) or ZIP-wrapped NetCDF files.
    harmonize : bool, default False
        If True, harmonizes short names and converts native units to canonical units.
    **kwargs : Any
        Additional keyword arguments forwarded to ``xr.open_dataset``.

    Returns
    -------
    xr.Dataset
        Unified CF-compliant Dataset containing variables from the NetCDF files.
    """
    file_list = [Path(p) for p in paths] if isinstance(paths, (list, tuple)) else [Path(paths)]
    if not file_list:
        raise ValueError("No NetCDF files provided to open_era5_netcdf.")

    expanded_files: List[Path] = []
    for fpath in file_list:
        if fpath.is_file() and zipfile.is_zipfile(fpath):
            unpack_dir = fpath.parent / f".unpacked_{fpath.stem}_{compute_parameter_hash({'p': str(fpath)}, length=8)}"
            unpacked = unpack_if_zip(fpath, dest_dir=unpack_dir)
            nc_members = [m for m in unpacked if m.suffix.lower() in (".nc", ".nc4")]
            expanded_files.extend(nc_members if nc_members else unpacked)
        else:
            expanded_files.append(fpath)

    datasets: List[xr.Dataset] = []
    try:
        for f in expanded_files:
            datasets.append(_open_single_era5_netcdf(f, **kwargs))
        combined = _merge_era5_datasets(datasets)

        if harmonize:
            combined = harmonize_era5_dataset(combined, to_canonical=True)

        if find_spatial_dimensions(combined) != (None, None):
            combined = enforce_wgs84_crs(combined, standardize_names=False, wrap_lon_to_180=True, sort_coords=True)

        return _attach_composite_close(combined, datasets)
    except BaseException:
        for src in datasets:
            try:
                src.close()
            except Exception:
                pass
        raise


@register_source(SourceRegistry.get("era5"), overwrite=True)
class ERA5Extractor(BaseGriddedExtractor):
    """
    Multi-Backend High-Performance ERA5 Extraction Engine.

    Supports three extraction backends routed through ``ERA5Extractor.extract(...)``:
    1. Legacy CDS API (``use_legacy=True``):
       Extracts from ECMWF Copernicus Climate Data Store API using NetCDF4
       (``data_format="netcdf4"``, default) or GRIB (``data_format="grib"``), with
       independent per-stream adaptive temporal chunking, per-variable / 6h sub-day
       fallback splitting, and ZIP payload unpacking.
    2. CDS ARCO (``use_cds_arco=True``):
       Accesses ECMWF CDS analysis-ready cloud Zarr stores via ``obstore`` with
       query-aware ``geoChunked`` vs ``timeChunked`` routing and retry backoff.
    3. Google ARCO (``use_google_arco=True``):
       Accesses the public Google Cloud ERA5 ARCO Zarr store with ``[0, 360)``
       longitude-aware slicing for West Africa and full Africa domains.
    """

    extractor_name: str = "era5"
    network_name: str = "era5"
    modality: str = "gridded"  # type: ignore[assignment]
    supported_variables: Optional[Set[str]] = _ERA5_SUPPORTED_VARIABLES

    def __init__(
        self,
        output_dir: Optional[Union[str, Path]] = None,
        single_fields: Optional[Sequence[str]] = None,
        pressure_fields: Optional[Sequence[str]] = None,
        wave_fields: Optional[Sequence[str]] = None,
        pressure_levels: Optional[Sequence[int]] = None,
        use_legacy: Optional[bool] = None,
        use_cds_arco: Optional[bool] = None,
        use_google_arco: Optional[bool] = None,
        data_format: str = "netcdf4",
        arco_url: str = DEFAULT_GOOGLE_ARCO_URL,
        cds_arco_url: Optional[str] = None,
        chunking: Optional[str] = None,
        stream: Optional[str] = None,
        cds_key: Optional[str] = None,
        cds_url: Optional[str] = None,
        cds_rc_file: Optional[Union[str, Path]] = None,
        prefer_arco: Optional[bool] = None,
        force_cds: Optional[bool] = None,
        max_retries: int = 3,
        request_timeout: float = 60.0,
        arco_storage_options: Optional[Dict[str, Any]] = None,
        arco_max_concurrency: Optional[int] = None,
    ) -> None:
        """Initialize ERA5 extractor with multi-backend architecture."""
        resolved_dir = Path(output_dir) if output_dir is not None else PathResolver().gridded_dir("era5")
        self.output_dir: Path = resolved_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.single_fields: List[str] = list(single_fields if single_fields is not None else DEFAULT_SINGLE_LEVEL_FIELDS)
        self.pressure_fields: List[str] = list(pressure_fields if pressure_fields is not None else DEFAULT_PRESSURE_LEVEL_FIELDS)
        self.wave_fields: List[str] = list(wave_fields if wave_fields is not None else DEFAULT_WAVE_FIELDS)
        self.pressure_levels: List[int] = list(pressure_levels if pressure_levels is not None else DEFAULT_PRESSURE_LEVELS)

        self._user_specified_legacy: bool = use_legacy is not None
        self.use_legacy: bool = bool(use_legacy) if use_legacy is not None else True
        self.use_cds_arco: bool = bool(use_cds_arco) if use_cds_arco is not None else False
        self.use_google_arco: bool = bool(use_google_arco) if use_google_arco is not None else False
        self.data_format: str = data_format

        self.prefer_arco: bool = bool(prefer_arco) if prefer_arco is not None else False
        self.force_cds: bool = bool(force_cds) if force_cds is not None else False

        self.arco_url: str = arco_url
        self.arco_storage_options: Dict[str, Any] = (
            dict(arco_storage_options) if arco_storage_options is not None else {}
        )
        if arco_max_concurrency is not None:
            if isinstance(arco_max_concurrency, bool) or int(arco_max_concurrency) < 1:
                raise ValueError(
                    f"arco_max_concurrency must be an integer >= 1, got {arco_max_concurrency!r}"
                )
            self.arco_max_concurrency: Optional[int] = int(arco_max_concurrency)
        else:
            self.arco_max_concurrency = None
        self.cds_arco_url: Optional[str] = cds_arco_url
        self.chunking: Optional[str] = chunking
        self.stream: Optional[str] = stream
        self.cds_key: Optional[str] = cds_key
        self.cds_url: Optional[str] = cds_url
        self.cds_rc_file: Optional[Union[str, Path]] = cds_rc_file
        self.max_retries: int = max(0, int(max_retries))
        self.request_timeout: float = float(request_timeout)
        self._arco_ds: Optional[xr.Dataset] = None
        self._cds_rate_limiter = RateLimiter(requests_per_second=2.0, burst=2)

    def check_google_arco_availability(
        self,
        start_date: Union[str, datetime, date, pd.Timestamp],
        end_date: Union[str, datetime, date, pd.Timestamp],
        variables: Optional[Sequence[str]] = None,
        bbox: Optional[SpatialBoundingBox] = None,
    ) -> bool:
        """
        Check whether requested temporal interval and variables are available in Google ARCO ERA5.

        Mathematical docstring:
            Input: ``start_date``, ``end_date``, ``variables: Sequence[V]``, ``bbox: SpatialBoundingBox``
            Output: ``bool`` (True if all candidates exist in ``ds.data_vars`` and ``[s_dt, e_dt]`` in ``[t_min, t_max]``)
        """
        try:
            s_dt, e_dt = parse_date_bounds(start_date, end_date, inclusive_date_only=True, hourly_end=True)
            now_dt = pd.Timestamp.now("UTC").tz_localize(None)
            if s_dt < pd.Timestamp("1940-01-01") or e_dt > now_dt:
                return False

            ds = self._get_arco_dataset()
            if ds is None:
                return False

            time_dim = "time" if "time" in ds.coords or "time" in ds.dims else None
            if time_dim is not None:
                time_coord = ds[time_dim]
                t_min = parse_utc_naive(time_coord[0].values)
                t_max = parse_utc_naive(time_coord[-1].values)

                if s_dt < t_min or e_dt > t_max:
                    logger.info(
                        "Google ARCO ERA5 temporal bounds [%s, %s] do not cover requested interval [%s, %s].",
                        t_min, t_max, s_dt, e_dt,
                    )
                    return False

            if (
                variables is not None
                and variables != "all"
                and not (isinstance(variables, (list, tuple)) and "all" in variables)
            ):
                for v in variables:
                    cands = get_era5_variable_candidates(v)
                    if not any(c in ds.data_vars for c in cands):
                        logger.info(
                            "Variable '%s' (candidates: %s) is not present in Google ARCO ERA5 catalog.",
                            v, cands,
                        )
                        return False

            return True
        except Exception as exc:
            logger.info("Google ARCO ERA5 availability check failed: %s", exc)
            return False

    def _get_arco_dataset(self) -> xr.Dataset:
        """Lazily initialize Google Cloud ARCO-ERA5 connection with configurable storage options and retry backoff."""
        if self._arco_ds is None:
            logger.info("Opening remote Google ARCO ERA5 Zarr store: %s", self.arco_url)

            url_str = str(self.arco_url)
            storage_options: Dict[str, Any] = {}
            if url_str.startswith(("gs://", "gcs://")):
                storage_options["token"] = "anon"
                storage_options["default_fill_cache"] = False
            elif "://" in url_str:
                storage_options["default_fill_cache"] = False

            if self.arco_storage_options:
                storage_options.update(self.arco_storage_options)
            if self.arco_max_concurrency is not None:
                storage_options.setdefault("batch_size", self.arco_max_concurrency)

            def _open() -> xr.Dataset:
                open_kwargs: Dict[str, Any] = {"chunks": {}}
                if storage_options:
                    open_kwargs["storage_options"] = dict(storage_options)
                return _open_zarr_lazy(self.arco_url, **open_kwargs)

            self._arco_ds = retry_with_backoff(_open, max_retries=self.max_retries)
        return self._arco_ds

    def _clip_and_standardize_output(
        self,
        ds: xr.Dataset,
        bbox: Optional[SpatialBoundingBox],
        s_dt: pd.Timestamp,
        e_dt: pd.Timestamp,
    ) -> xr.Dataset:
        """
        Clip Dataset to exact ``[s_dt, e_dt]`` and ``bbox`` (handling ``[0, 360)``
        wrapping) and enforce WGS 84 CF metadata.
        """
        if len(ds.data_vars) == 0 and len(ds.dims) == 0:
            return ds

        out = _normalize_era5_coords_and_time(ds)

        if "time" in out.dims and out.sizes.get("time", 0) > 0 and "time" in out.coords:
            out = out.sel(time=slice(s_dt, e_dt))

        lat_dim_cur, lon_dim_cur = find_spatial_dimensions(out)
        if bbox is not None and lat_dim_cur is not None and lon_dim_cur is not None:
            out = slice_bbox_lon_aware(out, bbox=bbox, lat_dim=lat_dim_cur, lon_dim=lon_dim_cur)

        if find_spatial_dimensions(out) != (None, None):
            out = enforce_wgs84_crs(out, standardize_names=False, wrap_lon_to_180=True, sort_coords=True)

        return _attach_composite_close(out, [ds])

    def _extract_google_arco_slice(
        self,
        bbox: SpatialBoundingBox,
        start_date: Union[str, datetime, date, pd.Timestamp],
        end_date: Union[str, datetime, date, pd.Timestamp],
        variables: Optional[Sequence[str]] = None,
        levels: Optional[Sequence[int]] = None,
        harmonize: bool = True,
        exclude_static: bool = False,
    ) -> xr.Dataset:
        """
        Extract spatiotemporal tensor slice from Google Cloud ARCO ERA5 lazily.

        Mathematical docstring:
        Input spatial interval: ``[lat_min, lat_max] x [lon_min, lon_max]`` in WGS 84.
        Output tensor shape: ``(T, [Level], Lat, Lon, [*extra])``
        with ascending ``lat`` in ``[lat_min, lat_max]``, ascending ``lon`` in
        ``[-180, 180]``, and tz-naive UTC ``time`` in ``[s_dt, e_dt]``.
        """
        parsed_bbox = self.parse_bbox(bbox)
        assert parsed_bbox is not None
        s_dt, e_dt = parse_date_bounds(start_date, end_date, inclusive_date_only=True, hourly_end=True)

        def _open_and_resolve() -> xr.Dataset:
            return self._get_arco_dataset()

        try:
            ds = retry_with_backoff(_open_and_resolve, max_retries=self.max_retries)
        except Exception:
            self._arco_ds = None
            raise

        if (
            variables is None
            or variables == "all"
            or (isinstance(variables, (list, tuple)) and "all" in variables)
        ):
            requested_vars = list(dict.fromkeys(self.single_fields + self.pressure_fields))
            valid_vars = [v for v in requested_vars if v in ds.data_vars]
            missing_vars: List[str] = []
        else:
            matched: List[str] = []
            missing_vars = []
            for v in variables:
                found_v = next((cand for cand in get_era5_variable_candidates(v) if cand in ds.data_vars), None)
                if found_v is not None:
                    matched.append(found_v)
                else:
                    missing_vars.append(str(v))
            valid_vars = list(dict.fromkeys(matched))

        if not valid_vars:
            raise VariableNotAvailableError(
                f"None of the requested variables {variables} exist in Google ARCO catalog."
            )

        if missing_vars:
            msg = f"Variables missing from Google ARCO catalog and skipped: {missing_vars}"
            logger.warning(msg)
            warnings.warn(msg, UserWarning, stacklevel=2)

        def _slice_remote() -> xr.Dataset:
            selected_vars = valid_vars
            if exclude_static:
                selected_vars = [
                    v for v in valid_vars
                    if "time" in ds[v].dims or "valid_time" in ds[v].dims
                ]
                if not selected_vars:
                    return xr.Dataset()
            sub = ds[selected_vars]
            time_dim = "valid_time" if "valid_time" in sub.dims else ("time" if "time" in sub.dims else None)
            if time_dim is not None:
                sub = sub.sel({time_dim: slice(s_dt.strftime("%Y-%m-%dT%H:00:00"), e_dt.strftime("%Y-%m-%dT%H:00:00"))})

            lat_dim, lon_dim = find_spatial_dimensions(sub)
            if lat_dim is not None and lon_dim is not None:
                sub = slice_bbox_lon_aware(sub, bbox=parsed_bbox, lat_dim=lat_dim, lon_dim=lon_dim)

            lvl_dim = next((c for c in ("level", "pressure_level", "pressureLevel") if c in sub.dims), None)
            if lvl_dim is not None:
                target_levels = list(levels) if levels is not None else self.pressure_levels
                valid_lvls = [lvl for lvl in target_levels if lvl in sub[lvl_dim].values]
                if valid_lvls:
                    sub = sub.sel({lvl_dim: valid_lvls})
            return sub

        sliced = retry_with_backoff(_slice_remote, max_retries=self.max_retries)
        if exclude_static and len(sliced.data_vars) == 0 and len(sliced.dims) == 0:
            return sliced
        sliced = _normalize_era5_coords_and_time(sliced)

        if harmonize:
            sliced = harmonize_era5_dataset(sliced, to_canonical=True)

        if find_spatial_dimensions(sliced) != (None, None):
            sliced = enforce_wgs84_crs(sliced, standardize_names=False, wrap_lon_to_180=True, sort_coords=True)

        dim_order = ["time"]
        if "level" in sliced.dims:
            dim_order.append("level")
        if "lat" in sliced.dims and "lon" in sliced.dims:
            dim_order.extend(["lat", "lon"])
        present = [d for d in dim_order if d in sliced.dims]
        remaining_dims = [d for d in sliced.dims if d not in present]
        if present or remaining_dims:
            sliced = sliced.transpose(*(present + remaining_dims))

        return sliced

    def _extract_single_cds_arco_store(
        self,
        target_url: str,
        bbox: SpatialBoundingBox,
        start_date: Union[str, datetime, date, pd.Timestamp],
        end_date: Union[str, datetime, date, pd.Timestamp],
        variables: Optional[Sequence[str]] = None,
        levels: Optional[Sequence[int]] = None,
        cds_key: Optional[str] = None,
        harmonize: bool = True,
    ) -> xr.Dataset:
        """
        Open and slice a single ECMWF CDS ARCO Zarr store via ``obstore``.

        Mathematical docstring:
            Input spatial interval: ``[bbox.lat_min, bbox.lat_max] x [bbox.lon_min, bbox.lon_max]``
            Input temporal interval: ``[s_dt, e_dt]`` in tz-naive UTC
            Output tensor shape: ``(T, [Level], Lat, Lon, [*extra])``
        """
        try:
            from obstore.store import HTTPStore
        except ImportError as exc:
            raise ImportError(
                "obstore is required for CDS ARCO Zarr loading. "
                "Please install it with: pip install obstore>=0.10.0"
            ) from exc
        try:
            from zarr.storage import ObjectStore
        except ImportError as exc:
            raise ImportError(
                "zarr>=3.0.0 with zarr.storage.ObjectStore is required for CDS ARCO Zarr loading. "
                "Please install it with: pip install 'zarr>=3.0.0'"
            ) from exc

        parsed_bbox = self.parse_bbox(bbox)
        assert parsed_bbox is not None
        s_dt, e_dt = parse_date_bounds(start_date, end_date, inclusive_date_only=True, hourly_end=True)

        cdsapi_key = get_cds_api_key(key=cds_key or self.cds_key, rc_file=self.cds_rc_file)
        timeout_str = f"{max(1, int(round(self.request_timeout)))}s"

        logger.info("Opening remote CDS ARCO Zarr store via obstore: %s", target_url)

        def _open_remote_store() -> xr.Dataset:
            http_store = HTTPStore(
                target_url,
                client_options={
                    "default_headers": {"Authorization": f"Bearer {cdsapi_key}"},
                    "timeout": timeout_str,
                },
            )
            store = ObjectStore(http_store, read_only=True)
            return _open_zarr_lazy(store, chunks={})

        ds = retry_with_backoff(
            _open_remote_store,
            max_retries=self.max_retries,
            rate_limiter=self._cds_rate_limiter,
        )

        if (
            variables is None
            or variables == "all"
            or (isinstance(variables, (list, tuple)) and "all" in variables)
        ):
            requested_vars = list(ds.data_vars)
        else:
            matched: List[str] = []
            missing_vars: List[str] = []
            for v in variables:
                cands = get_era5_variable_candidates(v)
                found_v = next((cand for cand in cands if cand in ds.data_vars), None)
                if found_v is not None:
                    matched.append(found_v)
                else:
                    missing_vars.append(str(v))
            matched = list(dict.fromkeys(matched))
            if not matched:
                raise VariableNotAvailableError(
                    f"None of the requested variables {list(variables)} exist in CDS ARCO store "
                    f"({target_url}). Available variables: {sorted(str(k) for k in ds.data_vars)[:20]}"
                )
            if missing_vars:
                msg = f"Variables missing from CDS ARCO store ({target_url}) and skipped: {missing_vars}"
                logger.warning(msg)
                warnings.warn(msg, UserWarning, stacklevel=2)
            requested_vars = matched

        start_str = s_dt.strftime("%Y-%m-%dT%H:00:00")
        end_str = e_dt.strftime("%Y-%m-%dT%H:00:00")

        time_dim = "valid_time" if "valid_time" in ds.dims else ("time" if "time" in ds.dims else None)
        lvl_dim = next((c for c in ("pressureLevel", "pressure_level", "level") if c in ds.dims or c in ds.coords), None)

        def _slice_remote_store() -> xr.Dataset:
            sel_dict: Dict[str, Any] = {}
            if time_dim:
                sel_dict[time_dim] = slice(start_str, end_str)
            if lvl_dim:
                target_levels = list(levels) if levels is not None else self.pressure_levels
                valid_lvls = [lvl for lvl in target_levels if lvl in ds[lvl_dim].values]
                if valid_lvls:
                    sel_dict[lvl_dim] = valid_lvls

            sub = ds[requested_vars].sel(sel_dict) if sel_dict else ds[requested_vars]
            lat_dim, lon_dim = find_spatial_dimensions(sub)
            if lat_dim is not None and lon_dim is not None:
                sub = slice_bbox_lon_aware(sub, bbox=parsed_bbox, lat_dim=lat_dim, lon_dim=lon_dim)
            return sub

        sliced = retry_with_backoff(
            _slice_remote_store,
            max_retries=self.max_retries,
            rate_limiter=self._cds_rate_limiter,
        )
        sliced = _normalize_era5_coords_and_time(sliced)

        if harmonize:
            sliced = harmonize_era5_dataset(sliced, to_canonical=True)

        if find_spatial_dimensions(sliced) != (None, None):
            sliced = enforce_wgs84_crs(sliced, standardize_names=False, wrap_lon_to_180=True, sort_coords=True)

        dim_order = ["time"]
        if "level" in sliced.dims:
            dim_order.append("level")
        if "lat" in sliced.dims and "lon" in sliced.dims:
            dim_order.extend(["lat", "lon"])
        present = [d for d in dim_order if d in sliced.dims]
        remaining_dims = [d for d in sliced.dims if d not in present]
        if present or remaining_dims:
            sliced = sliced.transpose(*(present + remaining_dims))

        return sliced

    def _extract_cds_arco_slice(
        self,
        bbox: SpatialBoundingBox,
        start_date: Union[str, datetime, date, pd.Timestamp],
        end_date: Union[str, datetime, date, pd.Timestamp],
        variables: Optional[Sequence[str]] = None,
        levels: Optional[Sequence[int]] = None,
        stream: Optional[str] = None,
        chunking: Optional[str] = None,
        url: Optional[str] = None,
        cds_key: Optional[str] = None,
        harmonize: bool = True,
        regrid_wave: bool = False,
    ) -> xr.Dataset:
        """
        Extract spatiotemporal tensor slice from Copernicus CDS ARCO Zarr store using ``obstore``
        and the Query-Aware Routing Matrix.

        Rejects mixed-resolution ``wav`` (0.5 deg) + ``sfc``/``pl`` (0.25 deg) merges
        unless ``regrid_wave=True`` is explicitly requested, in which case wave variables
        are bilinearly interpolated onto the 0.25 deg target grid.
        """
        if url is not None:
            return self._extract_single_cds_arco_store(
                target_url=url,
                bbox=bbox,
                start_date=start_date,
                end_date=end_date,
                variables=variables,
                levels=levels,
                cds_key=cds_key,
                harmonize=harmonize,
            )

        user_stream = stream or self.stream
        user_chunking = chunking or self.chunking
        has_explicit_levels = levels is not None and len(levels) > 0

        if (
            user_stream is None
            and variables is not None
            and variables != "all"
            and not (isinstance(variables, (list, tuple)) and "all" in variables)
        ):
            req_sfc: List[str] = []
            req_wav: List[str] = []
            req_pl: List[str] = []
            for v in variables:
                cands = set(get_era5_variable_candidates(v))
                if cands & _WAVE_VAR_IDENTIFIERS:
                    req_wav.append(v)
                elif (cands & _PL_ONLY_VAR_IDENTIFIERS) or (
                    has_explicit_levels and bool(cands & {"geopotential", "z"})
                ):
                    req_pl.append(v)
                else:
                    req_sfc.append(v)

            streams_needed: List[Tuple[str, List[str]]] = []
            if req_sfc:
                streams_needed.append(("sfc", req_sfc))
            if req_wav:
                streams_needed.append(("wav", req_wav))
            if req_pl or (has_explicit_levels and not req_sfc and not req_wav):
                streams_needed.append(("pl", req_pl or self.pressure_fields))

            if len(streams_needed) > 1:
                stream_names = [s[0] for s in streams_needed]
                if "wav" in stream_names and ("sfc" in stream_names or "pl" in stream_names) and not regrid_wave:
                    raise ValueError(
                        "Cannot merge mixed-resolution ERA5 'wav' (0.5 deg) with 'sfc'/'pl' (0.25 deg) "
                        "without explicit regridding. Pass regrid_wave=True to bilinearly interpolate "
                        "wave fields onto the 0.25 deg grid, or query streams separately."
                    )

                logger.info("Multi-stream CDS ARCO query requested: %s", stream_names)
                stream_datasets: Dict[str, xr.Dataset] = {}
                for st_name, st_vars in streams_needed:
                    target_url, _, _ = resolve_cds_arco_url(
                        stream=st_name,
                        variables=st_vars,
                        levels=levels if st_name == "pl" else None,
                        bbox=bbox,
                        start_date=start_date,
                        end_date=end_date,
                        chunking=user_chunking,
                    )
                    stream_datasets[st_name] = self._extract_single_cds_arco_store(
                        target_url=target_url,
                        bbox=bbox,
                        start_date=start_date,
                        end_date=end_date,
                        variables=st_vars,
                        levels=levels if st_name == "pl" else None,
                        cds_key=cds_key,
                        harmonize=harmonize,
                    )

                if "wav" in stream_datasets and regrid_wave:
                    ref_key = "sfc" if "sfc" in stream_datasets else "pl"
                    ref_ds = stream_datasets[ref_key]
                    wav_ds = stream_datasets["wav"]
                    ref_lat, ref_lon = find_spatial_dimensions(ref_ds)
                    wav_lat, wav_lon = find_spatial_dimensions(wav_ds)
                    if ref_lat and ref_lon and wav_lat and wav_lon:
                        wav_interp = wav_ds.interp(
                            {wav_lat: ref_ds[ref_lat], wav_lon: ref_ds[ref_lon]},
                            method="linear",
                        )
                        for v_name in wav_interp.data_vars:
                            if v_name in wav_ds.data_vars:
                                wav_interp[v_name].attrs.update(wav_ds[v_name].attrs)
                        if "spatial_ref" in ref_ds:
                            wav_interp["spatial_ref"] = ref_ds["spatial_ref"]
                        stream_datasets["wav"] = wav_interp

                ordered_ds = list(stream_datasets.values())
                merged = xr.merge(ordered_ds, compat="override")
                if find_spatial_dimensions(merged) != (None, None):
                    merged = enforce_wgs84_crs(merged, standardize_names=False, wrap_lon_to_180=True, sort_coords=True)
                return merged

        target_url, _, _ = resolve_cds_arco_url(
            stream=user_stream,
            variables=variables,
            levels=levels,
            bbox=bbox,
            start_date=start_date,
            end_date=end_date,
            chunking=user_chunking,
        )
        return self._extract_single_cds_arco_store(
            target_url=target_url,
            bbox=bbox,
            start_date=start_date,
            end_date=end_date,
            variables=variables,
            levels=levels,
            cds_key=cds_key,
            harmonize=harmonize,
        )

    def _download_cds_stream(
        self,
        *,
        client: Any,
        dataset_name: str,
        stream_label: str,
        stream_vars: List[str],
        target_levels: Optional[List[int]],
        bbox: SpatialBoundingBox,
        start_ts: pd.Timestamp,
        end_ts: pd.Timestamp,
        n_days_per_chunk: int,
        time_interval: int,
        data_fmt: str,
        ext: str,
    ) -> List[Path]:
        """
        Execute adaptive temporal chunking independently for a single CDS stream
        (``'single'`` or ``'pressure'``), cleaning up orphaned files and falling back
        to per-variable and 6-hour sub-day splits when ``chunk_size == 1`` hits CDS
        cost limits.
        """
        area_str = bbox.to_area_str_list()
        current_chunk_size = min(max(1, int(n_days_per_chunk)), 5)
        curr = start_ts.floor("D")
        end_floor = end_ts.floor("D")
        downloaded_paths: List[Path] = []
        base_times = [f"{str(h).zfill(2)}:00" for h in range(0, 24, time_interval)]

        def _build_times_for_day(day_ts: pd.Timestamp, is_single_day_window: bool) -> List[str]:
            if is_single_day_window and start_ts.floor("D") == end_ts.floor("D"):
                lo_h = start_ts.hour if day_ts == start_ts.floor("D") else 0
                hi_h = end_ts.hour if day_ts == end_ts.floor("D") else 23
                subset = [f"{str(h).zfill(2)}:00" for h in range(lo_h, hi_h + 1, time_interval)]
                if subset:
                    return subset
            return list(base_times)

        def _build_payload(
            year: int,
            month_str: str,
            days_str: List[str],
            times_list: List[str],
            vars_list: List[str],
        ) -> Dict[str, Any]:
            payload: Dict[str, Any] = {
                "product_type": ["reanalysis"],
                "variable": vars_list,
                "year": [str(year)],
                "month": [month_str],
                "day": days_str,
                "time": times_list,
                "area": area_str,
                "grid": ["0.25", "0.25"],
                "data_format": data_fmt,
                "download_format": "unarchived",
            }
            if stream_label == "pressure" and target_levels:
                payload["pressure_level"] = [str(p) for p in target_levels]
            return payload

        def _existing_or_download(payload: Dict[str, Any], out_path: Path) -> List[Path]:
            part_files = sorted(out_path.parent.glob(f"{out_path.stem}_part*{ext}"))
            if part_files:
                logger.info("Split chunk files already exist locally: %s", [p.name for p in part_files])
                return part_files
            if out_path.exists():
                logger.info("File already exists locally: %s", out_path)
                return [out_path]
            executed = self._execute_cds_request(client, dataset_name, payload, out_path)
            return [out_path] if executed is None else list(executed)

        while curr <= end_floor:
            chunk_success = False
            while not chunk_success:
                year = curr.year
                month = curr.month
                last_day = calendar.monthrange(year, month)[1]
                month_end = pd.Timestamp(datetime(year, month, last_day))
                chunk_end = min(curr + timedelta(days=current_chunk_size - 1), month_end, end_floor)

                w_start = curr.strftime("%d_%m")
                w_end = chunk_end.strftime("%d_%m")
                num_days = (chunk_end - curr).days + 1
                days_str = [str((curr + timedelta(days=i)).day).zfill(2) for i in range(num_days)]
                month_str = str(month).zfill(2)
                times_list = _build_times_for_day(curr, num_days == 1)

                param_hash = compute_parameter_hash(
                    {
                        "bbox": bbox,
                        "variables": sorted(stream_vars),
                        "levels": sorted(target_levels) if stream_label == "pressure" and target_levels else None,
                        "time_interval": time_interval,
                        "times": times_list,
                        "data_format": data_fmt,
                        "stream": stream_label,
                    },
                    length=10,
                )
                prefix = f"era5_cds_{w_start}_to_{w_end}_{year}_{param_hash}"
                out_path = self.output_dir / f"{prefix}_{stream_label}{ext}"

                try:
                    payload = _build_payload(year, month_str, days_str, times_list, stream_vars)
                    produced = _existing_or_download(payload, out_path)
                    downloaded_paths.extend(produced)
                    chunk_success = True
                    curr = chunk_end + timedelta(days=1)
                except Exception as exc:
                    msg_lower = str(exc).lower()
                    if not _is_size_or_timeout_msg(msg_lower):
                        raise

                    if current_chunk_size > 1:
                        new_size = current_chunk_size - 1
                        logger.info("Request size too large, reducing chunk size to %d days...", new_size)
                        current_chunk_size = new_size
                        continue

                    # current_chunk_size == 1 still exceeds CDS cost limits: fall back to
                    # per-variable splits and, if needed, 6-hour sub-day splits.
                    logger.info(
                        "1-day CDS %s chunk (%s) exceeded cost limit; falling back to per-variable/6h splits.",
                        stream_label,
                        w_start,
                    )
                    split_created: List[Path] = []
                    try:
                        var_groups = [[v] for v in stream_vars] if len(stream_vars) > 1 else [list(stream_vars)]
                        for v_grp in var_groups:
                            v_hash = compute_parameter_hash(
                                {
                                    "bbox": bbox,
                                    "variables": sorted(v_grp),
                                    "levels": sorted(target_levels) if stream_label == "pressure" and target_levels else None,
                                    "times": times_list,
                                    "data_format": data_fmt,
                                    "stream": stream_label,
                                },
                                length=8,
                            )
                            v_out = self.output_dir / f"{prefix}_{stream_label}_v{v_hash}{ext}"
                            try:
                                v_payload = _build_payload(year, month_str, days_str, times_list, v_grp)
                                produced_v = _existing_or_download(v_payload, v_out)
                                split_created.extend(produced_v)
                            except Exception as var_exc:
                                if not _is_size_or_timeout_msg(str(var_exc).lower()):
                                    raise
                                # Clean any partial file for v_out before 6h sub-day fallback
                                if v_out.exists():
                                    v_out.unlink(missing_ok=True)
                                # 6-hour sub-day windows
                                sub_day_slices = [
                                    [t for t in times_list if int(t.split(":")[0]) in range(h0, h0 + 6)]
                                    for h0 in (0, 6, 12, 18)
                                ]
                                sub_day_slices = [sl for sl in sub_day_slices if sl]
                                if len(sub_day_slices) <= 1:
                                    raise
                                for h_idx, h_slice in enumerate(sub_day_slices):
                                    h_out = self.output_dir / f"{prefix}_{stream_label}_v{v_hash}_h{h_idx}{ext}"
                                    h_payload = _build_payload(year, month_str, days_str, h_slice, v_grp)
                                    produced_h = _existing_or_download(h_payload, h_out)
                                    split_created.extend(produced_h)

                        downloaded_paths.extend(split_created)
                        chunk_success = True
                        curr = chunk_end + timedelta(days=1)
                    except Exception:
                        # Clean up orphaned split files on unrecoverable split failure
                        for orphan in split_created:
                            if orphan.exists():
                                try:
                                    orphan.unlink()
                                except OSError:
                                    pass
                        raise

        return downloaded_paths

    def _extract_cds_legacy_slice(
        self,
        bbox: SpatialBoundingBox,
        start_date: Union[str, datetime, date, pd.Timestamp],
        end_date: Union[str, datetime, date, pd.Timestamp],
        variables: Optional[Sequence[str]] = None,
        levels: Optional[Sequence[int]] = None,
        data_levels: str = "both",
        n_days_per_chunk: int = 5,
        time_interval: int = 1,
        data_format: str = "netcdf4",
        cds_key: Optional[str] = None,
        cds_url: Optional[str] = None,
    ) -> List[Path]:
        """
        Extract ERA5 data from Copernicus CDS API using independent per-stream
        adaptive temporal chunking (starting at up to 5 days) with ZIP unpacking
        and per-variable / 6h sub-day cost-limit fallback.

        Parameters
        ----------
        bbox : SpatialBoundingBox
            Geographic bounding box.
        start_date : Union[str, datetime, date, pd.Timestamp]
            Initial date or timestamp.
        end_date : Union[str, datetime, date, pd.Timestamp]
            Terminal date or timestamp.
        variables : Optional[Sequence[str]]
            Variables to extract.
        levels : Optional[Sequence[int]]
            Optional explicit pressure levels (hPa). ``geopotential`` routes to
            single-level unless ``levels`` is explicitly provided.
        data_levels : str, default ``'both'``
            ``'single'``, ``'pressure'``, or ``'both'``.
        n_days_per_chunk : int, default 5
            Starting number of days per query chunk (capped at 5 days).
        time_interval : int, default 1
            Cadence step in hours.
        data_format : str, default ``'netcdf4'``
            ``'netcdf4'`` (bypasses cfgrib C-dependency) or ``'grib'``.
        cds_key : Optional[str]
            Copernicus CDS API key.
        cds_url : Optional[str]
            Copernicus CDS API URL.

        Returns
        -------
        List[Path]
            Paths to downloaded NetCDF4 or GRIB files.
        """
        try:
            import cdsapi
        except ImportError as exc:
            raise ImportError(
                "cdsapi library is required for CDS retrieval. Install via 'pip install cdsapi'."
            ) from exc

        parsed_bbox = self.parse_bbox(bbox)
        assert parsed_bbox is not None
        creds = CredentialsManager.get_cds_credentials(
            key=cds_key or self.cds_key,
            url=cds_url or self.cds_url,
            rc_file=self.cds_rc_file,
        )
        client_kwargs: Dict[str, Any] = {}
        if creds.get("url"):
            client_kwargs["url"] = creds["url"]
        if creds.get("key"):
            client_kwargs["key"] = creds["key"]
        client = cdsapi.Client(**client_kwargs)

        has_explicit_levels = levels is not None and len(levels) > 0
        target_levels = list(levels) if has_explicit_levels else list(self.pressure_levels)

        if (
            variables is not None
            and variables != "all"
            and not (isinstance(variables, (list, tuple)) and "all" in variables)
        ):
            mapped_vars = [canonicalize_era5_variable(v) for v in variables]
            if data_levels == "pressure":
                pressure_vars = list(mapped_vars)
                single_vars: List[str] = []
            elif data_levels == "single":
                single_vars = list(mapped_vars)
                pressure_vars = []
            else:
                pl_field_set = set(self.pressure_fields)
                if not has_explicit_levels:
                    pl_field_set = pl_field_set - {"geopotential", "z"}
                pressure_vars = [v for v in mapped_vars if v in pl_field_set]
                single_vars = [v for v in mapped_vars if v not in pl_field_set]
        else:
            single_vars = list(self.single_fields) if data_levels in ("single", "both") else []
            pressure_vars = list(self.pressure_fields) if data_levels in ("pressure", "both") else []

        fmt = data_format.lower().strip()
        is_netcdf = fmt in ("netcdf4", "netcdf", "nc")
        data_fmt = "netcdf" if is_netcdf else "grib"
        ext = ".nc" if is_netcdf else ".grib"

        start_ts, end_ts = parse_date_bounds(start_date, end_date, inclusive_date_only=True, hourly_end=True)
        downloaded_paths: List[Path] = []

        if data_levels in ("single", "both") and single_vars:
            downloaded_paths.extend(
                self._download_cds_stream(
                    client=client,
                    dataset_name="reanalysis-era5-single-levels",
                    stream_label="single",
                    stream_vars=single_vars,
                    target_levels=None,
                    bbox=parsed_bbox,
                    start_ts=start_ts,
                    end_ts=end_ts,
                    n_days_per_chunk=n_days_per_chunk,
                    time_interval=time_interval,
                    data_fmt=data_fmt,
                    ext=ext,
                )
            )

        if data_levels in ("pressure", "both") and pressure_vars:
            downloaded_paths.extend(
                self._download_cds_stream(
                    client=client,
                    dataset_name="reanalysis-era5-pressure-levels",
                    stream_label="pressure",
                    stream_vars=pressure_vars,
                    target_levels=target_levels,
                    bbox=parsed_bbox,
                    start_ts=start_ts,
                    end_ts=end_ts,
                    n_days_per_chunk=n_days_per_chunk,
                    time_interval=time_interval,
                    data_fmt=data_fmt,
                    ext=ext,
                )
            )

        return downloaded_paths

    def _execute_cds_request(
        self,
        client: Any,
        dataset: str,
        request: Dict[str, Any],
        target_path: Path,
    ) -> List[Path]:
        """
        Execute a single CDS API request with retry backoff, staging inside
        ``target_path.parent`` (never ``/tmp``), atomic swap, and safe ZIP unpacking.
        """
        target_path = Path(target_path)
        target_path.parent.mkdir(parents=True, exist_ok=True)
        logger.info("Submitting CDS API request to dataset '%s' -> %s", dataset, target_path.name)
        tmp_path = target_path.parent / f".{target_path.name}.{uuid.uuid4().hex}.tmp"

        def _do_retrieve() -> None:
            try:
                client.retrieve(dataset, request, str(tmp_path))
            except Exception as exc:
                msg = str(exc)
                msg_lower = msg.lower()
                if _is_deterministic_cost_limit_msg(msg_lower):
                    raise _CDSCostLimitError(
                        f"Copernicus CDS limit exceeded: {msg}. "
                        "Advice: Reduce requested spatial bounds or reduce n_days_per_chunk (e.g. 2 or 1 days), "
                        "or query using Google Cloud ARCO ERA5."
                    ) from exc
                raise

        try:
            retry_with_backoff(
                _do_retrieve,
                max_retries=self.max_retries,
                rate_limiter=self._cds_rate_limiter,
            )
            if not tmp_path.exists():
                raise CopernicusCDSError(f"CDS API download did not produce output file for {target_path.name}.")
            os.replace(tmp_path, target_path)

            if target_path.stat().st_size > 0 and zipfile.is_zipfile(target_path):
                unpack_dir = target_path.parent / f".unpack_{target_path.stem}_{uuid.uuid4().hex[:8]}"
                try:
                    extracted = unpack_if_zip(target_path, dest_dir=unpack_dir)
                    if len(extracted) == 1:
                        os.replace(extracted[0], target_path)
                        logger.info("Downloaded and unpacked single-file ZIP payload: %s", target_path)
                        return [target_path]
                    elif len(extracted) > 1:
                        out_parts: List[Path] = []
                        for idx, member_path in enumerate(sorted(extracted)):
                            part_path = target_path.parent / f"{target_path.stem}_part{idx}{member_path.suffix}"
                            os.replace(member_path, part_path)
                            out_parts.append(part_path)
                        target_path.unlink(missing_ok=True)
                        logger.info("Downloaded and unpacked multi-part ZIP payload: %s", [p.name for p in out_parts])
                        return out_parts
                finally:
                    shutil.rmtree(unpack_dir, ignore_errors=True)

            logger.info("Downloaded: %s", target_path)
            return [target_path]
        except CopernicusCDSError:
            raise
        except Exception as exc:
            msg = str(exc)
            msg_lower = msg.lower()
            if _is_size_or_timeout_msg(msg_lower):
                raise CopernicusCDSError(
                    f"Copernicus CDS limit exceeded: {msg}. "
                    "Advice: Reduce requested spatial bounds or reduce n_days_per_chunk (e.g. 2 or 1 days), "
                    "or query using Google Cloud ARCO ERA5."
                ) from exc
            raise CopernicusCDSError(f"CDS API request failed for {target_path.name}: {msg}") from exc
        finally:
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass

    def extract(
        self,
        start_date: Union[str, datetime, date, pd.Timestamp],
        end_date: Union[str, datetime, date, pd.Timestamp],
        bbox: Optional[Union[SpatialBoundingBox, Sequence[float], Dict[str, float], str]] = None,
        variables: Optional[Union[str, Sequence[str]]] = None,
        levels: Optional[Sequence[int]] = None,
        save_zarr: bool = True,
        zarr_name: Optional[str] = None,
        use_legacy: Optional[bool] = None,
        use_cds_arco: Optional[bool] = None,
        use_google_arco: Optional[bool] = None,
        data_format: Optional[str] = None,
        chunk_days: int = 5,
        chunking: Optional[str] = None,
        stream: Optional[str] = None,
        cds_key: Optional[str] = None,
        cds_url: Optional[str] = None,
        cds_arco_url: Optional[str] = None,
        force_cds: Optional[bool] = None,
        prefer_arco: Optional[bool] = None,
        harmonize: bool = True,
        regrid_wave: bool = False,
        show_progress: bool = True,
        resume: bool = True,
        overwrite: bool = False,
        keep_cache: bool = False,
        dry_run: bool = False,
        checkpoint_days: Optional[int] = 30,
        **kwargs: Any,
    ) -> Union[xr.Dataset, Path, List[Path], ExtractionEstimate]:
        """
        Execute ERA5 extraction across Google ARCO, CDS Legacy API, or CDS ARCO backends.

        Mathematical docstring:
        Input domain:
            temporal: ``[start_date, end_date]`` normalized to tz-naive UTC
            spatial: ``bbox`` subset of ``[-90, 90] x [-180, 180]``
        Output:
            - ``xr.Dataset`` of shape ``(T, [Level], Lat, Lon)`` if ``save_zarr=False``
            - ``Path`` to Zarr store if ``save_zarr=True`` and single-year (or explicit ``zarr_name``)
            - ``List[Path]`` of all created yearly Zarr stores if ``save_zarr=True``, ``zarr_name=None``,
              and ``start_year != end_year``
            - ``ExtractionEstimate`` if ``dry_run=True``
        """
        box = self.parse_bbox(bbox) if bbox is not None else AFRICA_BBOX
        assert box is not None

        norm_vars: Optional[Union[str, List[str]]]
        if variables is None:
            norm_vars = None
        elif isinstance(variables, str):
            norm_vars = "all" if variables.strip().lower() == "all" else [variables.strip()]
        else:
            norm_vars = [str(v).strip() for v in variables]

        s_dt, e_dt = parse_date_bounds(start_date, end_date, inclusive_date_only=True, hourly_end=True)
        t_range = TemporalRange(start=s_dt, end=e_dt)
        if checkpoint_days is not None:
            if isinstance(checkpoint_days, bool) or not isinstance(checkpoint_days, int) or checkpoint_days <= 0:
                raise ValueError(
                    f"checkpoint_days must be a positive integer or None, got {checkpoint_days!r}"
                )

        if (
            norm_vars is not None
            and norm_vars != "all"
            and not (isinstance(norm_vars, list) and "all" in norm_vars)
        ):
            self.validate_variables(norm_vars, strict=True)
        self.validate_temporal_bounds(t_range, strict=False)

        s_str = s_dt.strftime("%Y%m%d")
        e_str = e_dt.strftime("%Y%m%d")

        # Determine backend routing and whether legacy CDS fallback is permitted
        allow_legacy = (use_legacy is not False) and not (use_legacy is None and not self.use_legacy)
        if force_cds is True or (force_cds is None and self.force_cds):
            chosen = "legacy"
            allow_legacy = True
        elif use_google_arco is True or prefer_arco is True:
            chosen = "google_arco"
        elif use_cds_arco is True:
            chosen = "cds_arco"
        elif use_legacy is True:
            chosen = "legacy"
        elif use_legacy is None and self._user_specified_legacy and self.use_legacy:
            chosen = "legacy"
        elif use_cds_arco is None and self.use_cds_arco:
            chosen = "cds_arco"
        elif use_google_arco is None and (self.use_google_arco or self.prefer_arco):
            chosen = "google_arco"
        else:
            chosen = "cascade"

        if dry_run:
            use_arco_flag = chosen in ("google_arco", "cds_arco", "cascade")
            return self.estimate_extraction(
                start_date=s_dt,
                end_date=e_dt,
                bbox=box,
                variables=None if norm_vars == "all" else norm_vars,
                levels=levels,
                chunk_days=chunk_days,
                use_arco=use_arco_flag,
            )

        # Multi-year Zarr extraction: write one Zarr per year and return ALL created paths
        if save_zarr and zarr_name is None and s_dt.year != e_dt.year:
            created_zarrs: List[Path] = []
            for yr in range(s_dt.year, e_dt.year + 1):
                y_start = max(s_dt, pd.Timestamp(f"{yr}-01-01 00:00:00"))
                y_end = min(e_dt, pd.Timestamp(f"{yr}-12-31 23:00:00"))
                yr_result = self.extract(
                    start_date=y_start,
                    end_date=y_end,
                    bbox=box,
                    variables=norm_vars,
                    levels=levels,
                    save_zarr=True,
                    zarr_name=f"{yr}.zarr",
                    use_legacy=use_legacy,
                    use_cds_arco=use_cds_arco,
                    use_google_arco=use_google_arco,
                    data_format=data_format,
                    force_cds=force_cds,
                    prefer_arco=prefer_arco,
                    harmonize=harmonize,
                    regrid_wave=regrid_wave,
                    chunk_days=chunk_days,
                    chunking=chunking,
                    stream=stream,
                    cds_key=cds_key,
                    cds_url=cds_url,
                    cds_arco_url=cds_arco_url,
                    show_progress=show_progress,
                    resume=resume,
                    overwrite=overwrite,
                    keep_cache=keep_cache,
                    dry_run=False,
                    checkpoint_days=checkpoint_days,
                )
                if isinstance(yr_result, list):
                    created_zarrs.extend(yr_result)
                else:
                    created_zarrs.append(Path(yr_result))  # type: ignore[arg-type]
            return created_zarrs

        effective_zarr_name = zarr_name or f"{s_dt.year}.zarr"
        append_existing_zarr = False
        zarr_needs_rebuild = False
        if save_zarr and resume and not overwrite:
            existing_zarr_path = self.output_dir / effective_zarr_name
            cov = inspect_zarr_coverage(existing_zarr_path)
            if cov is not None:
                ex_min, ex_max, ex_vars, ex_bbox = cov
                vars_ok = True
                is_all_vars = (
                    norm_vars == "all"
                    or (isinstance(norm_vars, list) and "all" in norm_vars)
                )
                if is_all_vars:
                    expected_all: List[str] = []
                    if data_levels in ("single", "both"):
                        expected_all.extend(self.single_fields)
                    if data_levels in ("pressure", "both"):
                        expected_all.extend(self.pressure_fields)
                    req_check_list = expected_all
                elif norm_vars is not None:
                    req_check_list = list(norm_vars)
                else:
                    req_check_list = []

                for req_v in req_check_list:
                    if harmonize:
                        expected_canon = canonicalize_era5_variable(req_v)
                        alt_geopot = (
                            expected_canon == "geopotential"
                            and "surface_geopotential" in ex_vars
                        )
                        if expected_canon not in ex_vars and not alt_geopot:
                            vars_ok = False
                            break
                    else:
                        cands = list(get_era5_variable_candidates(req_v))
                        if req_v in ("geopotential", "z"):
                            cands.append("surface_geopotential")
                        if not any(c in ex_vars for c in cands):
                            vars_ok = False
                            break
                bbox_ok = (
                    ex_bbox is None
                    or (
                        ex_bbox[0] <= box.lat_min + 0.05
                        and ex_bbox[1] <= box.lon_min + 0.05
                        and ex_bbox[2] >= box.lat_max - 0.05
                        and ex_bbox[3] >= box.lon_max - 0.05
                    )
                )
                if vars_ok and bbox_ok:
                    deltas, needs_rebuild = compute_missing_zarr_windows(
                        s_dt,
                        e_dt,
                        coverage=cov,
                        freq=cov.freq or "1h",
                    )
                    if not needs_rebuild and not deltas:
                        logger.info("Yearly ERA5 Zarr already covers requested period: %s", existing_zarr_path)
                        return existing_zarr_path
                    if not needs_rebuild and len(deltas) == 1:
                        s_dt, e_dt = deltas[0]
                        s_str = s_dt.strftime("%Y%m%d")
                        e_str = e_dt.strftime("%Y%m%d")
                        append_existing_zarr = True
                    else:
                        zarr_needs_rebuild = True
                else:
                    zarr_needs_rebuild = True

        effective_data_format = (data_format or self.data_format or "netcdf4").lower().strip()
        effective_chunking = chunking or self.chunking
        effective_stream = stream or self.stream
        effective_cds_arco_url = cds_arco_url or self.cds_arco_url

        n_days_total = max(1, (e_dt - s_dt).days + 1)
        is_multi_chunk = n_days_total > max(1, int(chunk_days))
        use_cache = bool(save_zarr or is_multi_chunk)
        cache = (
            self.create_cache(
                self.output_dir,
                request_params={
                    "start_date": s_dt.isoformat(),
                    "end_date": e_dt.isoformat(),
                    "bbox": box,
                    "variables": list(norm_vars) if isinstance(norm_vars, list) else norm_vars,
                    "levels": list(levels) if levels is not None else None,
                    "chosen": chosen,
                    "allow_legacy": allow_legacy,
                    "data_format": effective_data_format,
                    "chunking": effective_chunking,
                    "stream": effective_stream,
                    "cds_arco_url": effective_cds_arco_url,
                    "arco_url": self.arco_url,
                    "harmonize": bool(harmonize),
                    "regrid_wave": bool(regrid_wave),
                    "save_zarr": bool(save_zarr),
                    "zarr_name": zarr_name,
                    "chunk_days": int(chunk_days),
                },
                resume=resume,
                overwrite=overwrite,
            )
            if use_cache
            else None
        )

        if cache is not None:
            if save_zarr and not zarr_needs_rebuild and not append_existing_zarr and cache.is_done("zarr_output"):
                marker_path = cache.get_path("zarr_output")
                if marker_path is not None and marker_path.is_file():
                    target_zarr = Path(marker_path.read_text(encoding="utf-8").strip())
                    if target_zarr.exists():
                        cache.record_hit("zarr_output")
                        if not keep_cache:
                            cache.cleanup(keep_on_failure=True)
                        return target_zarr
            elif not save_zarr and cache.is_done("dataset"):
                cache.record_hit("dataset")
                with cache.load_dataset("dataset") as ds_cached:
                    loaded_ds = ds_cached.load()
                if not keep_cache:
                    cache.cleanup(keep_on_failure=True)
                return loaded_ds

        progress_source = "era5_arco" if chosen in ("google_arco", "cds_arco", "cascade") else "era5"
        total_steps = 2 if save_zarr else 1

        def _build_target_chunks(ds_obj: xr.Dataset) -> Dict[str, int]:
            t_chunks: Dict[str, int] = {}
            if "time" in ds_obj.dims:
                t_chunks["time"] = min(24, max(1, ds_obj.sizes["time"]))
            if "lat" in ds_obj.dims:
                t_chunks["lat"] = min(256, max(1, ds_obj.sizes["lat"]))
            if "lon" in ds_obj.dims:
                t_chunks["lon"] = min(256, max(1, ds_obj.sizes["lon"]))
            if "level" in ds_obj.dims:
                t_chunks["level"] = max(1, ds_obj.sizes["level"])
            return t_chunks

        def _clear_encodings(ds_obj: xr.Dataset) -> None:
            for var in ds_obj.variables:
                ds_obj[var].encoding.clear()

        def _finalize_zarr(ds_slice: xr.Dataset, pbar: Any) -> Path:
            pbar.set_postfix(phase="writing Zarr")
            zarr_path = self.output_dir / effective_zarr_name
            clipped = self._clip_and_standardize_output(ds_slice, box, s_dt, e_dt)
            chunked: Optional[xr.Dataset] = None
            has_existing = bool(append_existing_zarr and zarr_path.exists() and any(zarr_path.iterdir()))

            if has_existing and (len(clipped.data_vars) == 0 or "time" not in clipped.dims):
                logger.debug(
                    "Skipping append_to_zarr for %s: no time-varying variables remain to append.",
                    zarr_path.name,
                )
            else:
                target_chunks = _build_target_chunks(clipped)
                chunked = clipped.chunk(target_chunks) if target_chunks else clipped
                _clear_encodings(chunked)

                if has_existing:
                    append_to_zarr(chunked, zarr_path, append_dim="time", chunks=target_chunks)
                else:
                    atomic_write_zarr(chunked, zarr_path, mode="w", zarr_format=3, consolidated=False)

            if chunked is not None and chunked is not clipped:
                chunked.close()
            clipped.close()
            ds_slice.close()
            del clipped, ds_slice, chunked
            gc.collect()
            stale_staging = zarr_path.parent / f".{zarr_path.name}.staging.zarr"
            if stale_staging.exists():
                shutil.rmtree(stale_staging, ignore_errors=True)

            if cache is not None:
                cache.save_bytes("zarr_output", str(zarr_path).encode("utf-8"), suffix=".txt")
                if not keep_cache:
                    cache.cleanup(keep_on_failure=True)
            pbar.update(1)
            return zarr_path

        def _extract_arco_to_zarr_checkpointed(
            backend: Literal["google_arco", "cds_arco"],
            pbar: Any,
        ) -> Path:
            ckpt_windows = (
                _build_checkpoint_windows(s_dt, e_dt, checkpoint_days)
                if checkpoint_days is not None
                else [(s_dt, e_dt)]
            )

            def _call_google_arco_slice(
                win_start: pd.Timestamp,
                win_end: pd.Timestamp,
                *,
                exclude_static: bool = False,
            ) -> xr.Dataset:
                call_kwargs: Dict[str, Any] = {
                    "bbox": box,
                    "start_date": win_start,
                    "end_date": win_end,
                    "variables": None if norm_vars == "all" else norm_vars,
                    "levels": levels,
                    "harmonize": harmonize,
                }
                if exclude_static:
                    try:
                        sig = inspect.signature(self._extract_google_arco_slice)
                        accepts_exclude = (
                            "exclude_static" in sig.parameters
                            or any(
                                p.kind == inspect.Parameter.VAR_KEYWORD
                                for p in sig.parameters.values()
                            )
                        )
                    except (TypeError, ValueError):
                        accepts_exclude = True
                    if accepts_exclude:
                        call_kwargs["exclude_static"] = True
                return self._extract_google_arco_slice(**call_kwargs)

            if len(ckpt_windows) <= 1:
                single_zarr_path = self.output_dir / effective_zarr_name
                has_existing_single = bool(
                    append_existing_zarr
                    and single_zarr_path.exists()
                    and any(single_zarr_path.iterdir())
                )
                if backend == "google_arco":
                    ds_single = _call_google_arco_slice(
                        s_dt,
                        e_dt,
                        exclude_static=has_existing_single,
                    )
                else:
                    ds_single = self._extract_cds_arco_slice(
                        bbox=box,
                        start_date=s_dt,
                        end_date=e_dt,
                        variables=None if norm_vars == "all" else norm_vars,
                        levels=levels,
                        stream=effective_stream,
                        chunking=effective_chunking,
                        url=effective_cds_arco_url,
                        cds_key=cds_key or self.cds_key,
                        harmonize=harmonize,
                        regrid_wave=regrid_wave,
                    )
                pbar.update(1)
                return _finalize_zarr(ds_single, pbar)

            zarr_path = self.output_dir / effective_zarr_name
            staging_path = zarr_path.parent / f".{zarr_path.name}.staging.zarr"
            is_appending_final = bool(
                append_existing_zarr and zarr_path.exists() and any(zarr_path.iterdir())
            )
            if overwrite or not resume:
                if staging_path.exists():
                    shutil.rmtree(staging_path, ignore_errors=True)

            write_path = zarr_path if is_appending_final else staging_path
            written_initial = is_appending_final

            def _promote_staging() -> None:
                if not staging_path.exists():
                    return
                backup_path: Optional[Path] = None
                try:
                    if zarr_path.exists():
                        backup_path = zarr_path.parent / f".{zarr_path.name}.{uuid.uuid4().hex}.bak.zarr"
                        os.replace(zarr_path, backup_path)
                    os.replace(staging_path, zarr_path)
                except BaseException:
                    if backup_path is not None and backup_path.exists() and not zarr_path.exists():
                        try:
                            os.replace(backup_path, zarr_path)
                        except OSError:
                            pass
                    raise
                if backup_path is not None and backup_path.exists():
                    shutil.rmtree(backup_path, ignore_errors=True)

            def _staging_vars_compatible(stg_vars: Set[str]) -> bool:
                if norm_vars is None or norm_vars == "all" or (isinstance(norm_vars, list) and "all" in norm_vars):
                    return True
                for req_v in norm_vars:
                    if harmonize:
                        expected_canon = canonicalize_era5_variable(req_v)
                        alt_geopot = expected_canon == "geopotential" and (
                            "surface_geopotential" in stg_vars or "geopotential_at_surface" in stg_vars
                        )
                        if expected_canon not in stg_vars and not alt_geopot:
                            return False
                    else:
                        cands = list(get_era5_variable_candidates(req_v))
                        if req_v in ("geopotential", "z"):
                            cands.extend(["surface_geopotential", "geopotential_at_surface"])
                        elif req_v in ("geopotential_at_surface", "surface_geopotential", "orography_geopotential"):
                            cands.extend(["geopotential_at_surface", "surface_geopotential"])
                        if not any(c in stg_vars for c in cands):
                            return False
                return True

            if not is_appending_final and resume and not overwrite and staging_path.exists():
                stg_cov = inspect_zarr_coverage(staging_path, expected_freq="1h")
                stg_ok = False
                if stg_cov is not None:
                    stg_min, stg_max, stg_vars, stg_bbox = stg_cov
                    bounds_ok = stg_min >= s_dt and stg_max <= e_dt
                    bbox_ok_stg = (
                        stg_bbox is None
                        or (
                            stg_bbox[0] <= box.lat_min + 0.05
                            and stg_bbox[1] <= box.lon_min + 0.05
                            and stg_bbox[2] >= box.lat_max - 0.05
                            and stg_bbox[3] >= box.lon_max - 0.05
                        )
                    )
                    vars_ok_stg = _staging_vars_compatible(stg_vars)
                    if bounds_ok and bbox_ok_stg and vars_ok_stg:
                        stg_deltas, stg_needs_rebuild = compute_missing_zarr_windows(
                            s_dt,
                            e_dt,
                            coverage=stg_cov,
                            freq=stg_cov.freq or "1h",
                        )
                        if not stg_needs_rebuild and not stg_deltas:
                            _promote_staging()
                            if cache is not None:
                                cache.save_bytes("zarr_output", str(zarr_path).encode("utf-8"), suffix=".txt")
                                if not keep_cache:
                                    cache.cleanup(keep_on_failure=True)
                            pbar.update(pbar.total or 1)
                            return zarr_path
                        if not stg_needs_rebuild and len(stg_deltas) == 1:
                            ckpt_windows = (
                                _build_checkpoint_windows(stg_deltas[0][0], stg_deltas[0][1], checkpoint_days)
                                if checkpoint_days is not None
                                else [stg_deltas[0]]
                            )
                            written_initial = True
                            stg_ok = True
                            logger.info(
                                "Resuming ERA5 %s checkpointed extraction from staging store %s "
                                "(%d remaining window(s): %s -> %s).",
                                backend,
                                staging_path.name,
                                len(ckpt_windows),
                                stg_deltas[0][0].strftime("%Y-%m-%d %H:%M"),
                                stg_deltas[0][1].strftime("%Y-%m-%d %H:%M"),
                            )
                if not stg_ok:
                    logger.warning(
                        "Removing incompatible or gapped ERA5 staging store %s and rebuilding from scratch.",
                        staging_path.name,
                    )
                    shutil.rmtree(staging_path, ignore_errors=True)

            total_ckpts = len(ckpt_windows)
            pbar.total = total_ckpts
            pbar.refresh()

            try:
                for ckpt_idx, (w_start, w_end) in enumerate(ckpt_windows, start=1):
                    t_ckpt0 = time.monotonic()
                    is_append_step = written_initial
                    stop_static_only = False
                    pbar.set_postfix(
                        phase="checkpoint",
                        backend=backend,
                        window=f"{ckpt_idx}/{total_ckpts}",
                    )

                    ds_win: Optional[xr.Dataset] = None
                    clipped_win: Optional[xr.Dataset] = None
                    chunked_win: Optional[xr.Dataset] = None
                    try:
                        if backend == "google_arco":
                            ds_win = _call_google_arco_slice(
                                w_start,
                                w_end,
                                exclude_static=is_append_step,
                            )
                        else:
                            ds_win = self._extract_cds_arco_slice(
                                bbox=box,
                                start_date=w_start,
                                end_date=w_end,
                                variables=None if norm_vars == "all" else norm_vars,
                                levels=levels,
                                stream=effective_stream,
                                chunking=effective_chunking,
                                url=effective_cds_arco_url,
                                cds_key=cds_key or self.cds_key,
                                harmonize=harmonize,
                                regrid_wave=regrid_wave,
                            )

                        clipped_win = self._clip_and_standardize_output(ds_win, box, w_start, w_end)
                        has_time_dim = "time" in clipped_win.dims
                        has_data_vars = len(clipped_win.data_vars) > 0

                        if not has_time_dim:
                            if not has_data_vars:
                                if is_append_step:
                                    logger.debug(
                                        "ERA5 %s checkpoint %d/%d [%s -> %s]: no time-varying variables remain after excluding static fields; stopping.",
                                        backend,
                                        ckpt_idx,
                                        total_ckpts,
                                        w_start.strftime("%Y-%m-%d %H:%M"),
                                        w_end.strftime("%Y-%m-%d %H:%M"),
                                    )
                                    stop_static_only = True
                                else:
                                    logger.warning(
                                        "ERA5 %s checkpoint %d/%d [%s -> %s] returned 0 timesteps; skipping.",
                                        backend,
                                        ckpt_idx,
                                        total_ckpts,
                                        w_start.strftime("%Y-%m-%d %H:%M"),
                                        w_end.strftime("%Y-%m-%d %H:%M"),
                                    )
                            else:
                                if not is_append_step:
                                    target_chunks = _build_target_chunks(clipped_win)
                                    chunked_win = clipped_win.chunk(target_chunks) if target_chunks else clipped_win
                                    _clear_encodings(chunked_win)
                                    atomic_write_zarr(
                                        chunked_win,
                                        write_path,
                                        mode="w",
                                        zarr_format=3,
                                        consolidated=False,
                                    )
                                    written_initial = True
                                else:
                                    logger.debug(
                                        "ERA5 %s checkpoint %d/%d [%s -> %s]: static-only dataset has no time axis to append; stopping.",
                                        backend,
                                        ckpt_idx,
                                        total_ckpts,
                                        w_start.strftime("%Y-%m-%d %H:%M"),
                                        w_end.strftime("%Y-%m-%d %H:%M"),
                                    )
                                stop_static_only = True
                        elif clipped_win.sizes.get("time", 0) == 0:
                            logger.warning(
                                "ERA5 %s checkpoint %d/%d [%s -> %s] returned 0 timesteps; skipping.",
                                backend,
                                ckpt_idx,
                                total_ckpts,
                                w_start.strftime("%Y-%m-%d %H:%M"),
                                w_end.strftime("%Y-%m-%d %H:%M"),
                            )
                        else:
                            target_chunks = _build_target_chunks(clipped_win)
                            chunked_win = clipped_win.chunk(target_chunks) if target_chunks else clipped_win
                            _clear_encodings(chunked_win)

                            if is_append_step:
                                append_to_zarr(chunked_win, write_path, append_dim="time", chunks=target_chunks)
                            else:
                                atomic_write_zarr(
                                    chunked_win,
                                    write_path,
                                    mode="w",
                                    zarr_format=3,
                                    consolidated=False,
                                )
                                written_initial = True
                    finally:
                        if chunked_win is not None and chunked_win is not clipped_win:
                            chunked_win.close()
                        if clipped_win is not None:
                            clipped_win.close()
                        if ds_win is not None:
                            ds_win.close()
                        del chunked_win, clipped_win, ds_win
                        gc.collect()

                    elapsed_s = time.monotonic() - t_ckpt0
                    rss_mb = get_process_rss_mb()
                    rss_str = f"{rss_mb:.1f} MB" if rss_mb is not None else "unavailable"
                    logger.info(
                        "ERA5 %s checkpoint %d/%d [%s -> %s] written to %s in %.2fs (RSS: %s)",
                        backend,
                        ckpt_idx,
                        total_ckpts,
                        w_start.strftime("%Y-%m-%d %H:%M"),
                        w_end.strftime("%Y-%m-%d %H:%M"),
                        write_path.name,
                        elapsed_s,
                        rss_str,
                    )
                    if stop_static_only:
                        pbar.update(total_ckpts - ckpt_idx + 1)
                        break
                    pbar.update(1)
            except BaseException:
                if not is_appending_final and staging_path.exists():
                    if resume and written_initial:
                        logger.info(
                            "Preserving ERA5 staging store %s for resume.",
                            staging_path.name,
                        )
                    else:
                        shutil.rmtree(staging_path, ignore_errors=True)
                raise

            if not written_initial:
                if not is_appending_final and staging_path.exists():
                    shutil.rmtree(staging_path, ignore_errors=True)
                raise RuntimeError(
                    f"No ERA5 timesteps fell within requested period [{s_dt}, {e_dt}] for {zarr_path.name}."
                )

            if not is_appending_final and staging_path.exists():
                _promote_staging()

            if cache is not None:
                cache.save_bytes("zarr_output", str(zarr_path).encode("utf-8"), suffix=".txt")
                if not keep_cache:
                    cache.cleanup(keep_on_failure=True)
            return zarr_path

        def _stream_legacy_files_to_zarr(
            downloaded_files: Sequence[Union[str, Path]],
            fmt_name: str,
            pbar: Any,
        ) -> Path:
            pbar.set_postfix(phase="writing Zarr")
            zarr_path = self.output_dir / effective_zarr_name
            is_nc_files = bool(downloaded_files) and all(
                str(p).lower().endswith((".nc", ".nc4")) or (Path(p).is_file() and zipfile.is_zipfile(p))
                for p in downloaded_files
            )
            opener = open_era5_netcdf if (fmt_name in ("netcdf4", "netcdf", "nc") or is_nc_files) else open_era5_grib

            if len(downloaded_files) == 1 and not (append_existing_zarr and zarr_path.exists()):
                with opener(downloaded_files, harmonize=harmonize) as raw_ds:
                    combined_ds = self._clip_and_standardize_output(raw_ds, box, s_dt, e_dt)
                    _clear_encodings(combined_ds)
                    target_chunks = _build_target_chunks(combined_ds)
                    chunked = combined_ds.chunk(target_chunks)
                    _clear_encodings(chunked)
                    atomic_write_zarr(chunked, zarr_path, mode="w", zarr_format=3, consolidated=False)
                    chunked.close()
                    combined_ds.close()
                gc.collect()
            else:
                # Inspect each downloaded file lazily and partition by variable-signature stream
                # so single and pressure streams are merged per temporal window before append_to_zarr.
                stream_groups: Dict[Tuple[str, ...], List[Tuple[pd.Timestamp, pd.Timestamp, Path]]] = {}
                for chunk_file in downloaded_files:
                    cf_path = Path(chunk_file)
                    with opener([cf_path], harmonize=harmonize) as ds_meta:
                        sig = tuple(sorted(str(v) for v in ds_meta.data_vars if v != "spatial_ref"))
                        if "time" in ds_meta.coords and ds_meta.sizes.get("time", 0) > 0:
                            t_arr = pd.to_datetime(ds_meta["time"].values)
                            t_lo = pd.Timestamp(t_arr.min())
                            t_hi = pd.Timestamp(t_arr.max())
                        else:
                            t_lo, t_hi = s_dt, e_dt
                    stream_groups.setdefault(sig, []).append((t_lo, t_hi, cf_path))

                # Build unified chronological windows from all file boundaries
                boundary_starts = sorted({t_lo for entries in stream_groups.values() for t_lo, _, _ in entries})
                if len(stream_groups) <= 1:
                    # Single stream: each file is a chronological chunk
                    single_entries = sorted(next(iter(stream_groups.values())), key=lambda x: x[0])
                    write_target = zarr_path if (append_existing_zarr and zarr_path.exists()) else (
                        zarr_path.parent / f"{zarr_path.name}.{uuid.uuid4().hex}.tmp.zarr"
                    )
                    is_staged = write_target != zarr_path
                    backup_zarr: Optional[Path] = None
                    try:
                        for _, _, cf_path in single_entries:
                            with opener([cf_path], harmonize=harmonize) as ds_raw:
                                ds_chunk = self._clip_and_standardize_output(ds_raw, box, s_dt, e_dt)
                                if ds_chunk.sizes.get("time", 0) == 0:
                                    ds_chunk.close()
                                    continue
                                _clear_encodings(ds_chunk)
                                target_chunks = _build_target_chunks(ds_chunk)
                                append_to_zarr(ds_chunk, write_target, append_dim="time", chunks=target_chunks)
                                ds_chunk.close()
                            gc.collect()
                        if is_staged:
                            if not write_target.exists():
                                raise RuntimeError(
                                    f"No ERA5 timesteps fell within requested period [{s_dt}, {e_dt}] for {zarr_path.name}."
                                )
                            if zarr_path.exists():
                                backup_zarr = zarr_path.parent / f"{zarr_path.name}.{uuid.uuid4().hex}.bak.zarr"
                                os.replace(zarr_path, backup_zarr)
                            os.replace(write_target, zarr_path)
                            if backup_zarr is not None and backup_zarr.exists():
                                shutil.rmtree(backup_zarr, ignore_errors=True)
                    except BaseException:
                        if backup_zarr is not None and backup_zarr.exists() and not zarr_path.exists():
                            os.replace(backup_zarr, zarr_path)
                        if is_staged and write_target.exists():
                            shutil.rmtree(write_target, ignore_errors=True)
                        raise
                else:
                    # Multi-stream (e.g., single + pressure): merge matching time windows
                    all_day_starts = sorted(
                        {
                            pd.Timestamp(t).floor("D")
                            for entries in stream_groups.values()
                            for t_lo, t_hi, _ in entries
                            for t in pd.date_range(t_lo.floor("D"), t_hi.floor("D"), freq="D")
                        }
                    )
                    if not all_day_starts:
                        all_day_starts = boundary_starts

                    write_target = zarr_path if (append_existing_zarr and zarr_path.exists()) else (
                        zarr_path.parent / f"{zarr_path.name}.{uuid.uuid4().hex}.tmp.zarr"
                    )
                    is_staged = write_target != zarr_path
                    backup_zarr = None
                    try:
                        for day_start in all_day_starts:
                            w_lo = max(s_dt, day_start)
                            w_hi = min(e_dt, day_start + pd.Timedelta(hours=23, minutes=59, seconds=59))
                            if w_lo > w_hi:
                                continue
                            raw_opened_parts: List[xr.Dataset] = []
                            opened_parts: List[xr.Dataset] = []
                            try:
                                for entries in stream_groups.values():
                                    overlapping = [p for t_lo, t_hi, p in entries if t_lo <= w_hi and t_hi >= w_lo]
                                    if not overlapping:
                                        continue
                                    raw_part = opener(overlapping, harmonize=harmonize)
                                    raw_opened_parts.append(raw_part)
                                    ds_part = self._clip_and_standardize_output(raw_part, box, w_lo, w_hi)
                                    if ds_part.sizes.get("time", 0) > 0:
                                        opened_parts.append(ds_part)
                                    else:
                                        ds_part.close()
                                if not opened_parts:
                                    continue
                                if len(opened_parts) > 1:
                                    opened_parts = _disambiguate_single_vs_pressure_geopotential(opened_parts)
                                merged_win = (
                                    opened_parts[0]
                                    if len(opened_parts) == 1
                                    else xr.merge(opened_parts, compat="override")
                                )
                                _clear_encodings(merged_win)
                                target_chunks = _build_target_chunks(merged_win)
                                append_to_zarr(merged_win, write_target, append_dim="time", chunks=target_chunks)
                                merged_win.close()
                            finally:
                                for p_ds in opened_parts:
                                    p_ds.close()
                                for raw_ds_part in raw_opened_parts:
                                    raw_ds_part.close()
                            gc.collect()

                        if is_staged:
                            if not write_target.exists():
                                raise RuntimeError(
                                    f"No ERA5 timesteps fell within requested period [{s_dt}, {e_dt}] for {zarr_path.name}."
                                )
                            if zarr_path.exists():
                                backup_zarr = zarr_path.parent / f"{zarr_path.name}.{uuid.uuid4().hex}.bak.zarr"
                                os.replace(zarr_path, backup_zarr)
                            os.replace(write_target, zarr_path)
                            if backup_zarr is not None and backup_zarr.exists():
                                shutil.rmtree(backup_zarr, ignore_errors=True)
                    except BaseException:
                        if backup_zarr is not None and backup_zarr.exists() and not zarr_path.exists():
                            os.replace(backup_zarr, zarr_path)
                        if is_staged and write_target.exists():
                            shutil.rmtree(write_target, ignore_errors=True)
                        raise

            stale_staging = zarr_path.parent / f".{zarr_path.name}.staging.zarr"
            if stale_staging.exists():
                shutil.rmtree(stale_staging, ignore_errors=True)

            if cache is not None:
                cache.save_bytes("zarr_output", str(zarr_path).encode("utf-8"), suffix=".txt")
                if not keep_cache:
                    cache.cleanup(keep_on_failure=True)
            pbar.update(1)
            return zarr_path

        def _finalize_dataset(ds_slice: xr.Dataset) -> xr.Dataset:
            out = self._clip_and_standardize_output(ds_slice, box, s_dt, e_dt)
            if cache is not None:
                cache.save_dataset("dataset", out, fmt="netcdf")
                if not keep_cache:
                    cache.cleanup(keep_on_failure=True)
            return out

        with make_progress_bar(
            total=total_steps,
            source=progress_source,
            unit="chunk",
            show_progress=show_progress,
        ) as pbar:
            pbar.set_postfix(phase="queued")

            # 0. Priority Cascade: Google ARCO -> (CDS Legacy if allowed) -> CDS ARCO
            if chosen == "cascade":
                logger.info(
                    "Executing ERA5 extraction via Priority Cascade (allow_legacy=%s)...",
                    allow_legacy,
                )
                arco_available = False
                try:
                    arco_available = self.check_google_arco_availability(
                        start_date=s_dt,
                        end_date=e_dt,
                        variables=None if norm_vars == "all" else norm_vars,
                        bbox=box,
                    )
                except Exception as check_err:
                    logger.info("Google ARCO availability check encountered error: %s", check_err)
                    arco_available = False

                if arco_available:
                    try:
                        logger.info("Priority cascade [1]: Extracting from Google Cloud ARCO...")
                        pbar.set_postfix(phase="downloading", backend="google_arco")
                        if save_zarr:
                            return _extract_arco_to_zarr_checkpointed("google_arco", pbar)
                        ds_slice = self._extract_google_arco_slice(
                            bbox=box,
                            start_date=s_dt,
                            end_date=e_dt,
                            variables=None if norm_vars == "all" else norm_vars,
                            levels=levels,
                            harmonize=harmonize,
                        )
                        pbar.update(1)
                        return _finalize_dataset(ds_slice)
                    except Exception as arco_err:
                        logger.warning(
                            "Google ARCO extraction failed despite availability check: %s. Falling back...",
                            arco_err,
                        )
                        if save_zarr and append_existing_zarr:
                            cascade_zarr = self.output_dir / effective_zarr_name
                            cov_after = inspect_zarr_coverage(cascade_zarr, expected_freq="1h")
                            if cov_after is not None:
                                rem_deltas, rem_rebuild = compute_missing_zarr_windows(
                                    s_dt,
                                    e_dt,
                                    coverage=cov_after,
                                    freq=cov_after.freq or "1h",
                                )
                                if not rem_rebuild and not rem_deltas:
                                    return cascade_zarr
                                if not rem_rebuild and len(rem_deltas) == 1:
                                    s_dt, e_dt = rem_deltas[0]
                                    s_str = s_dt.strftime("%Y%m%d")
                                    e_str = e_dt.strftime("%Y%m%d")
                else:
                    logger.info(
                        "Google ARCO ERA5 is unavailable or lagging for requested range [%s, %s].",
                        s_str,
                        e_str,
                    )

                cds_legacy_err_msg = "skipped (use_legacy=False)"
                if allow_legacy:
                    try:
                        logger.info("Priority cascade [2]: Attempting CDS Legacy API extraction (format: %s)...", effective_data_format)
                        pbar.set_postfix(phase="downloading", backend="cds_legacy")
                        downloaded = self._extract_cds_legacy_slice(
                            bbox=box,
                            start_date=s_dt,
                            end_date=e_dt,
                            variables=None if norm_vars == "all" else norm_vars,
                            levels=levels,
                            n_days_per_chunk=chunk_days,
                            data_format=effective_data_format,
                            cds_key=cds_key or self.cds_key,
                            cds_url=cds_url or self.cds_url,
                        )
                        if save_zarr:
                            pbar.update(1)
                            return _stream_legacy_files_to_zarr(downloaded, effective_data_format, pbar)

                        is_nc = bool(downloaded) and all(
                            str(p).lower().endswith((".nc", ".nc4")) or (Path(p).is_file() and zipfile.is_zipfile(p))
                            for p in downloaded
                        )
                        if effective_data_format in ("netcdf4", "netcdf", "nc") or is_nc:
                            combined = open_era5_netcdf(downloaded, harmonize=harmonize)
                        else:
                            combined = open_era5_grib(downloaded, harmonize=harmonize)
                        pbar.update(1)
                        return _finalize_dataset(combined)
                    except Exception as legacy_err:
                        cds_legacy_err_msg = str(legacy_err)
                        logger.warning(
                            "CDS Legacy API extraction failed: %s. Falling back to CDS ARCO...",
                            legacy_err,
                        )

                try:
                    logger.info("Priority cascade [3]: Attempting CDS ARCO Zarr extraction...")
                    pbar.set_postfix(phase="downloading", backend="cds_arco")
                    if save_zarr:
                        if not append_existing_zarr:
                            cascade_zarr = self.output_dir / effective_zarr_name
                            stale_google_staging = cascade_zarr.parent / f".{cascade_zarr.name}.staging.zarr"
                            if stale_google_staging.exists():
                                shutil.rmtree(stale_google_staging, ignore_errors=True)
                        return _extract_arco_to_zarr_checkpointed("cds_arco", pbar)
                    ds_slice = self._extract_cds_arco_slice(
                        bbox=box,
                        start_date=s_dt,
                        end_date=e_dt,
                        variables=None if norm_vars == "all" else norm_vars,
                        levels=levels,
                        stream=effective_stream,
                        chunking=effective_chunking,
                        url=effective_cds_arco_url,
                        cds_key=cds_key or self.cds_key,
                        harmonize=harmonize,
                        regrid_wave=regrid_wave,
                    )
                    pbar.update(1)
                    return _finalize_dataset(ds_slice)
                except Exception as arco_err:
                    if cache is not None:
                        cache.mark_failed("cascade", arco_err)
                    logger.error(
                        "All ERA5 backends in priority cascade failed. Google ARCO: unavailable; CDS Legacy: %s; CDS ARCO: %s",
                        cds_legacy_err_msg,
                        arco_err,
                    )
                    raise RuntimeError(
                        f"All ERA5 extraction backends failed in priority cascade. "
                        f"Google ARCO: unavailable or failed; "
                        f"CDS Legacy: {cds_legacy_err_msg}; "
                        f"CDS ARCO: {arco_err}"
                    ) from arco_err

            # 1. CDS ARCO Backend
            if chosen == "cds_arco":
                logger.info("Executing ERA5 extraction via CDS ARCO Zarr backend...")
                pbar.set_postfix(phase="downloading", backend="cds_arco")
                try:
                    if save_zarr:
                        return _extract_arco_to_zarr_checkpointed("cds_arco", pbar)
                    ds_slice = self._extract_cds_arco_slice(
                        bbox=box,
                        start_date=s_dt,
                        end_date=e_dt,
                        variables=None if norm_vars == "all" else norm_vars,
                        levels=levels,
                        stream=effective_stream,
                        chunking=effective_chunking,
                        url=effective_cds_arco_url,
                        cds_key=cds_key or self.cds_key,
                        harmonize=harmonize,
                        regrid_wave=regrid_wave,
                    )
                    pbar.update(1)
                    return _finalize_dataset(ds_slice)
                except Exception as err:
                    if cache is not None:
                        cache.mark_failed("cds_arco", err)
                    raise

            # 2. Google ARCO Backend
            if chosen == "google_arco":
                logger.info("Executing ERA5 extraction via Google Cloud ARCO backend...")
                pbar.set_postfix(phase="downloading", backend="google_arco")
                try:
                    if save_zarr:
                        return _extract_arco_to_zarr_checkpointed("google_arco", pbar)
                    ds_slice = self._extract_google_arco_slice(
                        bbox=box,
                        start_date=s_dt,
                        end_date=e_dt,
                        variables=None if norm_vars == "all" else norm_vars,
                        levels=levels,
                        harmonize=harmonize,
                    )
                    pbar.update(1)
                    return _finalize_dataset(ds_slice)
                except Exception as err:
                    if cache is not None:
                        cache.mark_failed("google_arco", err)
                    raise

            # 3. Legacy CDS API Backend
            logger.info("Executing ERA5 extraction via legacy CDS API backend (format: %s)...", effective_data_format)
            pbar.set_postfix(phase="downloading", backend="cds_legacy")
            try:
                downloaded = self._extract_cds_legacy_slice(
                    bbox=box,
                    start_date=s_dt,
                    end_date=e_dt,
                    variables=None if norm_vars == "all" else norm_vars,
                    levels=levels,
                    n_days_per_chunk=chunk_days,
                    data_format=effective_data_format,
                    cds_key=cds_key or self.cds_key,
                    cds_url=cds_url or self.cds_url,
                )
                if save_zarr:
                    pbar.update(1)
                    return _stream_legacy_files_to_zarr(downloaded, effective_data_format, pbar)

                is_nc = bool(downloaded) and all(
                    str(p).lower().endswith((".nc", ".nc4")) or (Path(p).is_file() and zipfile.is_zipfile(p))
                    for p in downloaded
                )
                if effective_data_format in ("netcdf4", "netcdf", "nc") or is_nc:
                    combined = open_era5_netcdf(downloaded, harmonize=harmonize)
                else:
                    combined = open_era5_grib(downloaded, harmonize=harmonize)
                pbar.update(1)
                return _finalize_dataset(combined)
            except Exception as err:
                if cache is not None:
                    cache.mark_failed("legacy", err)
                raise RuntimeError(
                    f"Failed to extract legacy ERA5 files in {self.output_dir}: {err}"
                ) from err
