"""
MasharikiWeather Extraction Package.

Unified data extraction engines and API wrappers across meteorological,
satellite, reanalysis, and static spatial priors for Africa.
"""

from __future__ import annotations

import importlib
from typing import Any, FrozenSet, List

__all__ = [
    "apis",
    "pipelines",
    "extract_stations",
    "extract_gridded",
    "pull_station_data",
    "pull_gridded_data",
    "pull_weather_data",
    "SOURCE_SUPPORTED_VARIABLES",
    "CredentialsManager",
    "CredentialsError",
    "get_credentials",
    "SpatialBoundingBox",
    "TemporalRange",
    "AFRICA_BBOX",
    "EAST_AFRICA_BBOX",
    "EASTERN_AFRICA_BBOX",
    "EAST_AFRICA_COUNTRIES",
    "EASTERN_AFRICA_COUNTRIES",
    "is_eastern_africa_country",
    "parse_spatial_bbox",
    "KENYA_BBOX",
    "ERA5Extractor",
    "CDSInSituExtractor",
    "TAHMOExtractor",
    "IMERGExtractor",
    "GHCNExtractor",
    "ReanalysisExtractor",
    "SatelliteExtractor",
    "SourceRegistry",
    "SourceSpec",
    "register_source",
    "PathResolver",
    "defs",
    "build_mashariki_definitions",
    "materialize_extraction",
    "ParquetStationIOManager",
    "ZarrGriddedIOManager",
    "ASSET_KEY_TAHMO",
    "ASSET_KEY_GHCN",
    "ASSET_KEY_CDS_INSITU",
    "ASSET_KEY_ERA5",
    "ASSET_KEY_IMERG",
    "get_source_asset_key",
    "tahmo_station_observations",
    "ghcn_station_observations",
    "era5_gridded_reanalysis",
    "imerg_satellite_precipitation",
    "cds_insitu_observations",
]

_PIPELINE_EXPORTS: FrozenSet[str] = frozenset(
    {
        "extract_stations",
        "extract_gridded",
        "pull_station_data",
        "pull_gridded_data",
        "pull_weather_data",
        "SOURCE_SUPPORTED_VARIABLES",
    }
)
_APIS_EXPORTS: FrozenSet[str] = frozenset(
    name for name in __all__ if name != "apis" and name != "pipelines" and name not in _PIPELINE_EXPORTS
)


def __getattr__(name: str) -> Any:
    """Lazily forward extraction package symbols to masharikiweather.extract.apis or pipelines."""
    if name == "apis":
        mod = importlib.import_module(".apis", package=__name__)
        globals()[name] = mod
        return mod
    if name == "pipelines":
        mod = importlib.import_module(".pipelines", package=__name__)
        globals()[name] = mod
        return mod
    if name in _PIPELINE_EXPORTS:
        pipe_mod = importlib.import_module(".pipelines", package=__name__)
        value = getattr(pipe_mod, name)
        globals()[name] = value
        return value
    if name in _APIS_EXPORTS:
        apis_mod = importlib.import_module(".apis", package=__name__)
        value = getattr(apis_mod, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module '{__name__}' has no attribute '{name}'")


def __dir__() -> List[str]:
    """Return public and loaded attributes for interactive discovery."""
    return sorted(set(globals().keys()) | set(__all__))
