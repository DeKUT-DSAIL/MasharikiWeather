"""
MasharikiWeather: Spatiotemporal data fusion for Africa.
"""

from __future__ import annotations

import importlib
from typing import Any, Dict, List, Optional, Tuple

__version__ = "0.3.2"
__author__ = "Teofilo Ligawa, Samuel Mbugua, James Muiru, Hilda Muthoni, Ciira wa Maina"
__authors__ = [
    "Teofilo Ligawa",
    "Samuel Mbugua",
    "James Muiru",
    "Hilda Muthoni",
    "Ciira wa Maina",
]
__affiliation__ = "Centre for Data Science and Artificial Intelligence (DSAIL), Dedan Kimathi University of Technology"

__all__ = [
    "MasharikiWeatherDataset",
    "rechunk_dataset",
    "extract_stations",
    "extract_gridded",
    "pull_station_data",
    "pull_gridded_data",
    "pull_weather_data",
    "extract",
    "AFRICA_BBOX",
    "EAST_AFRICA_BBOX",
    "EASTERN_AFRICA_BBOX",
    "EAST_AFRICA_COUNTRIES",
    "EASTERN_AFRICA_COUNTRIES",
    "SpatialBoundingBox",
    "is_eastern_africa_country",
    "parse_spatial_bbox",
]

_LAZY_IMPORTS: Dict[str, Tuple[str, Optional[str]]] = {
    "extract": (".extract", None),
    "MasharikiWeatherDataset": (".dataset", "MasharikiWeatherDataset"),
    "extract_stations": (".extract.pipelines", "extract_stations"),
    "extract_gridded": (".extract.pipelines", "extract_gridded"),
    "pull_station_data": (".extract.pipelines", "pull_station_data"),
    "pull_gridded_data": (".extract.pipelines", "pull_gridded_data"),
    "pull_weather_data": (".extract.pipelines", "pull_weather_data"),
    "AFRICA_BBOX": (".dataset", "AFRICA_BBOX"),
    "EAST_AFRICA_BBOX": (".dataset", "EAST_AFRICA_BBOX"),
    "EASTERN_AFRICA_BBOX": (".dataset", "EASTERN_AFRICA_BBOX"),
    "EAST_AFRICA_COUNTRIES": (".dataset", "EAST_AFRICA_COUNTRIES"),
    "EASTERN_AFRICA_COUNTRIES": (".dataset", "EASTERN_AFRICA_COUNTRIES"),
    "SpatialBoundingBox": (".dataset", "SpatialBoundingBox"),
    "is_eastern_africa_country": (".dataset", "is_eastern_africa_country"),
    "parse_spatial_bbox": (".dataset", "parse_spatial_bbox"),
    "rechunk_dataset": (".rechunker", "rechunk_dataset"),
}


def __getattr__(name: str) -> Any:
    """Lazily resolve top-level MasharikiWeather exports without eager heavy imports."""
    target = _LAZY_IMPORTS.get(name)
    if target is not None:
        mod_name, attr_name = target
        mod = importlib.import_module(mod_name, package=__name__)
        value = mod if attr_name is None else getattr(mod, attr_name)
        globals()[name] = value
        return value
    raise AttributeError(f"module '{__name__}' has no attribute '{name}'")


def __dir__() -> List[str]:
    """Return public and loaded attributes for interactive discovery."""
    return sorted(set(globals().keys()) | set(__all__))
