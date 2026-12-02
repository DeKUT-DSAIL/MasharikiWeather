"""
MasharikiWeather Unified Satellite Observation Extraction Package.

Provides canonical point-query interfaces for:
1. NASA POWER (Solar Irradiance and Surface Meteorology)
2. EU JRC PVGIS (Photovoltaic and Solar Radiation Simulations)
3. EUMETSAT CM SAF SARAH-3 (Surface Solar Radiation Data Set - Heliosat)
4. EUMETSAT LSA SAF / LANDSAF (Land Surface Analysis, DSSF, LST, Albedo)
5. Copernicus Sentinel-5P TROPOMI (Tropospheric Atmospheric Composition & Trace Gases)
"""

from __future__ import annotations

from .extractor import SatelliteExtractor
from .landsaf import LANDSAF, LANDSAF_PRODUCTS
from .nasa_power import NASA_POWER_CATALOG, NASA_POWER_PARAMETERS, NASAPower
from .pvgis import PVGIS, PVGIS_DATABASES, PVGIS_RADIATION_VARS
from .sarah3 import SARAH3, SARAH3_PARAMETERS
from .tropomi import TROPOMI, TROPOMI_PRODUCTS

__all__ = [
    "LANDSAF",
    "LANDSAF_PRODUCTS",
    "NASAPower",
    "NASA_POWER_CATALOG",
    "NASA_POWER_PARAMETERS",
    "PVGIS",
    "PVGIS_DATABASES",
    "PVGIS_RADIATION_VARS",
    "SARAH3",
    "SARAH3_PARAMETERS",
    "SatelliteExtractor",
    "TROPOMI",
    "TROPOMI_PRODUCTS",
]
