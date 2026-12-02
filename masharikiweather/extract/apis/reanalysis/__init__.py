"""
MasharikiWeather Unified Reanalysis Extraction Package.

Provides canonical interfaces for:
1. Copernicus Atmosphere Monitoring Service (CAMS) - atmospheric composition, AOD, dust, PM2.5/10.
2. NASA Modern-Era Retrospective analysis for Research and Applications, Version 2 (MERRA-2) - global aerosols and fluxes.
3. Open-Meteo High-Resolution Global Weather & Historical Reanalysis - ECMWF IFS, GFS, ICON, and ERA5.
"""

from __future__ import annotations

from .cams import (
    AQI_CATEGORIES,
    CAMS,
    CAMS_AQ_LEXICON,
    CAMS_PARAMETERS,
    DEFAULT_CAMS_AQ_VARS,
    classify_aqi,
    get_cams_metadata,
    list_cams_parameters,
)
from .common import (
    DEFAULT_CACHE_DIR,
    REGIONAL_CENTROIDS,
)
from .extractor import ReanalysisExtractor
from .merra2 import (
    MERRA2,
    MERRA2_COLLECTIONS,
    MERRA2_LEXICON,
    MERRA2_PARAMETERS,
    MERRA2_VARIABLES,
    get_merra2_metadata,
    list_merra2_collections,
    list_merra2_parameters,
)
from .open_meteo import (
    DEFAULT_OPENMETEO_VARS,
    OPEN_METEO_MODELS,
    OPENMETEO_LEXICON,
    OPENMETEO_PARAMETERS,
    WMO_WEATHER_CODES,
    OpenMeteo,
    decode_weather_code,
    get_open_meteo_metadata,
    list_open_meteo_parameters,
)

__all__ = [
    # CAMS
    "AQI_CATEGORIES",
    "CAMS",
    "CAMS_AQ_LEXICON",
    "CAMS_PARAMETERS",
    "DEFAULT_CAMS_AQ_VARS",
    "classify_aqi",
    "get_cams_metadata",
    "list_cams_parameters",
    # MERRA-2
    "MERRA2",
    "MERRA2_COLLECTIONS",
    "MERRA2_LEXICON",
    "MERRA2_PARAMETERS",
    "MERRA2_VARIABLES",
    "get_merra2_metadata",
    "list_merra2_collections",
    "list_merra2_parameters",
    # Open-Meteo
    "DEFAULT_OPENMETEO_VARS",
    "OPEN_METEO_MODELS",
    "OPENMETEO_LEXICON",
    "OPENMETEO_PARAMETERS",
    "OpenMeteo",
    "WMO_WEATHER_CODES",
    "decode_weather_code",
    "get_open_meteo_metadata",
    "list_open_meteo_parameters",
    # Deprecated Shim & Common Constants
    "DEFAULT_CACHE_DIR",
    "REGIONAL_CENTROIDS",
    "ReanalysisExtractor",
]
