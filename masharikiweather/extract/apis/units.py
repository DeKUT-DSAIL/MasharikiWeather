"""
Canonical Physical Units, Harmonization, and Conservation Layer.

Centralizes canonical meteorological and topographic variable specifications
(``VariableSpec``), physical validity bounds (``PHYSICAL_BOUNDS``), extensive
versus intensive resampling semantics (``get_aggregation_method``), sentinel
detection/masking, and vectorized unit conversions across pandas ``Series``,
pandas ``DataFrame`` (flat and 2-level MultiIndex), and xarray ``Dataset``
objects.

Mathematical Model
------------------
Every supported unit transformation is represented as an exact affine map:

.. math::

    y = a \\cdot x + b

where :math:`a \\in \\mathbb{R}` is the multiplicative scale factor and
:math:`b \\in \\mathbb{R}` is the additive offset:

- Temperature: :math:`T_{\\text{degC}} = 1 \\cdot T_{\\text{K}} - 273.15`
- Precipitation depth: :math:`P_{\\text{mm}} = 1000 \\cdot P_{\\text{m}}`
- Pressure: :math:`p_{\\text{Pa}} = 100 \\cdot p_{\\text{hPa}} = 1000 \\cdot p_{\\text{kPa}}`
- Rate-to-accumulation integration over step :math:`\\Delta t` (seconds):
  :math:`P_{\\text{mm}} = \\frac{\\Delta t}{3600} \\cdot R_{\\text{mm\\,h}^{-1}}`
- Flux-to-energy integration over step :math:`\\Delta t` (seconds):
  :math:`E_{\\text{J\\,m}^{-2}} = \\Delta t \\cdot F_{\\text{W\\,m}^{-2}}`
- Fractional humidity to percent:
  :math:`\\text{RH}_{\\%} = 100 \\cdot \\text{RH}_{[0, 1]}`
"""

from __future__ import annotations

import logging
import math
import re
from dataclasses import dataclass
from typing import Any, Dict, Literal, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import xarray as xr

logger = logging.getLogger("MasharikiWeather.Units")

AggregationMethod = Literal["mean", "sum", "min", "max", "last", "static"]

DEFAULT_SENTINEL_VALUES: Tuple[float, ...] = (-9999.9, -9999.0, -999.9)

_TRAILING_SENSOR_SUFFIX_RE = re.compile(
    r"^(?P<base>.+?)_(?P<suffix>s\d+|\d+|sensor_?\d+|px\d+)$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class VariableSpec:
    """
    Canonical physical specification for a meteorological or topographic variable.

    Attributes
    ----------
    canonical_name : str
        Standard MasharikiWeather variable identifier (e.g., ``"2m_temperature"``).
    canonical_unit : str
        CF-aligned canonical unit string (e.g., ``"degC"``, ``"mm"``, ``"Pa"``).
    aggregation : {"mean", "sum", "min", "max", "last", "static"}
        Physically conservative temporal aggregation operator. Extensive
        accumulations (e.g., ``total_precipitation``,
        ``surface_solar_radiation_downwards``) use ``"sum"``; intensive state
        and rate/flux variables (e.g., ``2m_temperature``, ``precipitation_rate``,
        ``surface_downwelling_shortwave_flux``) use ``"mean"``.
    physical_min : float or None
        Inclusive lower physical validity bound in ``canonical_unit``.
    physical_max : float or None
        Inclusive upper physical validity bound in ``canonical_unit``.
    aliases : tuple of str, optional
        Known provider short codes, CF standard names, and legacy aliases.
    description : str, optional
        Human-readable physical definition.
    cf_standard_name : str or None, optional
        CF Metadata Conventions standard name when applicable.
    physical_type : str, optional
        Broad physical category (``"PHYSICAL"``, ``"PRECIPITATION"``,
        ``"FLUX"``, ``"RADIATION"``, ``"HYDROLOGICAL"``, ``"ELECTRICAL"``,
        ``"DIAGNOSTIC"``, ``"STATIC"``).
    """

    canonical_name: str
    canonical_unit: str
    aggregation: AggregationMethod
    physical_min: Optional[float] = None
    physical_max: Optional[float] = None
    aliases: Tuple[str, ...] = ()
    description: str = ""
    cf_standard_name: Optional[str] = None
    physical_type: str = "PHYSICAL"


CANONICAL_UNITS: Dict[str, VariableSpec] = {
    # ------------------------------------------------------------------
    # Core Thermodynamic & Surface State Variables
    # ------------------------------------------------------------------
    "2m_temperature": VariableSpec(
        canonical_name="2m_temperature",
        canonical_unit="degC",
        aggregation="mean",
        physical_min=-60.0,
        physical_max=65.0,
        aliases=(
            "temperature",
            "temperature_2m",
            "temp",
            "te",
            "2t",
            "t2m",
            "t2m_avg",
            "t2m_mean",
            "tavg",
            "air_temperature",
            "tobs",
        ),
        description="Near-surface dry-bulb air temperature at 2 m above ground.",
        cf_standard_name="air_temperature",
        physical_type="PHYSICAL",
    ),
    "2m_temperature_max": VariableSpec(
        canonical_name="2m_temperature_max",
        canonical_unit="degC",
        aggregation="max",
        physical_min=-60.0,
        physical_max=65.0,
        aliases=(
            "2m_temperature_maximum",
            "t2m_max",
            "tmax",
            "max_temp",
            "maximum_temperature",
        ),
        description="Maximum near-surface dry-bulb air temperature over the reporting period.",
        cf_standard_name="air_temperature",
        physical_type="PHYSICAL",
    ),
    "2m_temperature_min": VariableSpec(
        canonical_name="2m_temperature_min",
        canonical_unit="degC",
        aggregation="min",
        physical_min=-70.0,
        physical_max=60.0,
        aliases=(
            "2m_temperature_minimum",
            "t2m_min",
            "tmin",
            "min_temp",
            "minimum_temperature",
        ),
        description="Minimum near-surface dry-bulb air temperature over the reporting period.",
        cf_standard_name="air_temperature",
        physical_type="PHYSICAL",
    ),
    "2m_dewpoint_temperature": VariableSpec(
        canonical_name="2m_dewpoint_temperature",
        canonical_unit="degC",
        aggregation="mean",
        physical_min=-80.0,
        physical_max=45.0,
        aliases=(
            "td",
            "dewpoint",
            "dewpoint_temperature",
            "2d",
            "d2m",
            "dew_point_temperature",
            "dew_point",
        ),
        description="Near-surface dewpoint temperature at 2 m above ground.",
        cf_standard_name="dew_point_temperature",
        physical_type="PHYSICAL",
    ),
    "diurnal_temperature_range": VariableSpec(
        canonical_name="diurnal_temperature_range",
        canonical_unit="degC",
        aggregation="mean",
        physical_min=0.0,
        physical_max=60.0,
        aliases=("dtr", "diurnal_range"),
        description="Diurnal temperature range (Tmax - Tmin).",
        cf_standard_name="air_temperature",
        physical_type="PHYSICAL",
    ),
    "skin_temperature": VariableSpec(
        canonical_name="skin_temperature",
        canonical_unit="degC",
        aggregation="mean",
        physical_min=-80.0,
        physical_max=90.0,
        aliases=("skt",),
        description="Radiative temperature of the Earth's surface skin.",
        cf_standard_name="surface_temperature",
        physical_type="PHYSICAL",
    ),
    "sea_surface_temperature": VariableSpec(
        canonical_name="sea_surface_temperature",
        canonical_unit="degC",
        aggregation="mean",
        physical_min=-5.0,
        physical_max=45.0,
        aliases=("sst",),
        description="Sea surface temperature.",
        cf_standard_name="sea_surface_temperature",
        physical_type="PHYSICAL",
    ),
    "canopy_temperature": VariableSpec(
        canonical_name="canopy_temperature",
        canonical_unit="degC",
        aggregation="mean",
        physical_min=-60.0,
        physical_max=90.0,
        aliases=("tc",),
        description="Vegetation canopy or surface radiometric temperature.",
        cf_standard_name="surface_temperature",
        physical_type="PHYSICAL",
    ),
    "temperature_probe": VariableSpec(
        canonical_name="temperature_probe",
        canonical_unit="degC",
        aggregation="mean",
        physical_min=-60.0,
        physical_max=90.0,
        aliases=("precipitation_temperature",),
        description="Auxiliary contact-probe temperature measurement.",
        cf_standard_name="temperature",
        physical_type="PHYSICAL",
    ),
    "pressure_level_temperature": VariableSpec(
        canonical_name="pressure_level_temperature",
        canonical_unit="degC",
        aggregation="mean",
        physical_min=-110.0,
        physical_max=65.0,
        aliases=("t",),
        description="Upper-air dry-bulb air temperature on isobaric pressure levels.",
        cf_standard_name="air_temperature",
        physical_type="PHYSICAL",
    ),
    # ------------------------------------------------------------------
    # Precipitation & Hydrological Flux / Depth Variables
    # ------------------------------------------------------------------
    "total_precipitation": VariableSpec(
        canonical_name="total_precipitation",
        canonical_unit="mm",
        aggregation="sum",
        physical_min=0.0,
        physical_max=2000.0,
        aliases=(
            "precipitation",
            "precip",
            "prcp",
            "pr",
            "tp",
            "precipitationcal",
            "precipitation_amount",
            "accumulated_precipitation",
            "rain",
            "rainfall",
        ),
        description="Accumulated liquid-equivalent total precipitation depth over the step.",
        cf_standard_name="precipitation_amount",
        physical_type="PRECIPITATION",
    ),
    "precipitation_rate": VariableSpec(
        canonical_name="precipitation_rate",
        canonical_unit="mm h-1",
        aggregation="mean",
        physical_min=0.0,
        physical_max=500.0,
        aliases=(
            "rain_rate",
            "rainfall_rate",
            "precip_rate",
            "rn",
            "precipitation_intensity",
            "imerg_rate",
        ),
        description="Instantaneous or step-averaged liquid precipitation rate.",
        cf_standard_name="rainfall_rate",
        physical_type="PRECIPITATION",
    ),
    "convective_precipitation": VariableSpec(
        canonical_name="convective_precipitation",
        canonical_unit="mm",
        aggregation="sum",
        physical_min=0.0,
        physical_max=2000.0,
        aliases=("cp", "convective_precip"),
        description="Accumulated convective precipitation depth.",
        cf_standard_name="convective_precipitation_amount",
        physical_type="PRECIPITATION",
    ),
    "large_scale_precipitation": VariableSpec(
        canonical_name="large_scale_precipitation",
        canonical_unit="mm",
        aggregation="sum",
        physical_min=0.0,
        physical_max=2000.0,
        aliases=("lsp",),
        description="Accumulated stratiform large-scale precipitation depth.",
        cf_standard_name="large_scale_precipitation_amount",
        physical_type="PRECIPITATION",
    ),
    "cumulative_precipitation": VariableSpec(
        canonical_name="cumulative_precipitation",
        canonical_unit="mm",
        aggregation="sum",
        physical_min=0.0,
        physical_max=5000.0,
        aliases=("cumulative_precip",),
        description="Cumulative precipitation depth measured over an observation interval.",
        cf_standard_name="precipitation_amount",
        physical_type="PRECIPITATION",
    ),
    "rainfall_amount": VariableSpec(
        canonical_name="rainfall_amount",
        canonical_unit="mm",
        aggregation="sum",
        physical_min=0.0,
        physical_max=2000.0,
        aliases=(),
        description="Accumulated liquid rainfall depth.",
        cf_standard_name="rainfall_amount",
        physical_type="PRECIPITATION",
    ),
    "multiday_precipitation": VariableSpec(
        canonical_name="multiday_precipitation",
        canonical_unit="mm",
        aggregation="sum",
        physical_min=0.0,
        physical_max=5000.0,
        aliases=("mdpr", "multi_day_prcp", "multi_day_rain", "multiday_rain"),
        description="Multi-day accumulated precipitation total (GHCN-Daily MDPR).",
        cf_standard_name="precipitation_amount",
        physical_type="PRECIPITATION",
    ),
    "uncalibrated_precipitation": VariableSpec(
        canonical_name="uncalibrated_precipitation",
        canonical_unit="mm h-1",
        aggregation="mean",
        physical_min=0.0,
        physical_max=500.0,
        aliases=("precipitationuncal",),
        description="IMERG uncalibrated satellite precipitation rate.",
        cf_standard_name="precipitation_flux",
        physical_type="PRECIPITATION",
    ),
    "high_quality_precipitation": VariableSpec(
        canonical_name="high_quality_precipitation",
        canonical_unit="mm h-1",
        aggregation="mean",
        physical_min=0.0,
        physical_max=500.0,
        aliases=("hqprecipitation",),
        description="IMERG merged microwave high-quality precipitation rate.",
        cf_standard_name="precipitation_flux",
        physical_type="PRECIPITATION",
    ),
    "precipitation_error": VariableSpec(
        canonical_name="precipitation_error",
        canonical_unit="mm h-1",
        aggregation="mean",
        physical_min=0.0,
        physical_max=500.0,
        aliases=("randomerror",),
        description="IMERG random precipitation rate error estimate.",
        cf_standard_name="precipitation_flux",
        physical_type="PRECIPITATION",
    ),
    "probability_liquid_precipitation": VariableSpec(
        canonical_name="probability_liquid_precipitation",
        canonical_unit="%",
        aggregation="mean",
        physical_min=0.0,
        physical_max=100.0,
        aliases=("probabilityliquidprecipitation",),
        description="IMERG probability of liquid phase precipitation.",
        cf_standard_name="probability_of_liquid_precipitation",
        physical_type="PRECIPITATION",
    ),
    "snowfall": VariableSpec(
        canonical_name="snowfall",
        canonical_unit="mm",
        aggregation="sum",
        physical_min=0.0,
        physical_max=2000.0,
        aliases=("sf", "snow", "fresh_snow"),
        description="Accumulated snowfall water-equivalent depth.",
        cf_standard_name="snowfall_amount",
        physical_type="PRECIPITATION",
    ),
    "snow_depth": VariableSpec(
        canonical_name="snow_depth",
        canonical_unit="m",
        aggregation="mean",
        physical_min=0.0,
        physical_max=25.0,
        aliases=("snwd", "sde", "surface_snow_thickness"),
        description="Total depth of snowpack on the ground.",
        cf_standard_name="surface_snow_thickness",
        physical_type="PHYSICAL",
    ),
    "snow_water_equivalent": VariableSpec(
        canonical_name="snow_water_equivalent",
        canonical_unit="kg m**-2",
        aggregation="mean",
        physical_min=0.0,
        physical_max=5000.0,
        aliases=("swe",),
        description="Liquid water mass per unit area stored in the snowpack.",
        cf_standard_name="surface_snow_amount",
        physical_type="HYDROLOGICAL",
    ),
    "evaporation": VariableSpec(
        canonical_name="evaporation",
        canonical_unit="mm",
        aggregation="sum",
        physical_min=-500.0,
        physical_max=500.0,
        aliases=("e", "evap", "pan_evap", "pan_evaporation", "potential_evaporation", "pev"),
        description="Accumulated evaporation or potential evaporation water depth.",
        cf_standard_name="water_evaporation_amount",
        physical_type="HYDROLOGICAL",
    ),
    # ------------------------------------------------------------------
    # Pressure Variables
    # ------------------------------------------------------------------
    "surface_pressure": VariableSpec(
        canonical_name="surface_pressure",
        canonical_unit="Pa",
        aggregation="mean",
        physical_min=40000.0,
        physical_max=110000.0,
        aliases=(
            "sp",
            "ap",
            "pres",
            "pressure",
            "air_pressure",
            "surface_air_pressure",
            "ps",
        ),
        description="Barometric atmospheric pressure at station or surface elevation.",
        cf_standard_name="surface_air_pressure",
        physical_type="PHYSICAL",
    ),
    "atmospheric_pressure": VariableSpec(
        canonical_name="atmospheric_pressure",
        canonical_unit="Pa",
        aggregation="mean",
        physical_min=40000.0,
        physical_max=110000.0,
        aliases=("station_pressure",),
        description="Atmospheric barometric pressure at sensor elevation.",
        cf_standard_name="air_pressure",
        physical_type="PHYSICAL",
    ),
    "mean_sea_level_pressure": VariableSpec(
        canonical_name="mean_sea_level_pressure",
        canonical_unit="Pa",
        aggregation="mean",
        physical_min=85000.0,
        physical_max=110000.0,
        aliases=(
            "msl",
            "mslp",
            "air_pressure_at_sea_level",
            "air_pressure_at_mean_sea_level",
            "sea_level_pressure",
        ),
        description="Barometric atmospheric pressure reduced to mean sea level.",
        cf_standard_name="air_pressure_at_mean_sea_level",
        physical_type="PHYSICAL",
    ),
    "vapor_pressure": VariableSpec(
        canonical_name="vapor_pressure",
        canonical_unit="Pa",
        aggregation="mean",
        physical_min=0.0,
        physical_max=12000.0,
        aliases=("vp", "vapour_pressure"),
        description="Actual partial pressure of water vapor in air.",
        cf_standard_name="water_vapor_partial_pressure_in_air",
        physical_type="PHYSICAL",
    ),
    # ------------------------------------------------------------------
    # Radiation & Energy Flux Variables
    # ------------------------------------------------------------------
    "surface_solar_radiation_downwards": VariableSpec(
        canonical_name="surface_solar_radiation_downwards",
        canonical_unit="J m**-2",
        aggregation="sum",
        physical_min=0.0,
        physical_max=5e7,
        aliases=("ssrd", "solar_radiation_accumulated", "shortwave_radiation_accumulated"),
        description="Time-integrated downwelling shortwave solar radiation energy per unit area.",
        cf_standard_name="surface_downwelling_shortwave_flux_in_air",
        physical_type="FLUX",
    ),
    "surface_downwelling_shortwave_flux": VariableSpec(
        canonical_name="surface_downwelling_shortwave_flux",
        canonical_unit="W m**-2",
        aggregation="mean",
        physical_min=0.0,
        physical_max=1500.0,
        aliases=(
            "sr",
            "ra",
            "rad",
            "solar_radiation",
            "ghi",
            "allsky_sfc_sw_dwn",
            "swgdn",
            "shortwave_radiation",
            "downwelling_shortwave_flux",
            "surface_downwelling_shortwave_flux_in_air",
        ),
        description="Instantaneous or step-mean downwelling shortwave solar irradiance.",
        cf_standard_name="surface_downwelling_shortwave_flux_in_air",
        physical_type="RADIATION",
    ),
    "direct_normal_irradiance": VariableSpec(
        canonical_name="direct_normal_irradiance",
        canonical_unit="W m**-2",
        aggregation="mean",
        physical_min=0.0,
        physical_max=1500.0,
        aliases=("dni",),
        description="Direct normal solar irradiance.",
        cf_standard_name="direct_normal_irradiance",
        physical_type="RADIATION",
    ),
    "diffuse_horizontal_irradiance": VariableSpec(
        canonical_name="diffuse_horizontal_irradiance",
        canonical_unit="W m**-2",
        aggregation="mean",
        physical_min=0.0,
        physical_max=1200.0,
        aliases=("dhi",),
        description="Diffuse horizontal solar irradiance.",
        cf_standard_name="surface_diffuse_downwelling_shortwave_flux_in_air",
        physical_type="RADIATION",
    ),
    "surface_thermal_radiation_downwards": VariableSpec(
        canonical_name="surface_thermal_radiation_downwards",
        canonical_unit="J m**-2",
        aggregation="sum",
        physical_min=0.0,
        physical_max=5e7,
        aliases=("strd",),
        description="Time-integrated downwelling longwave thermal radiation.",
        cf_standard_name="surface_downwelling_longwave_flux_in_air",
        physical_type="FLUX",
    ),
    "surface_net_solar_radiation": VariableSpec(
        canonical_name="surface_net_solar_radiation",
        canonical_unit="J m**-2",
        aggregation="sum",
        physical_min=0.0,
        physical_max=5e7,
        aliases=("ssr",),
        description="Time-integrated surface net shortwave radiation.",
        cf_standard_name="surface_net_downward_shortwave_flux",
        physical_type="FLUX",
    ),
    "surface_net_thermal_radiation": VariableSpec(
        canonical_name="surface_net_thermal_radiation",
        canonical_unit="J m**-2",
        aggregation="sum",
        physical_min=-5e7,
        physical_max=5e7,
        aliases=("str",),
        description="Time-integrated surface net longwave thermal radiation.",
        cf_standard_name="surface_net_downward_longwave_flux",
        physical_type="FLUX",
    ),
    "toa_incident_solar_radiation": VariableSpec(
        canonical_name="toa_incident_solar_radiation",
        canonical_unit="J m**-2",
        aggregation="sum",
        physical_min=0.0,
        physical_max=6e7,
        aliases=("tisr",),
        description="Time-integrated top-of-atmosphere incident solar radiation.",
        cf_standard_name="toa_incoming_shortwave_flux",
        physical_type="FLUX",
    ),
    "total_sky_direct_solar_radiation_at_surface": VariableSpec(
        canonical_name="total_sky_direct_solar_radiation_at_surface",
        canonical_unit="J m**-2",
        aggregation="sum",
        physical_min=0.0,
        physical_max=5e7,
        aliases=("fdir",),
        description="Time-integrated direct solar radiation reaching the surface.",
        cf_standard_name="surface_direct_downwelling_shortwave_flux_in_air",
        physical_type="FLUX",
    ),
    "surface_sensible_heat_flux": VariableSpec(
        canonical_name="surface_sensible_heat_flux",
        canonical_unit="J m**-2",
        aggregation="sum",
        physical_min=-5e7,
        physical_max=5e7,
        aliases=("sshf",),
        description="Time-integrated turbulent surface sensible heat flux.",
        cf_standard_name="surface_upward_sensible_heat_flux",
        physical_type="FLUX",
    ),
    "surface_latent_heat_flux": VariableSpec(
        canonical_name="surface_latent_heat_flux",
        canonical_unit="J m**-2",
        aggregation="sum",
        physical_min=-5e7,
        physical_max=5e7,
        aliases=("slhf",),
        description="Time-integrated turbulent surface latent heat flux.",
        cf_standard_name="surface_upward_latent_heat_flux",
        physical_type="FLUX",
    ),
    "top_net_solar_radiation": VariableSpec(
        canonical_name="top_net_solar_radiation",
        canonical_unit="J m**-2",
        aggregation="sum",
        physical_min=0.0,
        physical_max=6e7,
        aliases=("tsr",),
        description="Time-integrated top-of-atmosphere net solar radiation.",
        cf_standard_name="toa_net_downward_shortwave_flux",
        physical_type="FLUX",
    ),
    "top_net_thermal_radiation": VariableSpec(
        canonical_name="top_net_thermal_radiation",
        canonical_unit="J m**-2",
        aggregation="sum",
        physical_min=-5e7,
        physical_max=5e7,
        aliases=("ttr",),
        description="Time-integrated top-of-atmosphere net thermal radiation.",
        cf_standard_name="toa_outgoing_longwave_flux",
        physical_type="FLUX",
    ),
    "sunshine_duration": VariableSpec(
        canonical_name="sunshine_duration",
        canonical_unit="s",
        aggregation="sum",
        physical_min=0.0,
        physical_max=86400.0,
        aliases=("sd",),
        description="Accumulated sunshine duration above the WMO 120 W m**-2 threshold.",
        cf_standard_name="duration_of_sunshine",
        physical_type="RADIATION",
    ),
    "uv_index": VariableSpec(
        canonical_name="uv_index",
        canonical_unit="1",
        aggregation="mean",
        physical_min=0.0,
        physical_max=25.0,
        aliases=("uv", "ultraviolet_radiation", "ultraviolet_index"),
        description="Erythemal solar ultraviolet radiation index.",
        cf_standard_name="ultraviolet_index",
        physical_type="RADIATION",
    ),
    # ------------------------------------------------------------------
    # Humidity & Atmospheric Moisture Variables
    # ------------------------------------------------------------------
    "relative_humidity": VariableSpec(
        canonical_name="relative_humidity",
        canonical_unit="%",
        aggregation="mean",
        physical_min=0.0,
        physical_max=105.0,
        aliases=("rh", "r", "rh2m", "rel_humidity"),
        description="Relative humidity in percent (upper bound 105% accommodates supersaturation/sensor tolerance).",
        cf_standard_name="relative_humidity",
        physical_type="PHYSICAL",
    ),
    "specific_humidity": VariableSpec(
        canonical_name="specific_humidity",
        canonical_unit="kg kg**-1",
        aggregation="mean",
        physical_min=0.0,
        physical_max=0.1,
        aliases=("q", "qv2m"),
        description="Mass of water vapor per unit mass of moist air.",
        cf_standard_name="specific_humidity",
        physical_type="PHYSICAL",
    ),
    "total_column_water_vapour": VariableSpec(
        canonical_name="total_column_water_vapour",
        canonical_unit="kg m**-2",
        aggregation="mean",
        physical_min=0.0,
        physical_max=150.0,
        aliases=("tcwv",),
        description="Vertically integrated atmospheric water vapor column.",
        cf_standard_name="atmosphere_mass_content_of_water_vapor",
        physical_type="PHYSICAL",
    ),
    "specific_cloud_liquid_water_content": VariableSpec(
        canonical_name="specific_cloud_liquid_water_content",
        canonical_unit="kg kg**-1",
        aggregation="mean",
        physical_min=0.0,
        physical_max=0.05,
        aliases=("clwc",),
        description="Mass fraction of cloud liquid water in air.",
        cf_standard_name="mass_fraction_of_cloud_liquid_water_in_air",
        physical_type="PHYSICAL",
    ),
    "specific_cloud_ice_water_content": VariableSpec(
        canonical_name="specific_cloud_ice_water_content",
        canonical_unit="kg kg**-1",
        aggregation="mean",
        physical_min=0.0,
        physical_max=0.05,
        aliases=("ciwc",),
        description="Mass fraction of cloud ice water in air.",
        cf_standard_name="mass_fraction_of_cloud_ice_in_air",
        physical_type="PHYSICAL",
    ),
    # ------------------------------------------------------------------
    # Wind & Dynamics Variables
    # ------------------------------------------------------------------
    "10m_u_component_of_wind": VariableSpec(
        canonical_name="10m_u_component_of_wind",
        canonical_unit="m s**-1",
        aggregation="mean",
        physical_min=-150.0,
        physical_max=150.0,
        aliases=("u10", "10u", "u10m", "eastward_wind"),
        description="Zonal (eastward) wind component at 10 m height.",
        cf_standard_name="eastward_wind",
        physical_type="PHYSICAL",
    ),
    "10m_v_component_of_wind": VariableSpec(
        canonical_name="10m_v_component_of_wind",
        canonical_unit="m s**-1",
        aggregation="mean",
        physical_min=-150.0,
        physical_max=150.0,
        aliases=("v10", "10v", "v10m", "northward_wind"),
        description="Meridional (northward) wind component at 10 m height.",
        cf_standard_name="northward_wind",
        physical_type="PHYSICAL",
    ),
    "100m_u_component_of_wind": VariableSpec(
        canonical_name="100m_u_component_of_wind",
        canonical_unit="m s**-1",
        aggregation="mean",
        physical_min=-180.0,
        physical_max=180.0,
        aliases=("u100", "100u"),
        description="Zonal (eastward) wind component at 100 m height.",
        cf_standard_name="eastward_wind",
        physical_type="PHYSICAL",
    ),
    "100m_v_component_of_wind": VariableSpec(
        canonical_name="100m_v_component_of_wind",
        canonical_unit="m s**-1",
        aggregation="mean",
        physical_min=-180.0,
        physical_max=180.0,
        aliases=("v100", "100v"),
        description="Meridional (northward) wind component at 100 m height.",
        cf_standard_name="northward_wind",
        physical_type="PHYSICAL",
    ),
    "u_component_of_wind": VariableSpec(
        canonical_name="u_component_of_wind",
        canonical_unit="m s**-1",
        aggregation="mean",
        physical_min=-250.0,
        physical_max=250.0,
        aliases=("u",),
        description="Upper-air zonal wind component on isobaric levels.",
        cf_standard_name="eastward_wind",
        physical_type="PHYSICAL",
    ),
    "v_component_of_wind": VariableSpec(
        canonical_name="v_component_of_wind",
        canonical_unit="m s**-1",
        aggregation="mean",
        physical_min=-250.0,
        physical_max=250.0,
        aliases=("v",),
        description="Upper-air meridional wind component on isobaric levels.",
        cf_standard_name="northward_wind",
        physical_type="PHYSICAL",
    ),
    "vertical_velocity": VariableSpec(
        canonical_name="vertical_velocity",
        canonical_unit="Pa s**-1",
        aggregation="mean",
        physical_min=-100.0,
        physical_max=100.0,
        aliases=("w",),
        description="Pressure-coordinate vertical velocity (omega).",
        cf_standard_name="lagrangian_tendency_of_air_pressure",
        physical_type="PHYSICAL",
    ),
    "wind_speed": VariableSpec(
        canonical_name="wind_speed",
        canonical_unit="m s**-1",
        aggregation="mean",
        physical_min=0.0,
        physical_max=150.0,
        aliases=("ws", "ws10m", "awnd", "wind_velocity", "wind_speed_10m"),
        description="Horizontal scalar wind speed.",
        cf_standard_name="wind_speed",
        physical_type="PHYSICAL",
    ),
    "wind_speed_of_gust": VariableSpec(
        canonical_name="wind_speed_of_gust",
        canonical_unit="m s**-1",
        aggregation="max",
        physical_min=0.0,
        physical_max=200.0,
        aliases=(
            "wg",
            "wind_gust",
            "gust",
            "wsfg",
            "peak_gust",
            "fg10",
            "10fg",
            "10m_wind_gust_since_previous_post_processing",
        ),
        description="Peak instantaneous horizontal wind gust velocity.",
        cf_standard_name="wind_speed_of_gust",
        physical_type="PHYSICAL",
    ),
    "wind_direction": VariableSpec(
        canonical_name="wind_direction",
        canonical_unit="degrees",
        aggregation="mean",
        physical_min=0.0,
        physical_max=360.0,
        aliases=("wd", "wind_from_direction", "wd10m", "wind_dir"),
        description="Meteorological wind origin direction clockwise from true north (0-360 deg).",
        cf_standard_name="wind_from_direction",
        physical_type="PHYSICAL",
    ),
    # ------------------------------------------------------------------
    # Clouds, Boundary Layer, Stability & Geopotential
    # ------------------------------------------------------------------
    "total_cloud_cover": VariableSpec(
        canonical_name="total_cloud_cover",
        canonical_unit="1",
        aggregation="mean",
        physical_min=0.0,
        physical_max=1.0,
        aliases=("tcc", "cloud_area_fraction"),
        description="Total fractional cloud cover in [0, 1].",
        cf_standard_name="cloud_area_fraction",
        physical_type="PHYSICAL",
    ),
    "high_cloud_cover": VariableSpec(
        canonical_name="high_cloud_cover",
        canonical_unit="1",
        aggregation="mean",
        physical_min=0.0,
        physical_max=1.0,
        aliases=("hcc",),
        description="High-level fractional cloud cover in [0, 1].",
        cf_standard_name="high_type_cloud_area_fraction",
        physical_type="PHYSICAL",
    ),
    "medium_cloud_cover": VariableSpec(
        canonical_name="medium_cloud_cover",
        canonical_unit="1",
        aggregation="mean",
        physical_min=0.0,
        physical_max=1.0,
        aliases=("mcc",),
        description="Mid-level fractional cloud cover in [0, 1].",
        cf_standard_name="medium_type_cloud_area_fraction",
        physical_type="PHYSICAL",
    ),
    "low_cloud_cover": VariableSpec(
        canonical_name="low_cloud_cover",
        canonical_unit="1",
        aggregation="mean",
        physical_min=0.0,
        physical_max=1.0,
        aliases=("lcc",),
        description="Low-level fractional cloud cover in [0, 1].",
        cf_standard_name="low_type_cloud_area_fraction",
        physical_type="PHYSICAL",
    ),
    "boundary_layer_height": VariableSpec(
        canonical_name="boundary_layer_height",
        canonical_unit="m",
        aggregation="mean",
        physical_min=0.0,
        physical_max=10000.0,
        aliases=("blh",),
        description="Planetary boundary layer depth above surface.",
        cf_standard_name="atmosphere_boundary_layer_thickness",
        physical_type="PHYSICAL",
    ),
    "cloud_base_height": VariableSpec(
        canonical_name="cloud_base_height",
        canonical_unit="m",
        aggregation="mean",
        physical_min=0.0,
        physical_max=25000.0,
        aliases=("cbh",),
        description="Height of lowest cloud base above surface.",
        cf_standard_name="cloud_base_altitude",
        physical_type="PHYSICAL",
    ),
    "convective_available_potential_energy": VariableSpec(
        canonical_name="convective_available_potential_energy",
        canonical_unit="J kg**-1",
        aggregation="mean",
        physical_min=0.0,
        physical_max=15000.0,
        aliases=("cape",),
        description="Convective available potential energy (CAPE).",
        cf_standard_name="atmosphere_convective_available_potential_energy",
        physical_type="PHYSICAL",
    ),
    "convective_inhibition": VariableSpec(
        canonical_name="convective_inhibition",
        canonical_unit="J kg**-1",
        aggregation="mean",
        physical_min=0.0,
        physical_max=5000.0,
        aliases=("cin",),
        description="Convective inhibition (CIN).",
        cf_standard_name="atmosphere_convective_inhibition",
        physical_type="PHYSICAL",
    ),
    "geopotential": VariableSpec(
        canonical_name="geopotential",
        canonical_unit="m**2 s**-2",
        aggregation="mean",
        physical_min=-10000.0,
        physical_max=600000.0,
        aliases=("z",),
        description="Gravitational potential energy per unit mass.",
        cf_standard_name="geopotential",
        physical_type="PHYSICAL",
    ),
    # ------------------------------------------------------------------
    # Soil, Land, Hydrology, Diagnostic & Wave Variables
    # ------------------------------------------------------------------
    "soil_moisture": VariableSpec(
        canonical_name="soil_moisture",
        canonical_unit="m**3 m**-3",
        aggregation="mean",
        physical_min=0.0,
        physical_max=1.0,
        aliases=(
            "sm",
            "vwc",
            "volumetric_soil_moisture",
            "volumetric_soil_water_layer_1",
            "volumetric_soil_water_layer_2",
            "swvl1",
            "swvl2",
        ),
        description="Volumetric soil water content fraction.",
        cf_standard_name="volume_fraction_of_water_in_soil",
        physical_type="HYDROLOGICAL",
    ),
    "soil_temperature": VariableSpec(
        canonical_name="soil_temperature",
        canonical_unit="degC",
        aggregation="mean",
        physical_min=-50.0,
        physical_max=80.0,
        aliases=("soil_temperature_level_1", "soil_temperature_level_2", "stl1", "stl2"),
        description="Sub-surface soil temperature.",
        cf_standard_name="soil_temperature",
        physical_type="PHYSICAL",
    ),
    "soil_matric_potential": VariableSpec(
        canonical_name="soil_matric_potential",
        canonical_unit="kPa",
        aggregation="mean",
        physical_min=-100000.0,
        physical_max=1000.0,
        aliases=("mp", "matric_potential"),
        description="Soil water matric potential (suction tension).",
        cf_standard_name="soil_water_potential",
        physical_type="HYDROLOGICAL",
    ),
    "soil_electrical_conductivity": VariableSpec(
        canonical_name="soil_electrical_conductivity",
        canonical_unit="mS cm**-1",
        aggregation="mean",
        physical_min=0.0,
        physical_max=100.0,
        aliases=("ec", "electrical_conductivity"),
        description="Bulk soil electrical conductivity.",
        cf_standard_name="soil_electrical_conductivity",
        physical_type="ELECTRICAL",
    ),
    "water_electrical_conductivity": VariableSpec(
        canonical_name="water_electrical_conductivity",
        canonical_unit="mS cm**-1",
        aggregation="mean",
        physical_min=0.0,
        physical_max=100.0,
        aliases=("ew",),
        description="Aqueous electrical conductivity of surface or pore water.",
        cf_standard_name="sea_water_electrical_conductivity",
        physical_type="ELECTRICAL",
    ),
    "pore_water_electrical_conductivity": VariableSpec(
        canonical_name="pore_water_electrical_conductivity",
        canonical_unit="mS cm**-1",
        aggregation="mean",
        physical_min=0.0,
        physical_max=100.0,
        aliases=("pw", "permittivity_pore_water"),
        description="Soil pore water electrical conductivity / dielectric diagnostic.",
        cf_standard_name="soil_pore_water_electrical_conductivity",
        physical_type="ELECTRICAL",
    ),
    "water_depth": VariableSpec(
        canonical_name="water_depth",
        canonical_unit="m",
        aggregation="mean",
        physical_min=0.0,
        physical_max=500.0,
        aliases=("dw",),
        description="Depth of water column above sensor datum or channel bed.",
        cf_standard_name="depth",
        physical_type="HYDROLOGICAL",
    ),
    "water_level": VariableSpec(
        canonical_name="water_level",
        canonical_unit="m",
        aggregation="mean",
        physical_min=-500.0,
        physical_max=9000.0,
        aliases=("wl",),
        description="Water surface elevation relative to reference datum.",
        cf_standard_name="water_surface_height_above_reference_datum",
        physical_type="HYDROLOGICAL",
    ),
    "water_volume_transport_in_river": VariableSpec(
        canonical_name="water_volume_transport_in_river",
        canonical_unit="m**3 s**-1",
        aggregation="mean",
        physical_min=0.0,
        physical_max=500000.0,
        aliases=("wq", "discharge", "water_discharge"),
        description="Volumetric river or stream discharge rate.",
        cf_standard_name="water_volume_transport_in_river_channel",
        physical_type="HYDROLOGICAL",
    ),
    "water_velocity": VariableSpec(
        canonical_name="water_velocity",
        canonical_unit="m s**-1",
        aggregation="mean",
        physical_min=0.0,
        physical_max=50.0,
        aliases=("wv",),
        description="Water channel flow velocity.",
        cf_standard_name="water_velocity",
        physical_type="HYDROLOGICAL",
    ),
    "precipitation_drop_count": VariableSpec(
        canonical_name="precipitation_drop_count",
        canonical_unit="count",
        aggregation="sum",
        physical_min=0.0,
        physical_max=1e9,
        aliases=("pd", "drop_count"),
        description="Count of individual raindrop impacts detected by acoustic disdrometer.",
        cf_standard_name="number_of_precipitation_drops",
        physical_type="PRECIPITATION",
    ),
    "tipping_bucket_tip_count": VariableSpec(
        canonical_name="tipping_bucket_tip_count",
        canonical_unit="count",
        aggregation="sum",
        physical_min=0.0,
        physical_max=1e7,
        aliases=("pt", "tip_count", "precipitation_tip_count"),
        description="Count of tipping-bucket rain gauge switch closures.",
        cf_standard_name="number_of_rain_gauge_tips",
        physical_type="PRECIPITATION",
    ),
    "lightning_strike_count": VariableSpec(
        canonical_name="lightning_strike_count",
        canonical_unit="count",
        aggregation="sum",
        physical_min=0.0,
        physical_max=1e7,
        aliases=("le", "lightning_strikes"),
        description="Number of detected lightning discharge events.",
        cf_standard_name="number_of_lightning_discharges",
        physical_type="DIAGNOSTIC",
    ),
    "lightning_average_distance": VariableSpec(
        canonical_name="lightning_average_distance",
        canonical_unit="km",
        aggregation="mean",
        physical_min=0.0,
        physical_max=500.0,
        aliases=("ld", "lightning_distance"),
        description="Average radial distance to detected lightning strikes.",
        cf_standard_name="lightning_distance",
        physical_type="PHYSICAL",
    ),
    "relative_humidity_sensor_temperature": VariableSpec(
        canonical_name="relative_humidity_sensor_temperature",
        canonical_unit="degC",
        aggregation="mean",
        physical_min=-60.0,
        physical_max=85.0,
        aliases=("ht", "humidity_sensor_temperature"),
        description="Internal cavity temperature of the relative humidity sensor.",
        cf_standard_name="temperature",
        physical_type="DIAGNOSTIC",
    ),
    "logger_internal_temperature": VariableSpec(
        canonical_name="logger_internal_temperature",
        canonical_unit="degC",
        aggregation="mean",
        physical_min=-60.0,
        physical_max=100.0,
        aliases=("lt", "logger_temperature"),
        description="Internal PCB temperature of the station data logger.",
        cf_standard_name="temperature",
        physical_type="DIAGNOSTIC",
    ),
    "logger_internal_pressure": VariableSpec(
        canonical_name="logger_internal_pressure",
        canonical_unit="Pa",
        aggregation="mean",
        physical_min=40000.0,
        physical_max=110000.0,
        aliases=("lp", "logger_pressure"),
        description="Internal reference barometric pressure inside logger enclosure.",
        cf_standard_name="air_pressure",
        physical_type="DIAGNOSTIC",
    ),
    "logger_battery_voltage": VariableSpec(
        canonical_name="logger_battery_voltage",
        canonical_unit="V",
        aggregation="mean",
        physical_min=0.0,
        physical_max=30.0,
        aliases=("lb", "battery_voltage"),
        description="Station data logger battery terminal voltage.",
        cf_standard_name="battery_voltage",
        physical_type="DIAGNOSTIC",
    ),
    "significant_height_of_combined_wind_waves_and_swell": VariableSpec(
        canonical_name="significant_height_of_combined_wind_waves_and_swell",
        canonical_unit="m",
        aggregation="mean",
        physical_min=0.0,
        physical_max=40.0,
        aliases=("swh",),
        description="Significant height of combined wind waves and swell.",
        cf_standard_name="sea_surface_wave_significant_height",
        physical_type="PHYSICAL",
    ),
    "mean_wave_direction": VariableSpec(
        canonical_name="mean_wave_direction",
        canonical_unit="degrees",
        aggregation="mean",
        physical_min=0.0,
        physical_max=360.0,
        aliases=("mwd",),
        description="Mean wave propagation direction.",
        cf_standard_name="sea_surface_wave_from_direction",
        physical_type="PHYSICAL",
    ),
    "mean_wave_period": VariableSpec(
        canonical_name="mean_wave_period",
        canonical_unit="s",
        aggregation="mean",
        physical_min=0.0,
        physical_max=40.0,
        aliases=("mwp",),
        description="Mean wave period.",
        cf_standard_name="sea_surface_wave_mean_period",
        physical_type="PHYSICAL",
    ),
    "leaf_area_index_high_vegetation": VariableSpec(
        canonical_name="leaf_area_index_high_vegetation",
        canonical_unit="m**2 m**-2",
        aggregation="mean",
        physical_min=0.0,
        physical_max=15.0,
        aliases=("lai_hv",),
        description="One-sided leaf area index for high vegetation.",
        cf_standard_name="leaf_area_index",
        physical_type="PHYSICAL",
    ),
    "leaf_area_index_low_vegetation": VariableSpec(
        canonical_name="leaf_area_index_low_vegetation",
        canonical_unit="m**2 m**-2",
        aggregation="mean",
        physical_min=0.0,
        physical_max=15.0,
        aliases=("lai_lv",),
        description="One-sided leaf area index for low vegetation.",
        cf_standard_name="leaf_area_index",
        physical_type="PHYSICAL",
    ),
    # ------------------------------------------------------------------
    # Static / Topographic Prior Variables
    # ------------------------------------------------------------------
    "elevation": VariableSpec(
        canonical_name="elevation",
        canonical_unit="m",
        aggregation="static",
        physical_min=-500.0,
        physical_max=9000.0,
        aliases=("dem", "altitude", "elev", "orography"),
        description="Terrain surface elevation above mean sea level.",
        cf_standard_name="surface_altitude",
        physical_type="STATIC",
    ),
    "geopotential_at_surface": VariableSpec(
        canonical_name="geopotential_at_surface",
        canonical_unit="m**2 s**-2",
        aggregation="static",
        physical_min=-10000.0,
        physical_max=100000.0,
        aliases=("surface_geopotential", "orography_geopotential"),
        description="Static gravitational potential energy per unit mass at the Earth's surface.",
        cf_standard_name="geopotential",
        physical_type="STATIC",
    ),
    "slope": VariableSpec(
        canonical_name="slope",
        canonical_unit="degrees",
        aggregation="static",
        physical_min=0.0,
        physical_max=90.0,
        aliases=(),
        description="Terrain surface slope angle.",
        cf_standard_name="surface_slope",
        physical_type="STATIC",
    ),
    "aspect": VariableSpec(
        canonical_name="aspect",
        canonical_unit="degrees",
        aggregation="static",
        physical_min=0.0,
        physical_max=360.0,
        aliases=(),
        description="Terrain slope azimuth direction (0-360 degrees).",
        cf_standard_name="surface_aspect",
        physical_type="STATIC",
    ),
    "land_sea_mask": VariableSpec(
        canonical_name="land_sea_mask",
        canonical_unit="1",
        aggregation="static",
        physical_min=0.0,
        physical_max=1.0,
        aliases=("lsm",),
        description="Land fraction mask in [0, 1].",
        cf_standard_name="land_binary_mask",
        physical_type="STATIC",
    ),
    "soil_type": VariableSpec(
        canonical_name="soil_type",
        canonical_unit="1",
        aggregation="static",
        physical_min=0.0,
        physical_max=100.0,
        aliases=("slt",),
        description="Categorical soil texture class index.",
        cf_standard_name="soil_type",
        physical_type="STATIC",
    ),
    "land_cover": VariableSpec(
        canonical_name="land_cover",
        canonical_unit="1",
        aggregation="static",
        physical_min=0.0,
        physical_max=300.0,
        aliases=("landcover",),
        description="Categorical land-cover class index.",
        cf_standard_name="land_cover",
        physical_type="STATIC",
    ),
}

PHYSICAL_BOUNDS: Dict[str, Tuple[Optional[float], Optional[float]]] = {
    name: (spec.physical_min, spec.physical_max)
    for name, spec in CANONICAL_UNITS.items()
}

# Build lowercase alias -> canonical name lookup table
ALIAS_TO_CANONICAL: Dict[str, str] = {}
for _canon_name, _spec in CANONICAL_UNITS.items():
    ALIAS_TO_CANONICAL.setdefault(_canon_name.lower(), _canon_name)
    for _alias in _spec.aliases:
        ALIAS_TO_CANONICAL.setdefault(_alias.lower(), _canon_name)


# ---------------------------------------------------------------------------
# Unit string normalization and affine conversion lookup
# ---------------------------------------------------------------------------

_UNIT_SYNONYMS: Dict[str, str] = {
    # Temperature
    "k": "K",
    "kelvin": "K",
    "kelvins": "K",
    "degk": "K",
    "deg_k": "K",
    "deg k": "K",
    "°k": "K",
    "degc": "degC",
    "deg_c": "degC",
    "deg c": "degC",
    "c": "degC",
    "°c": "degC",
    "celsius": "degC",
    "degree_celsius": "degC",
    "degrees_celsius": "degC",
    "degrees c": "degC",
    "degf": "degF",
    "deg_f": "degF",
    "deg f": "degF",
    "f": "degF",
    "°f": "degF",
    "fahrenheit": "degF",
    # Length / depth / precipitation accumulation
    "m": "m",
    "meter": "m",
    "meters": "m",
    "metre": "m",
    "metres": "m",
    "mm": "mm",
    "millimeter": "mm",
    "millimeters": "mm",
    "millimetre": "mm",
    "millimetres": "mm",
    "cm": "cm",
    "centimeter": "cm",
    "centimeters": "cm",
    "centimetre": "cm",
    "centimetres": "cm",
    "km": "km",
    "kilometer": "km",
    "kilometers": "km",
    "kilometre": "km",
    "kilometres": "km",
    "kg m-2": "kg m**-2",
    "kg m**-2": "kg m**-2",
    "kg m^-2": "kg m**-2",
    "kg/m2": "kg m**-2",
    "kg/m^2": "kg m**-2",
    "kg/m**2": "kg m**-2",
    # Precipitation rate
    "mm/hr": "mm h-1",
    "mm/h": "mm h-1",
    "mm/hour": "mm h-1",
    "mm h-1": "mm h-1",
    "mm h**-1": "mm h-1",
    "mm h^-1": "mm h-1",
    "mm hr-1": "mm h-1",
    "mm hour-1": "mm h-1",
    "mm/s": "mm s-1",
    "mm s-1": "mm s-1",
    "mm s**-1": "mm s-1",
    "mm s^-1": "mm s-1",
    "kg m-2 s-1": "mm s-1",
    "kg m**-2 s**-1": "mm s-1",
    "kg/m2/s": "mm s-1",
    "mm/d": "mm d-1",
    "mm/day": "mm d-1",
    "mm d-1": "mm d-1",
    "mm day-1": "mm d-1",
    # Pressure
    "pa": "Pa",
    "pascal": "Pa",
    "pascals": "Pa",
    "n m-2": "Pa",
    "n m**-2": "Pa",
    "hpa": "hPa",
    "hectopascal": "hPa",
    "hectopascals": "hPa",
    "mbar": "hPa",
    "mb": "hPa",
    "millibar": "hPa",
    "millibars": "hPa",
    "kpa": "kPa",
    "kilopascal": "kPa",
    "kilopascals": "kPa",
    "bar": "bar",
    "atm": "atm",
    # Radiation / energy flux
    "j m**-2": "J m**-2",
    "j m-2": "J m**-2",
    "j m^-2": "J m**-2",
    "j/m2": "J m**-2",
    "j/m^2": "J m**-2",
    "j/m**2": "J m**-2",
    "kj m**-2": "kJ m**-2",
    "kj m-2": "kJ m**-2",
    "kj/m2": "kJ m**-2",
    "mj m**-2": "MJ m**-2",
    "mj m-2": "MJ m**-2",
    "mj/m2": "MJ m**-2",
    "mj/m^2": "MJ m**-2",
    "w m**-2": "W m**-2",
    "w m-2": "W m**-2",
    "w m^-2": "W m**-2",
    "w/m2": "W m**-2",
    "w/m^2": "W m**-2",
    "w/m**2": "W m**-2",
    "kwh m**-2": "kWh m**-2",
    "kwh m-2": "kWh m**-2",
    "kwh/m2": "kWh m**-2",
    "kw-hr/m^2": "kWh m**-2",
    # Humidity / dimensionless
    "%": "%",
    "percent": "%",
    "percentage": "%",
    "pct": "%",
    "1": "1",
    "fraction": "1",
    "dimensionless": "1",
    "ratio": "1",
    "unitless": "1",
    "0-1": "1",
    "(0 - 1)": "1",
    # Wind speed
    "m s**-1": "m s**-1",
    "m s-1": "m s**-1",
    "m s^-1": "m s**-1",
    "m/s": "m s**-1",
    "ms-1": "m s**-1",
    "km/h": "km h-1",
    "km/hr": "km h-1",
    "km h-1": "km h-1",
    "kph": "km h-1",
    "kn": "knot",
    "kt": "knot",
    "kts": "knot",
    "knot": "knot",
    "knots": "knot",
    # Angles
    "degrees": "degrees",
    "degree": "degrees",
    "deg": "degrees",
    "°": "degrees",
    "degrees_true": "degrees",
    "degree_true": "degrees",
    "rad": "rad",
    "radian": "rad",
    "radians": "rad",
    # Specific humidity
    "kg kg**-1": "kg kg**-1",
    "kg kg-1": "kg kg**-1",
    "kg/kg": "kg kg**-1",
    "g/kg": "g kg**-1",
    "g kg-1": "g kg**-1",
    "g kg**-1": "g kg**-1",
    # Soil moisture / volumetric fractions
    "m**3 m**-3": "m**3 m**-3",
    "m3 m-3": "m**3 m**-3",
    "m^3/m^3": "m**3 m**-3",
    "m3/m3": "m**3 m**-3",
    # Electrical conductivity
    "ms cm**-1": "mS cm**-1",
    "ms cm-1": "mS cm**-1",
    "ms/cm": "mS cm**-1",
    "ds m-1": "mS cm**-1",
    "ds/m": "mS cm**-1",
    # River discharge
    "m**3 s**-1": "m**3 s**-1",
    "m3 s-1": "m**3 s**-1",
    "m^3/s": "m**3 s**-1",
    "m3/s": "m**3 s**-1",
    # Time
    "s": "s",
    "sec": "s",
    "second": "s",
    "seconds": "s",
    "min": "min",
    "minute": "min",
    "minutes": "min",
    "h": "h",
    "hr": "h",
    "hour": "h",
    "hours": "h",
    # Specific energy / geopotential / counts / voltage / pressure velocity
    "j kg**-1": "J kg**-1",
    "j kg-1": "J kg**-1",
    "j/kg": "J kg**-1",
    "m**2 s**-2": "m**2 s**-2",
    "m2 s-2": "m**2 s**-2",
    "pa s**-1": "Pa s**-1",
    "pa s-1": "Pa s**-1",
    "pa/s": "Pa s**-1",
    "m**2 m**-2": "m**2 m**-2",
    "m2 m-2": "m**2 m**-2",
    "count": "count",
    "counts": "count",
    "v": "V",
    "volt": "V",
    "volts": "V",
}

# Direct (step-independent) affine conversions: (src_unit, dst_unit) -> (scale, offset)
_STATIC_CONVERSIONS: Dict[Tuple[str, str], Tuple[float, float]] = {
    # Temperature
    ("K", "degC"): (1.0, -273.15),
    ("degC", "K"): (1.0, 273.15),
    ("degF", "degC"): (5.0 / 9.0, -32.0 * 5.0 / 9.0),
    ("degC", "degF"): (9.0 / 5.0, 32.0),
    ("degF", "K"): (5.0 / 9.0, 273.15 - 32.0 * 5.0 / 9.0),
    ("K", "degF"): (9.0 / 5.0, 32.0 - 273.15 * 9.0 / 5.0),
    # Length / precipitation depth
    ("m", "mm"): (1000.0, 0.0),
    ("mm", "m"): (1e-3, 0.0),
    ("cm", "mm"): (10.0, 0.0),
    ("mm", "cm"): (0.1, 0.0),
    ("cm", "m"): (0.01, 0.0),
    ("m", "cm"): (100.0, 0.0),
    ("km", "m"): (1000.0, 0.0),
    ("m", "km"): (1e-3, 0.0),
    ("kg m**-2", "mm"): (1.0, 0.0),
    ("mm", "kg m**-2"): (1.0, 0.0),
    ("m", "kg m**-2"): (1000.0, 0.0),
    ("kg m**-2", "m"): (1e-3, 0.0),
    # Precipitation rate conversions
    ("mm s-1", "mm h-1"): (3600.0, 0.0),
    ("mm h-1", "mm s-1"): (1.0 / 3600.0, 0.0),
    ("mm d-1", "mm h-1"): (1.0 / 24.0, 0.0),
    ("mm h-1", "mm d-1"): (24.0, 0.0),
    ("m s**-1", "mm h-1"): (3.6e6, 0.0),
    # Pressure
    ("hPa", "Pa"): (100.0, 0.0),
    ("Pa", "hPa"): (0.01, 0.0),
    ("kPa", "Pa"): (1000.0, 0.0),
    ("Pa", "kPa"): (0.001, 0.0),
    ("kPa", "hPa"): (10.0, 0.0),
    ("hPa", "kPa"): (0.1, 0.0),
    ("bar", "Pa"): (1e5, 0.0),
    ("Pa", "bar"): (1e-5, 0.0),
    ("atm", "Pa"): (101325.0, 0.0),
    # Radiation energy prefixes
    ("kJ m**-2", "J m**-2"): (1000.0, 0.0),
    ("J m**-2", "kJ m**-2"): (1e-3, 0.0),
    ("MJ m**-2", "J m**-2"): (1e6, 0.0),
    ("J m**-2", "MJ m**-2"): (1e-6, 0.0),
    ("kWh m**-2", "J m**-2"): (3.6e6, 0.0),
    ("J m**-2", "kWh m**-2"): (1.0 / 3.6e6, 0.0),
    # Humidity / fractions
    ("1", "%"): (100.0, 0.0),
    ("%", "1"): (0.01, 0.0),
    ("%", "m**3 m**-3"): (0.01, 0.0),
    ("m**3 m**-3", "%"): (100.0, 0.0),
    # Wind speed
    ("km h-1", "m s**-1"): (1.0 / 3.6, 0.0),
    ("m s**-1", "km h-1"): (3.6, 0.0),
    ("knot", "m s**-1"): (0.5144444444444445, 0.0),
    ("m s**-1", "knot"): (1.0 / 0.5144444444444445, 0.0),
    # Angles
    ("rad", "degrees"): (180.0 / math.pi, 0.0),
    ("degrees", "rad"): (math.pi / 180.0, 0.0),
    # Specific humidity
    ("g kg**-1", "kg kg**-1"): (1e-3, 0.0),
    ("kg kg**-1", "g kg**-1"): (1000.0, 0.0),
    # Time duration
    ("min", "s"): (60.0, 0.0),
    ("s", "min"): (1.0 / 60.0, 0.0),
    ("h", "s"): (3600.0, 0.0),
    ("s", "h"): (1.0 / 3600.0, 0.0),
}


def normalize_unit_string(unit: str) -> str:
    """
    Normalize a raw provider or CF unit string to canonical notation.

    Parameters
    ----------
    unit : str
        Raw unit string (e.g., ``"kelvin"``, ``"mm/hr"``, ``"W m-2"``, ``"mbar"``).

    Returns
    -------
    str
        Normalized unit identifier (e.g., ``"K"``, ``"mm h-1"``, ``"W m**-2"``, ``"hPa"``).
    """
    cleaned = " ".join(str(unit).strip().split())
    if not cleaned:
        return ""
    return _UNIT_SYNONYMS.get(cleaned.lower(), cleaned)


def canonicalize_variable_name(variable: str) -> str:
    """
    Resolve a variable name, provider alias, or sensor-qualified column to its
    canonical MasharikiWeather variable name.

    Parameters
    ----------
    variable : str
        Raw variable name or alias (e.g., ``"t2m"``, ``"ap"``,
        ``"surface_pressure_S001402"``, ``"uv_index"``).

    Returns
    -------
    str
        Canonical variable name if matched, otherwise the stripped input string.
    """
    raw = str(variable).strip()
    low = raw.lower()
    if low in ALIAS_TO_CANONICAL:
        return ALIAS_TO_CANONICAL[low]

    # Handle sensor-qualified names such as 'surface_pressure_S001402', 'rh_S001', or 'te_sensor_1'
    match = _TRAILING_SENSOR_SUFFIX_RE.match(raw)
    if match:
        base_low = match.group("base").lower()
        if base_low in ALIAS_TO_CANONICAL:
            return ALIAS_TO_CANONICAL[base_low]
    return raw


def resolve_variable_spec(variable: str) -> Optional[VariableSpec]:
    """
    Look up the canonical ``VariableSpec`` for a variable name, alias, or
    sensor-qualified identifier.

    Parameters
    ----------
    variable : str
        Variable name or alias.

    Returns
    -------
    VariableSpec or None
        Matching canonical specification, or ``None`` if unregistered.
    """
    canon = canonicalize_variable_name(variable)
    return CANONICAL_UNITS.get(canon)


def get_aggregation_method(variable: str, *, default: AggregationMethod = "mean") -> AggregationMethod:
    """
    Return the physically conservative temporal aggregation method for a variable.

    Extensive accumulated quantities (e.g., ``total_precipitation`` in ``mm``,
    ``surface_solar_radiation_downwards`` in ``J m**-2``) return ``"sum"``;
    intensive state and rate/flux quantities (e.g., ``2m_temperature``,
    ``precipitation_rate``, ``surface_downwelling_shortwave_flux``,
    ``surface_pressure``) return ``"mean"``; extrema return ``"max"``/``"min"``;
    and static terrain priors return ``"static"``.

    Parameters
    ----------
    variable : str
        Canonical variable name, alias, or sensor-qualified identifier.
    default : {"mean", "sum", "min", "max", "last", "static"}, optional
        Fallback aggregation method when ``variable`` is unregistered.

    Returns
    -------
    str
        Canonical aggregation operator name.
    """
    spec = resolve_variable_spec(variable)
    if spec is None:
        return default
    return spec.aggregation


def get_unit_conversion(
    source_unit: str,
    target_unit: str,
    *,
    step_seconds: Optional[float] = None,
) -> Tuple[float, float]:
    """
    Compute the affine conversion coefficients ``(scale, offset)`` mapping
    ``source_unit`` to ``target_unit`` via :math:`y = \\text{scale} \\cdot x + \\text{offset}`.

    Parameters
    ----------
    source_unit : str
        Input physical unit string.
    target_unit : str
        Target canonical unit string.
    step_seconds : float, optional
        Temporal integration interval :math:`\\Delta t > 0` in seconds, required
        for rate-to-accumulation (``mm h-1 -> mm``) and flux-to-energy
        (``W m**-2 <-> J m**-2``) conversions.

    Returns
    -------
    tuple of (float, float)
        Affine coefficients ``(scale, offset)``.

    Raises
    ------
    ValueError
        If ``step_seconds`` is missing/non-positive for a time-dependent
        conversion, or if the unit pair is physically incompatible/unsupported.
    """
    norm_src = normalize_unit_string(source_unit)
    norm_dst = normalize_unit_string(target_unit)

    if norm_src == norm_dst:
        return (1.0, 0.0)

    if (norm_src, norm_dst) in _STATIC_CONVERSIONS:
        return _STATIC_CONVERSIONS[(norm_src, norm_dst)]

    # Step-dependent rate/flux <-> accumulation conversions
    def _require_step() -> float:
        if step_seconds is None or not math.isfinite(step_seconds) or step_seconds <= 0.0:
            raise ValueError(
                f"Positive finite step_seconds is required to convert '{source_unit}' "
                f"('{norm_src}') to '{target_unit}' ('{norm_dst}'); got step_seconds={step_seconds!r}."
            )
        return float(step_seconds)

    if norm_src == "mm h-1" and norm_dst == "mm":
        dt = _require_step()
        return (dt / 3600.0, 0.0)
    if norm_src == "mm" and norm_dst == "mm h-1":
        dt = _require_step()
        return (3600.0 / dt, 0.0)
    if norm_src == "mm s-1" and norm_dst == "mm":
        dt = _require_step()
        return (dt, 0.0)
    if norm_src == "mm" and norm_dst == "mm s-1":
        dt = _require_step()
        return (1.0 / dt, 0.0)
    if norm_src == "mm d-1" and norm_dst == "mm":
        dt = _require_step()
        return (dt / 86400.0, 0.0)
    if norm_src == "mm" and norm_dst == "mm d-1":
        dt = _require_step()
        return (86400.0 / dt, 0.0)
    if norm_src == "m s**-1" and norm_dst == "mm":
        dt = _require_step()
        return (1000.0 * dt, 0.0)

    if norm_src == "W m**-2" and norm_dst == "J m**-2":
        dt = _require_step()
        return (dt, 0.0)
    if norm_src == "J m**-2" and norm_dst == "W m**-2":
        dt = _require_step()
        return (1.0 / dt, 0.0)
    if norm_src == "MJ m**-2" and norm_dst == "W m**-2":
        dt = _require_step()
        return (1e6 / dt, 0.0)
    if norm_src == "kWh m**-2" and norm_dst == "W m**-2":
        dt = _require_step()
        return (3.6e6 / dt, 0.0)

    raise ValueError(
        f"Unsupported unit conversion from '{source_unit}' (normalized '{norm_src}') "
        f"to '{target_unit}' (normalized '{norm_dst}')."
    )


def convert_series_units(
    series: pd.Series,
    variable: str,
    source_unit: Optional[str] = None,
    *,
    step_seconds: Optional[float] = None,
) -> pd.Series:
    """
    Convert a 1D pandas ``Series`` of shape ``(T,)`` to the canonical unit of
    ``variable``.

    Parameters
    ----------
    series : pd.Series
        Input 1D numeric series of shape ``(T,)``.
    variable : str
        Canonical variable name, alias, or sensor-qualified identifier.
    source_unit : str, optional
        Explicit source unit string. When ``None``, falls back to
        ``series.attrs.get("units")``. If neither is available, returns a copy
        unchanged.
    step_seconds : float, optional
        Temporal step width :math:`\\Delta t` in seconds, required for
        rate/flux-to-accumulation conversions.

    Returns
    -------
    pd.Series
        Converted ``Series`` of shape ``(T,)`` with ``attrs["units"]`` set to
        the canonical unit when resolved.
    """
    spec = resolve_variable_spec(variable)
    if spec is None:
        logger.debug("Unregistered variable '%s'; returning series unchanged.", variable)
        return series.copy()

    effective_unit = source_unit if source_unit is not None else series.attrs.get("units")
    if not effective_unit:
        out = series.copy()
        return out

    scale, offset = get_unit_conversion(
        effective_unit,
        spec.canonical_unit,
        step_seconds=step_seconds,
    )

    if scale == 1.0 and offset == 0.0:
        out = series.copy()
    else:
        numeric = pd.to_numeric(series, errors="coerce").astype(np.float64)
        out = numeric * scale + offset

    new_attrs = dict(series.attrs)
    new_attrs["units"] = spec.canonical_unit
    out.attrs = new_attrs
    return out


def convert_dataframe_units(
    df: pd.DataFrame,
    unit_map: Optional[Mapping[Any, str]] = None,
    *,
    step_seconds: Optional[float] = None,
    inplace: bool = False,
) -> pd.DataFrame:
    """
    Convert columns of a pandas ``DataFrame`` of shape ``(T, C)`` to canonical units.

    Supports both flat single-level column tables (e.g.,
    ``["2m_temperature", "surface_pressure"]``) and 2-level MultiIndex tables
    indexed by ``(station_id, parameter)``. Non-numeric metadata columns and
    unregistered columns are preserved unmodified.

    Parameters
    ----------
    df : pd.DataFrame
        Input tabular observations of shape ``(T, C)``.
    unit_map : mapping, optional
        Mapping from column key, parameter name, or canonical variable name to
        its source unit string. Columns absent from ``unit_map`` fall back to
        their per-column ``attrs["units"]``.
    step_seconds : float, optional
        Temporal step width :math:`\\Delta t` in seconds for rate/flux integration.
    inplace : bool, default False
        If ``True``, mutate ``df`` in place; otherwise operate on a copy.

    Returns
    -------
    pd.DataFrame
        Unit-harmonized DataFrame of shape ``(T, C)``.
    """
    target = df if inplace else df.copy()
    umap = dict(unit_map) if unit_map is not None else {}

    for col in target.columns:
        var_key = str(col[-1]) if isinstance(col, tuple) else str(col)
        spec = resolve_variable_spec(var_key)
        if spec is None:
            continue

        # Resolve source unit with precedence: exact column key -> var_key -> canonical -> attrs
        src_unit: Optional[str] = None
        if col in umap:
            src_unit = umap[col]
        elif var_key in umap:
            src_unit = umap[var_key]
        elif spec.canonical_name in umap:
            src_unit = umap[spec.canonical_name]
        else:
            src_unit = target[col].attrs.get("units")

        if not src_unit:
            continue

        if not (
            pd.api.types.is_numeric_dtype(target[col].dtype)
            or pd.api.types.is_object_dtype(target[col].dtype)
        ):
            continue

        converted = convert_series_units(
            target[col],
            var_key,
            source_unit=src_unit,
            step_seconds=step_seconds,
        )
        target[col] = converted

    return target


def convert_dataset_units(
    ds: xr.Dataset,
    unit_map: Optional[Mapping[str, str]] = None,
    *,
    step_seconds: Optional[float] = None,
) -> xr.Dataset:
    """
    Convert data variables in an xarray ``Dataset`` of shape
    ``(time, [level,] lat, lon)`` to canonical physical units while preserving
    lazy Dask backing and updating ``DataArray.attrs["units"]``.

    Parameters
    ----------
    ds : xr.Dataset
        Input gridded or station-indexed xarray Dataset.
    unit_map : mapping of str to str, optional
        Optional overrides mapping variable name (or canonical name) to its
        source unit string. Variables not listed in ``unit_map`` fall back to
        ``ds[var].attrs.get("units")``.
    step_seconds : float, optional
        Temporal step width :math:`\\Delta t` in seconds, required when
        converting rate/flux units (e.g., ``mm h-1 -> mm`` or ``W m**-2 -> J m**-2``).

    Returns
    -------
    xr.Dataset
        Shallow-copied Dataset with unit-harmonized ``DataArray``s and updated
        ``attrs["units"]`` metadata. The input ``ds`` is not mutated.
    """
    umap = dict(unit_map) if unit_map is not None else {}
    out = ds.copy(deep=False)

    for var_name in list(out.data_vars):
        var_str = str(var_name)
        spec = resolve_variable_spec(var_str)
        if spec is None:
            continue

        da = out[var_name]
        if var_str in umap:
            src_unit: Optional[str] = umap[var_str]
        elif spec.canonical_name in umap:
            src_unit = umap[spec.canonical_name]
        else:
            raw_attr = da.attrs.get("units")
            src_unit = str(raw_attr) if raw_attr is not None else None

        if not src_unit:
            continue

        scale, offset = get_unit_conversion(
            src_unit,
            spec.canonical_unit,
            step_seconds=step_seconds,
        )

        if scale == 1.0 and offset == 0.0:
            converted = da.copy(deep=False)
        else:
            # Cast integer-packed arrays to float while preserving lazy Dask graphs
            work_da = da.astype(np.float64) if np.issubdtype(da.dtype, np.integer) else da
            converted = work_da * scale + offset

        new_attrs = dict(da.attrs)
        new_attrs["units"] = spec.canonical_unit
        out[var_name] = converted.assign_attrs(new_attrs)

    return out


# ---------------------------------------------------------------------------
# Physical Bounds Validation & Sentinel Detection (Asset Check Gates)
# ---------------------------------------------------------------------------


def _to_float_array(values: Any) -> np.ndarray:
    """Coerce scalar, sequence, Series, ndarray, or DataArray to a 1D float64 view."""
    if isinstance(values, xr.DataArray):
        arr = np.asarray(values.values, dtype=np.float64)
    elif isinstance(values, pd.Series):
        arr = pd.to_numeric(values, errors="coerce").to_numpy(dtype=np.float64, copy=False)
    else:
        arr = np.asarray(values, dtype=np.float64)
    return arr


def check_sentinel_values(
    values: Any,
    *,
    sentinels: Sequence[float] = DEFAULT_SENTINEL_VALUES,
    atol: float = 1e-3,
) -> Tuple[bool, int]:
    """
    Detect unmasked missing-value sentinels (e.g., ``-9999.9``, ``-9999``,
    ``-999.9``) in an array-like payload of arbitrary shape ``(...)``.

    Parameters
    ----------
    values : array-like
        Scalar, NumPy array, pandas ``Series``, or xarray ``DataArray``.
    sentinels : sequence of float, optional
        Sentinel values to flag. Defaults to ``(-9999.9, -9999.0, -999.9)``.
    atol : float, default 1e-3
        Absolute matching tolerance for float32/float64 sentinel comparisons
        (``np.float32(-9999.9)`` differs from ``-9999.9`` by ``~3.9e-4``).

    Returns
    -------
    tuple of (bool, int)
        ``(passed, sentinel_count)`` where ``passed`` is ``True`` iff
        ``sentinel_count == 0``.
    """
    arr = _to_float_array(values)
    finite_mask = np.isfinite(arr)
    if not np.any(finite_mask):
        return (True, 0)

    finite_vals = arr[finite_mask]
    matched = np.zeros(finite_vals.shape, dtype=bool)
    for sentinel in sentinels:
        matched |= np.isclose(finite_vals, float(sentinel), rtol=0.0, atol=atol)

    count = int(np.sum(matched))
    return (count == 0, count)


def mask_sentinel_values(
    values: Any,
    *,
    sentinels: Sequence[float] = DEFAULT_SENTINEL_VALUES,
    atol: float = 1e-3,
) -> Any:
    """
    Replace detected missing-value sentinels with ``np.nan``, preserving
    container type and metadata attributes.

    Parameters
    ----------
    values : pd.Series, xr.DataArray, or array-like
        Input numeric container of shape ``(...)``.
    sentinels : sequence of float, optional
        Sentinel values to mask to ``np.nan``.
    atol : float, default 1e-3
        Absolute tolerance for float32/float64 sentinel matching.

    Returns
    -------
    pd.Series, xr.DataArray, or np.ndarray
        Container of identical shape with sentinel entries replaced by ``np.nan``.
    """
    if isinstance(values, xr.DataArray):
        work = values.astype(np.float64) if np.issubdtype(values.dtype, np.integer) else values
        mask = xr.zeros_like(work, dtype=bool)
        for sentinel in sentinels:
            mask = mask | (np.abs(work - float(sentinel)) <= atol)
        return work.where(~mask).assign_attrs(dict(values.attrs))

    if isinstance(values, pd.Series):
        arr = pd.to_numeric(values, errors="coerce").to_numpy(dtype=np.float64, copy=True)
        matched = np.zeros(arr.shape, dtype=bool)
        finite = np.isfinite(arr)
        for sentinel in sentinels:
            matched[finite] |= np.isclose(arr[finite], float(sentinel), rtol=0.0, atol=atol)
        arr[matched] = np.nan
        out = pd.Series(arr, index=values.index, name=values.name)
        out.attrs = dict(values.attrs)
        return out

    arr = np.array(values, dtype=np.float64, copy=True)
    matched = np.zeros(arr.shape, dtype=bool)
    finite = np.isfinite(arr)
    for sentinel in sentinels:
        matched[finite] |= np.isclose(arr[finite], float(sentinel), rtol=0.0, atol=atol)
    arr[matched] = np.nan
    return arr


def check_physical_bounds(
    values: Any,
    variable: str,
    *,
    include_sentinels: bool = True,
    sentinels: Sequence[float] = DEFAULT_SENTINEL_VALUES,
    sentinel_atol: float = 1e-3,
    allow_inf: bool = False,
) -> Tuple[bool, int]:
    """
    Validate that all non-NaN entries of ``values`` lie within the canonical
    physical bounds ``[physical_min, physical_max]`` for ``variable`` and
    contain no unmasked sentinel values or non-finite infinities.

    Parameters
    ----------
    values : array-like
        Numeric array, pandas ``Series``, xarray ``DataArray``, or scalar of
        arbitrary shape ``(...)``.
    variable : str
        Canonical variable name, alias, or sensor-qualified identifier.
    include_sentinels : bool, default True
        If ``True``, also flag values matching ``sentinels`` even when a
        variable has wide or unbounded limits.
    sentinels : sequence of float, optional
        Sentinel values to detect when ``include_sentinels=True``.
    sentinel_atol : float, default 1e-3
        Absolute tolerance for float32/float64 sentinel detection.
    allow_inf : bool, default False
        If ``False``, treat ``+inf`` and ``-inf`` as bound violations.

    Returns
    -------
    tuple of (bool, int)
        ``(passed, violation_count)`` where ``passed`` is ``True`` iff
        ``violation_count == 0``. ``NaN`` entries represent valid missing data
        and are never counted as violations.
    """
    arr = _to_float_array(values)
    if arr.size == 0:
        return (True, 0)

    not_nan = ~np.isnan(arr)
    if not np.any(not_nan):
        return (True, 0)

    vals = arr[not_nan]
    violations = np.zeros(vals.shape, dtype=bool)

    inf_mask = np.isinf(vals)
    if not allow_inf:
        violations |= inf_mask

    finite_mask = ~inf_mask
    finite_vals = vals[finite_mask]

    spec = resolve_variable_spec(variable)
    if spec is not None and finite_vals.size > 0:
        oob = np.zeros(finite_vals.shape, dtype=bool)
        if spec.physical_min is not None:
            oob |= finite_vals < spec.physical_min
        if spec.physical_max is not None:
            oob |= finite_vals > spec.physical_max
        violations[finite_mask] |= oob

    if include_sentinels and finite_vals.size > 0:
        sent_mask = np.zeros(finite_vals.shape, dtype=bool)
        for sentinel in sentinels:
            sent_mask |= np.isclose(finite_vals, float(sentinel), rtol=0.0, atol=sentinel_atol)
        violations[finite_mask] |= sent_mask

    count = int(np.sum(violations))
    return (count == 0, count)


__all__ = [
    "AggregationMethod",
    "ALIAS_TO_CANONICAL",
    "CANONICAL_UNITS",
    "DEFAULT_SENTINEL_VALUES",
    "PHYSICAL_BOUNDS",
    "VariableSpec",
    "canonicalize_variable_name",
    "check_physical_bounds",
    "check_sentinel_values",
    "convert_dataframe_units",
    "convert_dataset_units",
    "convert_series_units",
    "get_aggregation_method",
    "get_unit_conversion",
    "mask_sentinel_values",
    "normalize_unit_string",
    "resolve_variable_spec",
]
