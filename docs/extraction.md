# Step 2: Data Extraction Pipelines (In-Situ Stations & Gridded Products)

The extraction layer in `masharikiweather/extract/pipelines.py` (`extract_stations`, `extract_gridded`, `pull_weather_data`) and `masharikiweather/extract/apis/` provides data pipelines for downloading, validating, and formatting meteorological data from ground weather stations, satellites, and numerical reanalysis models across Africa.

> **Sequential Workflow Position:**
> 1. **Step 1: Credentials & Environment Setup** ([credentials.md](credentials.md))
> 2. **Step 2: Data Extraction Pipelines** (This guide)
> 3. **Step 3: Dataset Ingestion & Data Interface** ([dataset_user_guide.md](dataset_user_guide.md))
> 4. **Step 4: System Architecture & Physical Standards** ([architecture.md](architecture.md))
> 5. **Step 5: Adding a New Extractor and Dagster Composition** ([extensibility_and_dagster.md](extensibility_and_dagster.md))
>
> **Why Extraction Comes First:** MasharikiWeather is an offline-first dataset engine. Before you instantiate `MasharikiWeatherDataset(root_dir=DATA_DIR, ...)` in Step 3 to query observation matrices or construct ML graphs, the raw observation files and gridded products must first be extracted into your target directory (`DATA_DIR`). This guide covers the extraction workflows for all 13 built-in providers registered in `SourceRegistry`.

---

## Data Sources Overview

### In-Situ Weather Stations

| Source Name | Source Key | Output Format | Default Storage Location | Provider / Service |
|---|---|---|---|---|
| TAHMO | `tahmo` | Parquet | `{root_dir}/obs/tahmo/{controlled\|raw}/` | Trans-African Hydro-Meteorological Observatory |
| Copernicus In-Situ | `cds_insitu` | Parquet | `{root_dir}/obs/cds_insitu/` | Copernicus Climate Data Store |
| NOAA GHCN (Daily & Hourly) | `ghcn` | Parquet | `{root_dir}/obs/ghcn/` | NOAA National Centers for Environmental Information |

### Atmospheric Reanalysis

| Source Name | Source Key | Output Format | Default Storage Location | Provider / Service |
|---|---|---|---|---|
| ECMWF ERA5 | `era5` | Zarr / NetCDF4 | `{root_dir}/gridded/era5/` | Google Cloud ARCO / ECMWF CDS / CADL |
| CAMS Reanalysis | `cams` | Parquet | `{root_dir}/obs/cams/` | Copernicus Atmosphere Monitoring Service (via Open-Meteo AQ) |
| NASA MERRA-2 | `merra2` | Parquet | `{root_dir}/obs/merra2/` | NASA Goddard Earth Sciences (GES DISC) |
| Open-Meteo | `open_meteo` | Parquet | `{root_dir}/obs/open_meteo/` | Open-Meteo Historical Reanalysis API |

### Satellites

| Source Name | Source Key | Output Format | Default Storage Location | Provider / Instrument |
|---|---|---|---|---|
| NASA IMERG | `imerg` | Zarr | `{root_dir}/gridded/imerg/` | NASA Global Precipitation Measurement (GPM) |
| EUMETSAT LandSAF | `landsaf` | Parquet | `{root_dir}/obs/landsaf/` | EUMETSAT Satellite Application Facility |
| NASA POWER | `nasa_power` | Parquet | `{root_dir}/obs/nasa_power/` | NASA Prediction of Worldwide Energy Resources |
| EU PVGIS | `pvgis` | Parquet | `{root_dir}/obs/pvgis/` | European Commission Joint Research Centre |
| CM SAF SARAH-3 | `sarah3` | Parquet | `{root_dir}/obs/sarah3/` | EUMETSAT Climate Monitoring SAF |
| Sentinel-5P TROPOMI | `tropomi` | Parquet | `{root_dir}/obs/tropomi/` | ESA / Copernicus Sentinel-5 Precursor |

---

## Request Concurrency and Rate Limiting

External weather APIs enforce rate limits and connection caps. The extraction layer manages these automatically:

* **Station Network Concurrency & Retries:** `TAHMOExtractor` defaults to `max_workers=4` (capped at `16`, and `24` for GHCN) with per-request rate limiting and automatic retries (`retry_delay=120.0` seconds for TAHMO, configurable via `TAHMO_RETRY_DELAY` and `TAHMO_RETRIES`). Temporary TLS inspection bypass is available via `verify_ssl=False` or `TAHMO_VERIFY_SSL=false`.
* **Coordinates, Cadence & Physical Units:** All extractors accept `SpatialBoundingBox(lat_min, lat_max, lon_min, lon_max)` or `[lat_min, lon_min, lat_max, lon_max]` in WGS 84 (EPSG:4326). `TAHMOExtractor` retrieves observations at TAHMO's native 5-minute resolution (`dataset="controlled"` masks `quality != 1` to `NaN`; `dataset="raw"` keeps unmasked records). Extracts are scoped automatically into `{output_dir}/{dataset}/` alongside a persistent `manifest.json` recording the tier, quality-control status, and artifact provenance; pass `include_quality_flags=True` to retain companion `<variable>_quality_flag` columns. Harmonized outputs (`harmonize=True`) standardize temperature to `degC`, accumulated precipitation to `mm`, pressure to `Pa` (converting TAHMO native `kPa` to `Pa`), TAHMO relative humidity (`[0, 1]`) to `%`, and recognize both `ra` and legacy `sr` for TAHMO shortwave flux.
* **Copernicus CDS Adaptive Chunking:** Legacy CDS NetCDF4 downloads (`data_format="netcdf4"`) start with 5-day chunks and automatically shrink the chunk size (down to 1 day) if the CDS server rejects a large request.
* **NASA Earthdata Authentication:** IMERG and MERRA-2 use `earthaccess` to read `~/.netrc` or `EARTHDATA_USERNAME` / `EARTHDATA_PASSWORD` environment variables non-interactively.

---

## ERA5 Ingestion Priority Cascade

ECMWF ERA5 provides hourly global atmospheric reanalysis. Because data providers vary significantly in latency, server quotas, and data format, MasharikiWeather implements an automated three-tiered priority cascade:

```text
               extract_gridded(source="era5", ...)
                              |
               User Specified Explicit Backend?
               /                              \
            Yes                                No (Default Priority Cascade)
             |                                              |
     Respect Explicit Flag                     1. Check Google Cloud ARCO
    (use_google_arco=True,                     (gs://gcp-public-data-arco-era5/...)
     use_legacy=True,                          - Verify end_date <= data horizon
     use_cds_arco=True)                        - Verify requested variables exist
                                                            |
                                              +-------------+-------------+
                                              |                           |
                                           Available                 Unavailable / Lagging
                                              |                           |
                                      Extract from               2. Fallback to CDS Legacy
                                      Google ARCO                (NetCDF4, adaptive chunking)
                                                                          |
                                                          +---------------+---------------+
                                                          |                               |
                                                       Success                         Failure / Quota
                                                          |                               |
                                                       Return                     3. Fallback to CDS ARCO
                                                       Dataset                    (obstore, CADL endpoints)
```

### Cascade Backend Tiers

1. **Tier 1: Google Cloud ARCO (`use_google_arco=True`):**
   Reads directly from the public Google Cloud ARCO-ERA5 Zarr store (`gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3`) via `gcsfs` and `xarray`.
   * **Advantages:** High throughput, sub-second temporal slicing, and zero user quota constraints.
   * **Dynamic Availability Check:** The system inspects the store's temporal coordinates to ensure the requested `end_date` is available (Google Cloud ARCO has a typical 15- to 90-day operational lag) and confirms that all requested variables exist in the store. If the requested dates exceed the catalog or a network error occurs, the cascade automatically advances to Tier 2.

2. **Tier 2: Copernicus CDS Legacy API (`use_legacy=True`):**
   Requests data from the official Copernicus Climate Data Store using `cdsapi` and `data_format="netcdf4"`.
   * **Advantages:** Real-time availability up to 5 days before the present date; bypasses external `cfgrib` C-library dependencies by decoding NetCDF4 via `netcdf4` and `h5netcdf`.
   * **Adaptive Chunking:** Automatically segments queries into 1- to 5-day windows to prevent server timeouts. If CDS quotas are exceeded or credentials are absent, the cascade advances to Tier 3.

3. **Tier 3: Copernicus CDS ARCO via `obstore` (`use_cds_arco=True`):**
   Streams analysis-ready cloud Zarr stores from ECMWF CADL endpoints using `obstore` with query-aware routing (`geoChunked` for localized station extraction, `timeChunked` for broad spatial maps).

### Direct User Overrides

Users can bypass the automated cascade at any time by supplying direct boolean flags:
* `use_google_arco=True`: Forces Google Cloud ARCO extraction.
* `use_legacy=True` (or `force_cds=True`): Forces Copernicus CDS NetCDF4 extraction.
* `use_cds_arco=True`: Forces Copernicus CDS CADL ARCO extraction via `obstore`.

---

## CADL ARCO vs CDS GRIB Variable Name Resolution

ECMWF CADL ARCO Zarr stores use different short names from legacy CDS GRIB files (for example, `t2m`, `u10`, `v10`, `d2m` in CADL versus `2t`, `10u`, `10v`, `2d` in GRIB). The ERA5 extractor maps any requested canonical name, alias, CADL name, or GRIB code to whichever key is present in the store and standardizes output variables to canonical names when `harmonize=True`.

### ERA5 Variable Cross-Reference Matrix

| Physical Parameter | Canonical Name | Legacy CDS GRIB Code | CADL ARCO Zarr Code | Stream |
|---|---|---|---|---|
| 2-Metre Temperature | `2m_temperature` | `2t` | `t2m` | Surface (`sfc`) |
| 2-Metre Dewpoint Temperature | `2m_dewpoint_temperature` | `2d` | `d2m` | Surface (`sfc`) |
| 10m U-Wind Component | `10m_u_component_of_wind` | `10u` | `u10` | Surface (`sfc`) |
| 10m V-Wind Component | `10m_v_component_of_wind` | `10v` | `v10` | Surface (`sfc`) |
| 100m U-Wind Component | `100m_u_component_of_wind` | `100u` | `u100` | Surface (`sfc`) |
| 100m V-Wind Component | `100m_v_component_of_wind` | `100v` | `v100` | Surface (`sfc`) |
| Total Precipitation | `total_precipitation` | `tp` | `tp` | Surface (`sfc`) |
| Convective Precipitation | `convective_precipitation` | `cp` | `cp` | Surface (`sfc`) |
| Large-Scale Precipitation | `large_scale_precipitation` | `lsp` | `lsp` | Surface (`sfc`) |
| Surface Pressure | `surface_pressure` | `sp` | `sp` | Surface (`sfc`) |
| Mean Sea Level Pressure | `mean_sea_level_pressure` | `msl` | `msl` | Surface (`sfc`) |
| Surface Solar Radiation Downwards | `surface_solar_radiation_downwards` | `ssrd` | `ssrd` | Surface (`sfc`) |
| Top-of-Atmosphere Incident Solar Radiation | `toa_incident_solar_radiation` | `tisr` | `tisr` | Surface (`sfc`) |
| Total Cloud Cover | `total_cloud_cover` | `tcc` | `tcc` | Surface (`sfc`) |
| Total Column Water Vapour | `total_column_water_vapour` | `tcwv` | `tcwv` | Surface (`sfc`) |
| Convective Available Potential Energy | `convective_available_potential_energy` | `cape` | `cape` | Surface (`sfc`) |
| Convective Inhibition | `convective_inhibition` | `cin` | `cin` | Surface (`sfc`) |
| Sea Surface Temperature | `sea_surface_temperature` | `sst` | `sst` | Surface (`sfc`) |
| Volumetric Soil Water Layer 1 | `volumetric_soil_water_layer_1` | `swvl1` | `swvl1` | Surface (`sfc`) |
| Soil Temperature Level 1 | `soil_temperature_level_1` | `stl1` | `stl1` | Surface (`sfc`) |
| Significant Wave Height | `significant_height_of_combined_wind_waves_and_swell` | `swh` | `swh` | Waves (`wav`) |
| Mean Wave Direction | `mean_wave_direction` | `mwd` | `mwd` | Waves (`wav`) |
| Mean Wave Period | `mean_wave_period` | `mwp` | `mwp` | Waves (`wav`) |
| Geopotential (Pressure Levels) | `geopotential` | `z` | `z` | Pressure (`pl`) |
| Temperature (Pressure Levels) | `temperature` | `t` | `t` | Pressure (`pl`) |
| U-Wind Component (Pressure Levels) | `u_component_of_wind` | `u` | `u` | Pressure (`pl`) |
| V-Wind Component (Pressure Levels) | `v_component_of_wind` | `v` | `v` | Pressure (`pl`) |
| Specific Humidity (Pressure Levels) | `specific_humidity` | `q` | `q` | Pressure (`pl`) |
| Relative Humidity (Pressure Levels) | `relative_humidity` | `r` | `r` | Pressure (`pl`) |
| Vertical Velocity (Pressure Levels) | `vertical_velocity` | `w` | `w` | Pressure (`pl`) |

### Automated Multi-Stream Extraction

When requested variables span multiple CADL streams (such as combining surface `2m_temperature` from `sfc`, wave `significant_height_of_combined_wind_waves_and_swell` from `wav`, and upper-air `geopotential` from `pl`), the extractor detects the required streams, queries each target store independently, and merges the resulting slices into a unified `xr.Dataset`.

---

## Source Parameter Validation and UserWarnings

To prevent runtime crashes and silent failures, each extractor maintains a capability registry defining the physical parameters it provides. When an unsupported variable is requested (e.g., requesting `temperature` from `source="imerg"`), MasharikiWeather issues an informative `UserWarning`:

```text
UserWarning: Variable 'temperature' is not provided by source 'imerg'.
Available variables: ['precipitation', 'precipitation_amount', 'precipitationcal', 'total_precipitation'].
```

### Supported Variable Inventory by Built-In Source

All 13 built-in sources are registered in `SourceRegistry` (additional sources such as CHIRPS or TAMSAT can be plugged in via `@register_source` as described in [Step 5](extensibility_and_dagster.md)). Point reanalysis and satellite extractors can be instantiated directly via their canonical classes (`CAMS`, `MERRA2`, `OpenMeteo`, `NASAPower`, `PVGIS`, `SARAH3`, `LANDSAF`, `TROPOMI`) or dynamically via `SourceRegistry.create_extractor(source, ...)`.

| Source Key | Canonical Class | Supported Physical Parameters |
|---|---|---|
| `tahmo` | `TAHMOExtractor` | Complete 33-variable TAHMO catalog (`2m_temperature`, `total_precipitation`, `surface_pressure`, `relative_humidity`, `surface_downwelling_shortwave_flux`, etc.) |
| `ghcn` | `GHCNExtractor` | Daily & hourly: `2m_temperature`, `2m_temperature_max`, `2m_temperature_min`, `2m_dewpoint_temperature`, `total_precipitation`, `wind_speed`, `surface_pressure`, `relative_humidity` |
| `cds_insitu` | `CDSInSituExtractor` | `2m_temperature`, `2m_dewpoint_temperature`, `total_precipitation`, `surface_pressure`, `mean_sea_level_pressure`, `relative_humidity`, `wind_speed` |
| `era5` | `ERA5Extractor` | All surface, wave, and pressure level variables listed in the Cross-Reference Matrix |
| `imerg` | `IMERGExtractor` | `total_precipitation`, `precipitation_rate`, `uncalibrated_precipitation`, `high_quality_precipitation`, `precipitation_error`, `probability_liquid_precipitation` |
| `cams` | `CAMS` | `aerosol_optical_depth`, `dust`, `pm2_5`, `pm10`, `nitrogen_dioxide`, `ozone`, `sulphur_dioxide`, `carbon_monoxide` (Copernicus Atmosphere Monitoring Service) |
| `merra2` | `MERRA2` | `2m_temperature`, `10m_u_component_of_wind`, `10m_v_component_of_wind`, `total_precipitation`, `surface_pressure`, `mean_sea_level_pressure`, `specific_humidity`, `aerosol_optical_depth` |
| `open_meteo` | `OpenMeteo` | `2m_temperature`, `relative_humidity`, `2m_dewpoint_temperature`, `total_precipitation`, `surface_pressure`, `wind_speed`, `wind_direction`, `surface_downwelling_shortwave_flux` (Open-Meteo) |
| `nasa_power` | `NASAPower` | `2m_temperature`, `2m_dewpoint_temperature`, `relative_humidity`, `total_precipitation`, `wind_speed`, `wind_direction`, `surface_pressure`, `surface_downwelling_shortwave_flux` |
| `pvgis` | `PVGIS` | `surface_downwelling_shortwave_flux`, `direct_normal_irradiance`, `diffuse_horizontal_irradiance`, `2m_temperature`, `wind_speed` |
| `sarah3` | `SARAH3` | `surface_downwelling_shortwave_flux`, `direct_normal_irradiance`, `direct_horizontal_irradiance` (EUMETSAT CM SAF SARAH-3) |
| `landsaf` | `LANDSAF` | `skin_temperature`, `surface_downwelling_shortwave_flux`, `surface_albedo`, `fractional_vegetation_cover` |
| `tropomi` | `TROPOMI` | `nitrogen_dioxide`, `carbon_monoxide`, `ozone`, `sulphur_dioxide`, `methane` |

---

## Code Examples

### 1. Default ERA5 Priority Cascade

```python
from masharikiweather.extract.pipelines import extract_gridded

# Default cascade: attempts Google Cloud ARCO, falls back to CDS NetCDF4, then CDS ARCO
ds_era5 = extract_gridded(
    source="era5",
    start_date="2023-01-01",
    end_date="2023-01-07",
    bbox=[-5.0, 33.0, 5.0, 42.0],  # [lat_min, lon_min, lat_max, lon_max]
    variables=["2m_temperature", "total_precipitation", "surface_pressure"],
    output_dir="./mashariki-data/gridded/era5",
    save_zarr=True,
)
```

### 2. Direct Backend Selection via `ERA5Extractor.extract(...)`

All ERA5 backends are accessed through the single canonical `ERA5Extractor.extract(...)` method (or via `extract_gridded(source="era5", ...)`). The default legacy CDS download format is `data_format="netcdf4"`.

```python
from masharikiweather.extract.apis.base import SpatialBoundingBox
from masharikiweather.extract.apis.era5 import ERA5Extractor

ea_bbox = SpatialBoundingBox(lat_min=-5.0, lat_max=5.0, lon_min=33.0, lon_max=42.0)
era5 = ERA5Extractor(output_dir="./mashariki-data/gridded/era5")

# Force Google Cloud ARCO extraction
ds_google = era5.extract(
    start_date="2023-01-01",
    end_date="2023-01-07",
    bbox=ea_bbox,
    variables=["2m_temperature", "total_precipitation"],
    use_google_arco=True,
    save_zarr=False,
)

# Force Copernicus CDS Legacy API with NetCDF4 default format and adaptive chunking
ds_cds = era5.extract(
    start_date="2023-01-01",
    end_date="2023-01-07",
    bbox=ea_bbox,
    variables=["2m_temperature", "total_precipitation"],
    use_legacy=True,
    data_format="netcdf4",
    chunk_days=5,
    save_zarr=False,
)

# Force Copernicus CDS CADL ARCO via obstore
ds_arco = era5.extract(
    start_date="2023-01-01",
    end_date="2023-01-07",
    bbox=ea_bbox,
    variables=["2m_temperature", "total_precipitation"],
    use_cds_arco=True,
    chunking="geo",
    save_zarr=False,
)
```

### 3. TAHMO Extraction with Server-Respecting Concurrency

```python
from masharikiweather import extract_stations
from masharikiweather.extract.apis.base import EAST_AFRICA_BBOX
from masharikiweather.extract.apis.tahmo import TAHMOExtractor

# Option A: Canonical top-level station extractor (default 4 workers, capped at 16)
tahmo_files = extract_stations(
    source="tahmo",
    start_date="2023-01-01",
    end_date="2023-12-31",
    bbox=EAST_AFRICA_BBOX,
    variables=["2m_temperature", "total_precipitation", "relative_humidity"],
    output_dir="./mashariki-data/obs/tahmo",
)

# Option B: Direct single-station or subset extraction via TAHMOExtractor.extract(...)
tahmo = TAHMOExtractor(output_dir="./mashariki-data/obs/tahmo")  # writes into .../controlled/
station_frames = tahmo.extract(
    start_date="2023-01-01",
    end_date="2023-01-07",
    stations=["TA00001"],
    save_parquet=False,
)

# Option C: Raw (unmasked) TAHMO extraction with companion quality flags (writes into .../raw/)
raw_tahmo_files = extract_stations(
    source="tahmo",
    dataset="raw",
    include_quality_flags=True,
    start_date="2023-01-01",
    end_date="2023-01-07",
    bbox=EAST_AFRICA_BBOX,
    output_dir="./mashariki-data/obs/tahmo",
)
```

### 4. Point Reanalysis and Satellite Sources (`SourceRegistry` & Canonical Classes)

Instantiate auxiliary reanalysis and satellite sources via `SourceRegistry.create_extractor(...)` or their canonical classes (`CAMS`, `MERRA2`, `OpenMeteo`, `NASAPower`, `PVGIS`, `SARAH3`, `LANDSAF`, `TROPOMI`):

```python
from masharikiweather.extract.apis.reanalysis import CAMS, OpenMeteo
from masharikiweather.extract.apis.registry import SourceRegistry
from masharikiweather.extract.apis.satellite import NASAPower, SARAH3

# Direct canonical class instantiation
om = OpenMeteo(cache_dir="./mashariki-data/cache/open_meteo")
df_om = om.extract(
    lat=-1.286,
    lon=36.817,
    start_date="2023-01-01",
    end_date="2023-01-07",
    variables=["2m_temperature", "total_precipitation"],
)

# Dynamic instantiation via SourceRegistry
power = SourceRegistry.create_extractor("nasa_power", cache_dir="./mashariki-data/cache/nasa_power")
```

### 5. NASA IMERG Satellite Precipitation

```python
# Automatic transition between V07 Final Run (< 2025-10-01) and V07 Late Run (>= 2025-10-01)
ds_imerg = extract_gridded(
    source="imerg",
    start_date="2023-01-01",
    end_date="2023-01-02",
    bbox=[-5.0, 33.0, 5.0, 42.0],  # [lat_min, lon_min, lat_max, lon_max]
    output_dir="./mashariki-data/gridded/imerg",
    save_zarr=True,
)
```

### 6. Combined In-Situ and Reanalysis Extraction

```python
from masharikiweather.extract.pipelines import pull_weather_data
from masharikiweather.extract.apis.base import EAST_AFRICA_BBOX

# Extract ground observations and gridded reanalysis in a single coordinated pipeline
result = pull_weather_data(
    start_date="2023-01-01",
    end_date="2023-01-03",
    bbox=EAST_AFRICA_BBOX,
    station_source="tahmo",
    gridded_source="era5",
    station_variables=["2m_temperature", "total_precipitation"],
    gridded_variables=["2m_temperature", "total_precipitation", "surface_pressure"],
    output_dir="./mashariki-data",
)

print("Station observations saved to:", result["stations"])
print("Gridded reanalysis saved to:", result["gridded"])
```
