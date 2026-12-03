# Step 4: System Architecture, Physical Conservation & CF Standards

MasharikiWeather is designed as a modular framework separating data ingestion and extraction from data loading, alignment, and downstream machine learning preparation.

> **Sequential Workflow Position:**
> 1. **Step 1: Credentials & Environment Setup** ([credentials.md](credentials.md))
> 2. **Step 2: Data Extraction Pipelines** ([extraction.md](extraction.md))
> 3. **Step 3: Dataset Ingestion & Data Interface** ([dataset_user_guide.md](dataset_user_guide.md))
> 4. **Step 4: System Architecture & Physical Standards** (This reference)
> 5. **Step 5: Adding a New Extractor and Dagster Composition** ([extensibility_and_dagster.md](extensibility_and_dagster.md))

The architecture is tailored to the observational, meteorological, and topographic characteristics of the African continent.

---

## System Overview

```text
                                 External Data Providers
       [TAHMO DataHub]   [Copernicus CDS / CADL]   [Google Cloud ARCO]   [NASA Earthdata]   [NOAA NCEI]
              |                     |                       |                     |              |
              +---------------------+-----------------------+---------------------+--------------+
                                                |
                                                v
                                Extraction Layer (masharikiweather/extract/pipelines.py & apis/)
       +-----------------------------------------------------------------------------------------+
       | - Declarative SourceRegistry & @register_source plugin discovery (13 built-in sources)  |
       | - Automated BYOK credential discovery (.env, ~/.cdsapirc, ~/.netrc, environment vars)    |
       | - ERA5 Ingestion Priority Cascade (Google Cloud ARCO -> CDS NetCDF4 -> CDS ARCO obstore)|
       | - Bidirectional CADL ARCO / CDS GRIB variable name resolution (t2m / 2t -> 2m_temp)     |
       | - Canonical unit harmonization (degC, mm, Pa) and SpatialBoundingBox [lat_min..lon_max] |
       | - Server-respecting concurrency (TAHMO default 4, cap 16; GHCN cap 24; connection pool) |
       | - Adaptive temporal chunking (5 days down to 1 day on request limits, netcdf4 default)  |
       | - Lazy Dagster orchestration with blocking @asset_check gates and refresh sensors       |
       +-----------------------------------------------------------------------------------------+
                                                |
                                                v
                                 Local Storage ({root_dir}/)
       +-----------------------------------------------------------------------------------------+
       | - obs/{source}/{year}.parquet           (Two-level MultiIndex: station_id, parameter)   |
       | - gridded/{source}/{year}.zarr        (or {year-month}.zarr; Zarr v3, consolidated=False, WGS 84)|
       | - metadata/stations.parquet & installation.parquet (Station inventory with topographic priors)   |
       | - metadata/parameters.parquet           (Source-scoped parameter inventories)           |
       | - topography/africa_topography.zarr     (17 continental multi-scale terrain channels)   |
       +-----------------------------------------------------------------------------------------+
                                                |
                                                v
                              Dataset Interface (masharikiweather/dataset.py)
       +-----------------------------------------------------------------------------------------+
       | - MasharikiWeatherDataset(root, years, freq, source_obs, extended_topo_vars, ...)        |
       | - Topography reading from Hugging Face (fsspec) or local Zarr / native ZipStore         |
       | - Station topography interpolation onto station coordinates                             |
       | - Continuous cyclical aspect encoding (Aspect_sin, Aspect_cos)                          |
       | - Operational station start_date and physical station name resolution                   |
       | - Conservative resampling (sum with min_count=1, mean, min, max, circular_mean)         |
       | - Spatial interpolation at stations: get_gridded_for_stations()                         |
       +-----------------------------------------------------------------------------------------+
                                                |
                                                v
                                 Downstream ML & Modeling Workflows
       +-----------------------------------------------------------------------------------------+
       | - Export NumPy arrays, pandas DataFrames, and xarray Datasets                           |
       | - Compatible with PyTorch, PyTorch Geometric, TensorFlow, and JAX pipelines             |
       +-----------------------------------------------------------------------------------------+
```

---

## Core Architectural Pillars

### 1. Ingestion and Extraction Layer (`masharikiweather/extract/`)

The extraction layer provides modular extractors for ground weather stations, satellites, and numerical reanalysis models:
* **Automated Credential Discovery:** Implements a Bring Your Own Key (BYOK) model. Credentials are automatically resolved from function arguments, shell environment variables (`CDSAPI_KEY`, `TAHMO_API_KEY`, `EARTHDATA_USERNAME`, `HF_TOKEN`), standard configuration files (`~/.cdsapirc`, `~/.netrc`), or local `.env` files without hardcoded secrets.
* **Concurrency Controls:** Requests use bounded thread concurrency (`max_workers=4` by default, capped at `16` for TAHMO and `24` for GHCN), inter-request pacing delays, and exponential backoff on HTTP 429 status codes.
* **Adaptive Temporal Chunking:** For legacy Copernicus CDS API requests (`data_format="netcdf4"` default), queries start at 5-day intervals. If CDS returns a request-size-exceeded error, the chunk window automatically decreases (4 days, 3 days, down to 1 day) to prevent download failures.
* **Canonical Physical Units & Spatial Bounds:** Harmonized datasets standardize temperatures to `degC`, accumulated precipitation to `mm`, and atmospheric pressure to `Pa`. Spatial queries use `SpatialBoundingBox(lat_min, lat_max, lon_min, lon_max)` or the canonical sequence order `[lat_min, lon_min, lat_max, lon_max]` in WGS 84 (EPSG:4326).
* **Unified Validity Masks:** Both `get_source_observations(..., return_mask=True)` and `get_gridded_for_stations(...)` return boolean `mask_df` frames where `True=valid` and `False=missing`.
* **Declarative Plugin Registry & Operational Dagster Composition:** Every data source is described by a frozen `SourceSpec` in `SourceRegistry`. Third-party extractors and operational Dagster pipelines are detailed in [Step 5: Adding a New Extractor and Dagster Composition](extensibility_and_dagster.md).

---

### 2. ERA5 Priority Cascade & CADL Variable Resolution

Reanalysis extraction from ECMWF ERA5 features an automated three-tiered backend cascade that operates dynamically when users do not provide direct backend preferences:

```text
   extract_gridded(source="era5", ...)
                  |
        Explicit backend flag?
        /                    \
     Yes                      No (Default Priority Cascade)
      |                                    |
   Respect                     1. Check Google Cloud ARCO Availability
   User Choice                 (gs://gcp-public-data-arco-era5/...)
                               - Verify requested end_date is in range
                               - Verify requested variables exist
                                           |
                               +-----------+-----------+
                               |                       |
                            Available             Unavailable / Lagging
                               |                       |
                           Extract from           2. Fallback to CDS Legacy
                           Google ARCO            (NetCDF4 format, adaptive chunking)
                                                       |
                                           +-----------+-----------+
                                           |                       |
                                        Success                 Failure / Quota
                                           |                       |
                                        Return            3. Fallback to CDS ARCO
                                        Dataset           (obstore, CADL endpoints)
```

#### CADL ARCO vs CDS GRIB Variable Resolution
Copernicus CADL ARCO Zarr stores use short identifiers (`t2m`, `u10`, `v10`, `d2m`) that differ from legacy CDS GRIB codes (`2t`, `10u`, `10v`, `2d`). MasharikiWeather resolves aliases and both short-code conventions onto canonical CF variable names regardless of which backend supplies the data.

#### Source Parameter Validation
Each extractor registers its physical parameter capabilities. If a user requests a variable unsupported by a given source (e.g. requesting `temperature` from `source="imerg"`), the system emits an actionable `UserWarning` documenting the valid available variables and filters the request safely.

---

### 3. African Multi-Scale Topography Zarr Streaming

Topography plays a critical role in East African weather dynamics due to the complex terrain of the Great Rift Valley, Mount Kenya, Mount Kilimanjaro, and the Ethiopian Highlands. MasharikiWeather incorporates a 17-channel continental African topography dataset:

* **Spatial Domain:** Extends across the African continent ($\text{lat} \in [-46.97^\circ, 37.34^\circ]$, $\text{lon} \in [-25.36^\circ, 63.50^\circ]$) at high resolution.
* **17 Static Channels:**
  1. `dem`: Digital elevation model in metres above sea level.
  2. `Slope`: Local terrain slope steepness in degrees.
  3. `Aspect`: Local terrain slope aspect direction in degrees azimuth $[0^\circ, 360^\circ)$.
  4. `LandCover`: Categorical land cover classification.
  5. `DistanceToWater`: Distance to open surface water bodies in metres.
  6. `ASPECT_2000M_SIGRATIO1`, `ASPECT_10000M_SIGRATIO1`: Multi-scale terrain aspect at 2 km and 10 km filter radii.
  7. `SLOPE_2000M_SIGRATIO1`, `SLOPE_10000M_SIGRATIO1`: Multi-scale slope steepness at 2 km and 10 km radii.
  8. `SN_DERIVATIVE_2000M_SIGRATIO1`, `SN_DERIVATIVE_10000M_SIGRATIO1`: South-to-North spatial terrain gradients.
  9. `WE_DERIVATIVE_2000M_SIGRATIO1`, `WE_DERIVATIVE_10000M_SIGRATIO1`: West-to-East spatial terrain gradients.
  10. `STD_2000M`, `STD_10000M`: Terrain roughness (elevation standard deviation) at 2 km and 10 km radii.
  11. `TPI_2000M`, `TPI_10000M`: Topographic Position Index (ridge vs valley classification) at 2 km and 10 km radii.

#### Local Zarr, Native ZipStore & Hugging Face Streaming
Local `.zarr.zip` topography stores open directly via native `zarr.storage.ZipStore` (Zarr v3 does not require `fsspec` for local stores). For remote reads when local files are absent, topography is streamed from Hugging Face Hub (`DeKUT-DSAIL/weather-data`) using `fsspec` and cached locally under `{root_dir}/topography/`.

#### Automatic Station Topography Interpolation
When `MasharikiWeatherDataset` is instantiated, `interpolate_topography()` samples the terrain fields directly onto station coordinates:
* Continuous fields (`dem`, `Slope`, `TPI`, `STD`, directional derivatives) use bilinear interpolation.
* Categorical fields (`LandCover`) use nearest-neighbor interpolation.
* These attributes are added to `stations_table` and `installation`, and saved to `{root_dir}/metadata/stations.parquet` and `{root_dir}/metadata/installation.parquet`.

#### Continuous Cyclical Aspect Encoding
Raw aspect angles ($[0^\circ, 360^\circ)$) have a wrap-around discontinuity between $359^\circ$ and $1^\circ$. MasharikiWeather computes continuous sine and cosine columns (`Aspect_sin`, `Aspect_cos`) alongside the original `Aspect` degrees.

---

### 4. Source-Scoped Metadata & Station Names

To prevent metadata collisions across observation networks, `MasharikiWeatherDataset` scopes station and parameter catalogs to `source_obs`:
* **Source Scoping:** `stations_table` and `parameters_table` load from `{root_dir}/obs/{source}/metadata/` (or filter by `network`) for the requested `source_obs`.
* **Operational Start Dates:** Station `start_date` bounds are resolved from non-null observation timestamps, falling back to installation records when observations are absent.
* **Readable Station Names:** Station `name` resolution checks human-readable attributes (`location.name`, `location.city`, `label`, `name`) so stations have descriptive names alongside `station_id`.

---

## Directory Layout

Data is organized on local disk under the configured root directory (`./mashariki-data` by default, or `MASHARIKI_DATA_DIR` when set):

```text
mashariki-data/
|-- obs/                                  # In-situ and point-source observations (Parquet)
|   |-- tahmo/
|   |   |-- 2021.parquet                  # Two-level MultiIndex (station_id, parameter)
|   |   |-- 2022.parquet
|   |   |-- 2023.parquet
|   |   \-- metadata/
|   |       |-- installation.parquet      # Station coordinates and names
|   |       \-- parameters.parquet        # 33-parameter catalog
|   |-- cds_insitu/
|   |   \-- 2023.parquet
|   |-- ghcn/
|   |   \-- 2023.parquet
|   \-- open_meteo/                       # Auxiliary point sources also save Parquet under obs/
|       \-- ...
|-- gridded/                              # Gridded fields (Zarr v3 consolidated=False, EPSG:4326)
|   |-- era5/
|   |   |-- 2023.zarr/
|   |   \-- 2023-01.zarr/                 # Monthly Dagster partitions
|   \-- imerg/
|       \-- 2023.zarr/
|-- metadata/                             # Merged metadata registries
|   |-- stations.parquet                  # Station metadata with interpolated topography
|   |-- installation.parquet              # Canonical installation table
|   \-- parameters.parquet                # Standardized parameter definitions
\-- topography/                           # Continental topography priors
    \-- africa_topography.zarr            # 17-channel terrain Zarr (or .zarr.zip / .nc)
```

### Observation Matrices (`obs/`)
Station observations are stored in Parquet files partitioned by year (`{year}.parquet`) or date (`{year-month-day}.parquet` in Dagster). Columns use a two-level pandas MultiIndex `(station_id, parameter)` when loaded into memory.

When a station has multiple collocated sensors measuring the same variable, sensor channels are preserved using suffixes (such as `relative_humidity_S001402`) rather than destructive averaging.

### Gridded Reanalysis & Satellites (`gridded/`)
Gridded datasets (`era5`, `imerg`) are stored as Zarr v3 (`consolidated=False`) or Zarr v2 stores in EPSG:4326 (WGS 84) with monotonically ascending `lat` and `lon` coordinates. Local `.zarr.zip` archives are opened via native `zarr.storage.ZipStore`.

### Station and Parameter Metadata (`metadata/`)
Contains `stations.parquet` and `installation.parquet` with interpolated topographic priors (`dem`, `Slope`, `Aspect_sin`, `Aspect_cos`, `TPI_2000M`, `TPI_10000M`, `LandCover`), alongside `parameters.parquet` listing standard names, units, and resampling methods.

### Topography Stores (`topography/`)
Houses local caches of `africa_topography.zarr` (or `.zarr.zip` / `.nc`) containing the 17 continental terrain descriptor variables.

---

## Downstream Machine Learning Integration

MasharikiWeather prepares aligned numerical tables and gridded arrays for downstream machine learning and graph workflows:
* **Tabular & Tensor Exports:** `MasharikiWeatherDataset` methods return NumPy arrays (`as_numpy=True`), pandas MultiIndex DataFrames, and xarray Datasets with matched boolean validity masks (`True=valid`, `False=missing`).
* **Date Slicing, Imputation & Windowing:** Supports explicit `first_date`/`last_date` slicing so users define their own train/validation/test splits, window-scoped imputation (`diurnal_climatology` and `temporal_linear` fit strictly over the loaded observation window), and sliding-window generators (`get_windows`).
* **Framework-Agnostic Integration:** Exported station arrays, gridded `patch_flat` station contexts (`get_gridded_for_stations`), and static terrain features (`dem`, `Slope`, `Aspect_sin`, `Aspect_cos`) connect directly into PyTorch, PyTorch Geometric, TensorFlow, or JAX pipelines.
