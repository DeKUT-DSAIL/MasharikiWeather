# MasharikiWeather

MasharikiWeather is an open-source Python library and research dataset interface developed at the Centre for Data Science and Artificial Intelligence (DSAIL), Dedan Kimathi University of Technology (DeKUT). It provides standardized tools for downloading, processing, harmonizing, and loading meteorological observations, satellite products, reanalysis fields, and static topographic priors across Africa.

The framework is tailored to the observational, convective, and topographic realities of the African continent.

---

## Key Features

* **Multi-Source In-Situ Station Ingestion:** Connects to observational networks across Africa, including the Trans-African Hydro-Meteorological Observatory (TAHMO), Copernicus Climate Data Store (CDS) In-Situ, and NOAA Global Historical Climatology Network (GHCN-Daily and GHCN-Hourly).
* **Declarative Plugin Registry (`SourceRegistry`):** Supports all 13 built-in station, reanalysis, and satellite sources plus third-party extractors registered via `@register_source` or `pyproject.toml` entry points without modifying core files.
* **Complete 33-Variable TAHMO Catalog:** Standardizes the complete catalog of 33 physical, hydrological, radiation, and diagnostic variables with Climate and Forecast (CF) compliant standard names, canonical physical units (`degC`, `mm`, `Pa`), and aggregation rules.
* **ERA5 Ingestion Priority Cascade:** Implements an automated three-tiered backend cascade (Google Cloud ARCO -> CDS Legacy NetCDF4 with `data_format="netcdf4"` default -> CDS ARCO via `obstore`) with dynamic availability verification and direct user backend overrides.
* **Canonical Spatial Bounds & Validity Masks:** Standardizes spatial queries around `SpatialBoundingBox` (`[lat_min, lon_min, lat_max, lon_max]`) and boolean `mask_df` outputs (`True=valid`, `False=missing`) across `get_source_observations(...)` and `get_gridded_for_stations(...)`.
* **Optional Dagster Orchestration (`[orchestration]`):** Exposes parameterized software-defined assets (`build_mashariki_definitions`), blocking `@asset_check(..., blocking=True)` data-quality gates, and trailing-window refresh sensors.
* **Bidirectional CADL ARCO Variable Resolution:** Maps between Copernicus Analysis-Ready Data Layer (CADL) ARCO identifiers (such as `t2m`, `u10`, `v10`, `d2m`), legacy CDS GRIB codes (`2t`, `10u`, `10v`, `2d`), and canonical names (`2m_temperature`, `10m_u_component_of_wind`).
* **Source Parameter Validation:** Verifies requested variables against provider capability registries and issues clear `UserWarning` advisories when an unsupported variable is requested.
* **Continental Multi-Scale Topography Streaming:** Lazily streams 17 African topographic channels (`dem`, `Slope`, `Aspect`, `LandCover`, `DistanceToWater`, multi-scale `TPI`, `STD`, and directional derivatives) from Hugging Face Hub or local Zarr caches.
* **Instantiation-Time Topography Injection:** Interpolates topographic attributes onto station coordinates (bilinear for continuous fields, nearest-neighbor for categorical land cover) and saves updated metadata to `stations.parquet` and `installation.parquet`.
* **Cyclical Aspect Angle Encoding:** Decomposes terrain aspect angles into continuous $(\sin\theta, \cos\theta)$ pairs to eliminate boundary discontinuities at $0^\circ / 360^\circ$ for machine learning models.
* **Dynamic Station Lifecycles & Scoped Registries:** Computes non-NaN operational date bounds ($\min(t)$ to $\max(t)$) and dynamic sensor counts per station, filtering metadata tables only to requested observation sources.
* **Flux-Conservative Temporal Resampling:** Resamples time series to arbitrary temporal frequencies while only conserving physical flux quantities (summing precipitation and solar energy, averaging state variables, taking maximum for wind gusts).
* **Spatiotemporal Graph Modeling:** Exports observation and reanalysis data as PyTorch Geometric `HeteroData` graphs with distance-bounded bipartite edges and terrain-steered advection vectors.

---

## Installation Requirements

### Core Dependencies

MasharikiWeather requires Python 3.11 or higher and relies on standard scientific Python libraries:

```text
numpy>=1.26.0
pandas>=2.1.0
xarray>=2024.10.0
zarr>=3.0.0
pyarrow>=15.0.0
fsspec>=2025.3.0
huggingface_hub>=0.20.0
scipy>=1.11.0
tqdm>=4.65.0
python-dotenv>=1.0.0
requests>=2.28.0
urllib3>=2.0.0
pyproj>=3.6.0
```

### Optional Dependency Extras

Optional feature groups are isolated so bare `import masharikiweather` remains lightweight:

| Extra | Install Command | Purpose |
|---|---|---|
| `extract` | `pip install "masharikiweather[extract]"` | Copernicus CDS (`cdsapi`), NASA Earthdata (`earthaccess`), NetCDF4/HDF5 (`netCDF4`, `h5netcdf`, `h5py`), `rioxarray` |
| `arco` | `pip install "masharikiweather[arco]"` | Google Cloud ARCO (`gcsfs`) and ECMWF CADL ARCO (`obstore`) streaming |
| `orchestration` | `pip install "masharikiweather[orchestration]"` | Operational Dagster software-defined assets, blocking checks, and sensors (`dagster>=1.8.0`) |
| `rechunk` | `pip install "masharikiweather[rechunk]"` | Distributed Zarr rechunking (`dask`, `distributed`) |
| `ml` | `pip install "masharikiweather[ml]"` | Spatiotemporal graph learning (`torch`, `torch-geometric`) |
| `docs` | `pip install "masharikiweather[docs]"` | Sphinx documentation build (`sphinx`, `sphinx-rtd-theme`, `myst-parser`) |

Alternatively, install editable development packages directly from the repository root:

```bash
git clone https://github.com/DeKUT-DSAIL/MasharikiWeather.git
cd MasharikiWeather
pip install -e ".[extract,arco,orchestration]"
```

---

## Sequential Documentation Roadmap

MasharikiWeather follows a fixed pipeline-oriented lifecycle. Users and researchers should follow the documentation sequentially:

```text
+-----------------+   +-----------------+   +-----------------+   +-----------------+   +-----------------+
| Step 1:         |   | Step 2:         |   | Step 3:         |   | Step 4:         |   | Step 5:         |
| Credentials     |-->| Data Extraction |-->| Dataset & API   |-->| Architecture &  |-->| Extensibility & |
| (credentials)   |   | (extraction)    |   | (user_guide)    |   | Physics         |   | Dagster         |
+-----------------+   +-----------------+   +-----------------+   +-----------------+   +-----------------+
```

| Step | Guide | Key Objectives |
|---|---|---|
| **Step 1** | [**Environment Setup & Credentials**](credentials.md) | Configure API keys (`.env`, `~/.cdsapirc`, `HF_TOKEN`, `CDSAPI_KEY`, TAHMO, Earthdata). |
| **Step 2** | [**Data Extraction Pipelines**](extraction.md) | Download in-situ stations (`extract_stations`), ERA5 (`data_format="netcdf4"` cascade), satellites (`extract_gridded`), and point reanalysis into local storage (`DATA_DIR`). **Must be executed before Step 3.** |
| **Step 3** | [**Dataset Ingestion & Data Interface**](dataset_user_guide.md) | Instantiate `MasharikiWeatherDataset(root_dir=DATA_DIR)`, inject topography into station metadata, query `get_source_observations(...)` with boolean `mask_df` (`True=valid`, `False=missing`), and slice `(station_id, parameter)` MultiIndex tables. |
| **Step 4** | [**System Architecture & Physical Standards**](architecture.md) | Review physical conservation laws, canonical physical units (`degC`, `mm`, `Pa`), CF metadata compliance, and coordinate reference systems. |
| **Step 5** | [**Adding a New Extractor and Dagster Composition**](extensibility_and_dagster.md) | Author third-party `SourceRegistry` extractor plugins (`@register_source`, `pyproject.toml` entry points) and compose operational Dagster pipelines via `build_mashariki_definitions(...)`. |

---

## Contents

```{toctree}
:maxdepth: 2
:numbered:

credentials
extraction
dataset_user_guide
architecture
extensibility_and_dagster
```
