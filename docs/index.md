# MasharikiWeather

MasharikiWeather is an open-source Python library and research dataset interface developed at the Centre for Data Science and Artificial Intelligence (DSAIL), Dedan Kimathi University of Technology (DeKUT). It provides standardized tools for downloading, processing, harmonizing, and loading meteorological observations, satellite products, reanalysis fields, and static topographic priors across Africa.

The framework is tailored to the observational, convective, and topographic realities of the African continent.

---

## Key Features

* **Multi-Source Station Ingestion:** Downloads and harmonizes station records from TAHMO, Copernicus CDS In-Situ, and NOAA GHCN (Daily and Hourly).
* **Extensible Source Registry (`SourceRegistry`):** Supports 13 built-in sources plus custom plugins registered with `@register_source` or `pyproject.toml` entry points.
* **Standardized Units & CF Metadata:** Converts variables to standard units (`degC`, `mm`, `Pa`) with Climate and Forecast (CF) metadata and physical aggregation rules (`mean`, `sum`, `max`, `min`, circular mean for wind direction).
* **ERA5 Backend Cascade:** Automatically selects Google Cloud ARCO, Copernicus CDS NetCDF4 (`data_format="netcdf4"` default), or CDS ARCO (`obstore`), while mapping GRIB and CADL short codes to standard variable names.
* **Spatial & Validity Conventions:** Uses `SpatialBoundingBox` (`[lat_min, lon_min, lat_max, lon_max]`) in WGS 84 (EPSG:4326) and returns boolean `mask_df` flags (`True=valid`, `False=missing`).
* **Topography Interpolation:** Streams 17 continental African terrain variables from Hugging Face Hub or local Zarr/NetCDF files (including native `ZipStore` reads for local `.zarr.zip`), interpolates them onto station coordinates into `stations.parquet` and `installation.parquet`, and adds continuous $(\sin, \cos)$ aspect encoding (`Aspect_sin`, `Aspect_cos`).
* **Conservative Temporal Resampling:** Aggregates fluxes by summing (`min_count=1`), state variables by arithmetic mean, wind directions by circular mean, and wind gusts by interval maximum.
* **Dagster & ML-Ready Outputs:** Exposes parameterized Dagster assets with blocking quality checks, and exports NumPy arrays, pandas DataFrames, and xarray Datasets ready for PyTorch, PyTorch Geometric, TensorFlow, and JAX workflows.

---

## Installation Requirements

MasharikiWeather requires Python 3.11 or higher. A single installation command installs the full non-ML runtime stack (core geostatistical engine, data extraction, cloud ARCO streaming, Dagster orchestration, and Dask rechunking) while keeping bare `import masharikiweather` imports lazy:

```bash
pip install masharikiweather
```

Or for an editable local development install from the repository root:

```bash
git clone https://github.com/DeKUT-DSAIL/MasharikiWeather.git
cd MasharikiWeather
pip install -e .
```

### Included Dependency Groups

The standard `pip install masharikiweather` distribution bundles the following dependency groups (which remain separated inside `pyproject.toml` for maintainability):

* **Core:** `numpy>=1.26.0`, `pandas>=2.1.0`, `xarray>=2024.10.0`, `zarr>=3.0.0`, `pyarrow>=15.0.0`, `fsspec>=2025.3.0`, `huggingface_hub>=0.20.0`, `scipy>=1.11.0`, `tqdm>=4.65.0`, `python-dotenv>=1.0.0`, `requests>=2.28.0`, `urllib3>=2.0.0`, `pyproj>=3.6.0`
* **Extraction (`extract`):** `cdsapi>=0.7.0`, `earthaccess>=0.9.0`, `h5py>=3.12.1`, `netCDF4>=1.6.4`, `h5netcdf>=1.2.0`, `rioxarray>=0.15.0`, `orjson`
* **ARCO Streaming (`arco`):** `obstore>=0.10.0`, `gcsfs>=2025.3.0`
* **Orchestration (`orchestration`):** `dagster>=1.8.0`
* **Rechunking (`rechunk`):** `dask>=2023.10.0`, `distributed>=2023.10.0`

### Machine Learning Frameworks and Developer Extras

Machine learning frameworks (`torch`, `torch-geometric`, TensorFlow, JAX) are intentionally excluded from `pip install masharikiweather` so users can install the exact framework and CPU/CUDA build required by their hardware separately.

Optional `[dev]` (`pytest`, `matplotlib`, `psutil`) and `[docs]` (`sphinx`, `sphinx-rtd-theme`, `myst-parser`) extras remain available for running the test suite or building documentation locally:

```bash
pip install -e ".[dev,docs]"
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
