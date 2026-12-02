# MasharikiWeather Documentation

Welcome to the **MasharikiWeather** documentation. MasharikiWeather is an open-source Python library and experimental dataset interface developed at the **Centre for Data Science and Artificial Intelligence (DSAIL)**, Dedan Kimathi University of Technology (DeKUT). It provides standardized tools for downloading, processing, harmonizing, and loading meteorological observations, satellite products, reanalysis fields, and static topographic priors across Africa.

The framework is tailored to the observational, convective, and topographic realities of the African continent.

---

## Sequential Documentation Roadmap

MasharikiWeather follows an offline-first, pipeline-oriented lifecycle. New users, contributors, and researchers should follow the documentation in this chronological sequence:

```text
+-----------------+   +-----------------+   +-----------------+   +-----------------+   +-----------------+
| Step 1:         |   | Step 2:         |   | Step 3:         |   | Step 4:         |   | Step 5:         |
| Credentials     |-->| Data Extraction |-->| Dataset & API   |-->| Architecture &  |-->| Extensibility & |
| (credentials)   |   | (extraction)    |   | (user_guide)    |   | Physics         |   | Dagster         |
+-----------------+   +-----------------+   +-----------------+   +-----------------+   +-----------------+
```

| Step | Guide | Description & Focus |
|---|---|---|
| **Step 1** | [**Environment Setup & Credentials**](credentials.md) | Configure authentication tokens (`.env`, `~/.cdsapirc`, `HF_TOKEN`, `CDSAPI_KEY`, TAHMO, Earthdata). |
| **Step 2** | [**Data Extraction Pipelines**](extraction.md) | Download in-situ stations (`extract_stations`), ERA5 (`data_format="netcdf4"` cascade), satellites (`extract_gridded`), and point reanalysis into local storage (`DATA_DIR`). **Must be completed before Step 3.** |
| **Step 3** | [**Dataset Ingestion & Data Interface**](dataset_user_guide.md) | Instantiate `MasharikiWeatherDataset(root_dir=DATA_DIR)`, inject topography into station metadata, query `get_source_observations(...)` with boolean `mask_df` (`True=valid`, `False=missing`), and slice `(station_id, parameter)` MultiIndex tables. |
| **Step 4** | [**System Architecture & Physical Standards**](architecture.md) | Review physical conservation laws, canonical physical units (`degC`, `mm`, `Pa`), CF metadata standards, and coordinate systems. |
| **Step 5** | [**Adding a New Extractor and Dagster Composition**](extensibility_and_dagster.md) | Register third-party extractors in `SourceRegistry` and compose operational Dagster pipelines (`pip install "masharikiweather[orchestration]"`). |

---

## Quick Start: The End-to-End Workflow

### Step 1: Configure Credentials
Place a `.env` file in your project root directory (or export environment variables):
```bash
HF_TOKEN="hf_your_personal_access_token"
TAHMO_API_KEY="your-tahmo-api-key"
TAHMO_API_SECRET="your-tahmo-api-secret"
CDSAPI_KEY="your-cds-api-key"
EARTHDATA_USERNAME="your-earthdata-username"
EARTHDATA_PASSWORD="your-earthdata-password"
```

### Step 2: Extract Weather Data (In-Situ & Gridded)
Data extraction runs first, populating the local target directory (`./mashariki_data`):
```python
from masharikiweather import extract_gridded, extract_stations
from masharikiweather.extract.apis.base import SpatialBoundingBox

ea_bbox = SpatialBoundingBox(lat_min=-5.0, lat_max=5.0, lon_min=33.0, lon_max=42.0)

# 1. Extract TAHMO weather stations (canonical units: degC, mm, Pa)
extract_stations(
    source="tahmo",
    start_date="2023-01-01",
    end_date="2023-12-31",
    bbox=ea_bbox,
    output_dir="./mashariki_data/obs/tahmo",
)

# 2. Extract gridded atmospheric reanalysis (ERA5 cascade, default data_format="netcdf4")
ds_era5 = extract_gridded(
    source="era5",
    start_date="2023-01-01",
    end_date="2023-01-07",
    bbox=[-5.0, 33.0, 5.0, 42.0],  # Canonical [lat_min, lon_min, lat_max, lon_max]
    variables=["2m_temperature", "total_precipitation"],
    data_format="netcdf4",
    output_dir="./mashariki_data/gridded/era5",
    save_zarr=True,
)
```

### Step 3: Instantiate Dataset and Query Observations
Now initialize `MasharikiWeatherDataset` against your local data directory:
```python
from masharikiweather.dataset import MasharikiWeatherDataset

# Instantiate dataset (automatically enriches station tables with topography from .zarr)
ds = MasharikiWeatherDataset(
    root="./mashariki_data",
    years=[2023],
    source_obs=["tahmo"],
    freq="h",
)

# Inspect source-scoped parameter catalog (all 33 TAHMO parameters)
print("Parameters:", len(ds.parameters_table))
print(ds.parameters_table.head())

# Inspect station inventory (with topography, operational dates, and sensor counts)
print("Stations:", len(ds.stations_table))
print(ds.stations_table[["station_name", "latitude", "longitude", "dem", "Slope", "Aspect"]].head())

# Load observations with two-level MultiIndex slicing: (station_id, parameter)
obs_df, mask_df = ds.get_source_observations(
    source="tahmo",
    parameters=["2m_temperature", "total_precipitation"],
    return_mask=True,  # Boolean validity mask: True=valid, False=missing
)
print(obs_df["TA00001", "2m_temperature"].head())
print(mask_df["TA00001", "2m_temperature"].head())
```

---

## Repository Structure

```text
docs/
|-- README.md                   # This document (GitHub root index for docs/)
|-- index.md                    # Sphinx table of contents
|-- conf.py                     # Sphinx configuration with autodoc and myst-parser
|-- credentials.md              # Step 1: Environment Setup & API Authentication
|-- extraction.md               # Step 2: Data Extraction Pipelines (TAHMO, ERA5, Satellites)
|-- dataset_user_guide.md       # Step 3: Dataset Ingestion, Metadata & Data Interface
|-- architecture.md             # Step 4: System Architecture, Physical Conservation & CF Standards
\-- extensibility_and_dagster.md # Step 5: Adding a New Extractor and Dagster Composition
```
