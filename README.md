# MasharikiWeather

## Overview

**MasharikiWeather** is an open initiative to create an **ML-ready, framework-agnostic weather dataset for Africa**.  
It draws inspiration from the [**PeakWeather**](https://huggingface.co/datasets/MeteoSwiss/PeakWeather) project — an integrated, harmonized, and machine-learning–ready climate dataset.

The goal is to study and adapt PeakWeather's design philosophy to **African data realities**, such as sparse ground station observations, multimodal data sources, and irregular spatiotemporal grids.

Ultimately, MasharikiWeather provides a **multi-variable benchmark dataset** supporting **physics-based**, **AI-based**, and **hybrid forecasting** pipelines across frameworks including **PyTorch**, **TensorFlow**, **JAX**, and **NumPy**.

---

## Authors

Developed at the **Centre for Data Science and Artificial Intelligence (DSAIL)**, Dedan Kimathi University of Technology:
- Teofilo Ligawa
- Samuel Mbugua
- James Muiru
- Hilda Muthoni
- Ciira wa Maina

---

## Documentation

Full API references, data models, architecture, extensibility, Dagster composition, and user guides are available in [docs/](docs/):
- [Step 1: Environment Setup & Credentials](docs/credentials.md)
- [Step 2: Data Extraction Pipelines](docs/extraction.md)
- [Step 3: Dataset Ingestion & Data Interface](docs/dataset_user_guide.md)
- [Step 4: System Architecture & Physical Standards](docs/architecture.md)
- [Step 5: Adding a New Extractor and Dagster Composition](docs/extensibility_and_dagster.md)

To build and view documentation locally:
```bash
pip install -e ".[docs]"
sphinx-build -W -b html docs docs/_build/html
python -m http.server 8080 --directory docs/_build/html
```

---

## Usage

Create and activate a Python virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

Install the package (Python 3.11+):

```bash
pip install masharikiweather
```

This installs the complete data extraction, cloud ARCO streaming, Dagster orchestration, and Dask rechunking stack while keeping top-level imports lazy. Machine learning frameworks (such as PyTorch, PyTorch Geometric, TensorFlow, and JAX) are intentionally excluded so you can install the framework and hardware build (CPU or CUDA) required for your environment separately.

### Authentication (Bring Your Own Key)

MasharikiWeather adheres to a Bring-Your-Own-Key (BYOK) architecture. External API keys can be passed directly via arguments, environment variables (`TAHMO_API_KEY`, `CDSAPI_KEY`, `EARTHDATA_USERNAME`), standard configuration files (`~/.cdsapirc`, `~/.netrc`), or local `.env` files.

For account creation and credential setup, consult the official documentation:
- Copernicus Climate Data Store: [Copernicus CDS User Guide](https://cds.climate.copernicus.eu/user-guide)
- NASA Earthdata / IMERG: [NASA earthaccess Documentation](https://earthaccess.readthedocs.io/en/stable/)

If reading from online Hugging Face stores, you can authenticate via the CLI (`huggingface-cli login`) or pass a token to the dataset constructor.

### Data Extraction

Before initializing `MasharikiWeatherDataset`, extract station observations and gridded fields to local storage (`./mashariki-data` by default, or set via `output_dir`/`root` or `MASHARIKI_DATA_DIR`). You do not need to know station codes in advance; extractors discover stations automatically within a `SpatialBoundingBox` (order `[lat_min, lon_min, lat_max, lon_max]` or presets such as `EAST_AFRICA_BBOX`, `KENYA_BBOX`, and `AFRICA_BBOX`). Legacy CDS ERA5 downloads default to `data_format="netcdf4"`, `TAHMOExtractor` extracts at TAHMO's native 5-minute resolution (`dataset="controlled"` by default, or `"raw"`), and harmonized datasets standardize units to `degC`, `mm`, `Pa`, and `%`.

```python
from masharikiweather import extract_gridded, extract_stations
from masharikiweather.extract.apis.base import EAST_AFRICA_BBOX, SpatialBoundingBox
from masharikiweather.extract.apis.tahmo import TAHMOExtractor

# Option A: Standard station and gridded extraction
extract_stations(
    source="tahmo",
    start_date="2023-01-01",
    end_date="2023-06-30",
    bbox=EAST_AFRICA_BBOX,
    output_dir="./mashariki-data/obs/tahmo",
)

extract_gridded(
    source="era5",
    start_date="2023-01-01",
    end_date="2023-01-07",
    bbox=SpatialBoundingBox(lat_min=-5.0, lat_max=5.0, lon_min=33.0, lon_max=42.0),
    variables=["2m_temperature", "total_precipitation", "surface_pressure"],
    data_format="netcdf4",
    output_dir="./mashariki-data/gridded/era5",
    save_zarr=True,
)

# Option B: Direct TAHMO extraction with concurrent workers
# Writes yearly semi-wide Parquet ({year}.parquet) by default and optional Zarr
tahmo = TAHMOExtractor(output_dir="./mashariki-data/obs/tahmo")
tahmo.extract(
    start_date="2023-01-01",
    end_date="2023-06-30",
    bbox=EAST_AFRICA_BBOX,
    save_parquet=True,   # writes ./mashariki-data/obs/tahmo/2023.parquet
    save_zarr=False,     # set True to also write a station Zarr store
    generate_metadata=True,
)
```

Extraction writes `./mashariki-data/obs/{source}/{year}.parquet`, `./mashariki-data/gridded/{source}/`, and `./mashariki-data/obs/{source}/metadata/{installation,parameters}.parquet`, which `MasharikiWeatherDataset` loads directly.

### Quickstart

```python
from masharikiweather import MasharikiWeatherDataset

# 1. Initialize dataset from local storage at hourly resolution
dataset = MasharikiWeatherDataset(
    root="./mashariki-data",
    source_obs=["tahmo", "ghcn"],
    years=[2023, 2024],
    freq="h",
    aggregation_methods={"total_precipitation": "sum", "2m_temperature": "mean"},
)

# 2. Retrieve station observation tables with boolean validity mask (True=valid, False=missing)
df_tahmo, mask_tahmo = dataset.get_source_observations(
    source="tahmo",
    stations=["TA00001", "TA00016"],
    parameters=["2m_temperature", "total_precipitation"],
    first_date="2023-01-01",
    last_date="2023-01-07",
    return_mask=True,
)

df_ghcn = dataset.get_ghcn_observations(
    parameters=["2m_temperature"],
    first_date="2023-01-01",
    last_date="2023-01-07",
)

# 3. Align multiple station networks onto a shared MultiIndex table
aligned = dataset.align_observations({"tahmo": df_tahmo, "ghcn": df_ghcn})

# 4. Extract gridded reanalysis values at station coordinates
gridded, gridded_mask = dataset.get_gridded_for_stations(
    groups=["era5"],
    stations=["TA00001", "TA00016"],
    variables=["total_precipitation"],
    method_overrides={"total_precipitation": "linear"},
)
print(gridded["era5"].head())
```

## Objectives

1. **Establish a standardized meteorological pipeline**
   - Explore dataset schema, preprocessing design, and data fusion principles.
2. **Develop an Africa-centered multi-source fusion framework**
   - Harmonize station, reanalysis, satellite, and static prior datasets in a unified structure.
3. **Build a benchmark-ready, multi-variable dataset**
   - Include precipitation, temperature, humidity, solar radiation, wind, and other atmospheric variables.
4. **Enable framework-agnostic ML integration**
   - Support export and loading across ML frameworks using formats like **Zarr**, **NetCDF**, and **HDF5**.
5. **Advance African climate AI infrastructure**
   - Provide standardized, transparent, and reproducible weather datasets tailored to African needs.

---

## Core Concept

Africa's meteorological landscape is characterized by:
- Sparse ground observations (TAHMO, GHCNd, CDS In-Situ).  
- Diverse gridded data products (ERA5, CHIRPS, TAMSAT, IMERG).  
- Static surface properties that influence local weather (elevation, slope, aspect, land cover).  
- Spatial and temporal inconsistencies across sources.  

MasharikiWeather addresses these challenges through:
- **Spatiotemporal Graph Learning** connecting stations, satellite, and reanalysis data.  
- **Integration of static priors** to capture topographic and land-surface context.  
- **Unified variable alignment** for consistent modeling inputs.  
- **Multi-scale representation**, enabling both local and continental evaluation.  
- **ML-ready exports**, providing compatibility across major deep learning frameworks.

---

## Data Sources

| Source | Type | Coverage | Variables | Role |
|--------|------|-----------|------------|------|
| **TAHMO** | In-situ (stations) | Sub-Saharan Africa | Precipitation, Temperature, Solar Radiation, Relative Humidity | TAHMO ground observations |
| **CDS In-Situ** | In-situ (stations) | Global / Africa | Surface temperature, pressure, wind, humidity | WMO ground observations |
| **GHCN (NOAA)** | In-situ (stations) | Global / Africa | Daily and hourly precipitation, max/min temperature | Climatological reference |
| **ERA5** | Reanalysis | Global | Full atmospheric suite (surface & pressure levels) | Baseline physics |
| **IMERG** | Satellite | Global | Precipitation (half-hourly, V07 Final before `2025-10-01` & V07 Late from `2025-10-01` onwards) | High-resolution rainfall |
| **CAMS** | Reanalysis | Global | Aerosols, PM2.5, PM10, reactive gases | Atmospheric composition |
| **MERRA-2** | Reanalysis | Global | Meteorology, aerosol optical depth | NASA atmospheric baseline |
| **Open-Meteo** | Reanalysis / NWP | Global | Multimodel weather parameters | Low-latency queries |
| **NASA POWER** | Satellite / Reanalysis | Global | Solar irradiance, meteorology | Surface solar and agroclimatology |
| **PVGIS** | Satellite / Solar | Europe, Africa | Solar irradiance, PV performance | Photovoltaic modeling |
| **SARAH-3** | Satellite | Europe, Africa | Surface solar irradiance, DNI | EUMETSAT solar reference |
| **LandSAF** | Satellite | Africa, Europe | Surface temperature, albedo, DSSF | Land surface processes |
| **TROPOMI** | Satellite | Global | NO2, CO, CH4, O3, SO2 | Sentinel-5P trace gas monitoring |
| **Static Priors (EE)** | Earth Engine Layers | Africa | Elevation, Slope, Aspect, Land Cover, Distance to Water | Geophysical context |

---

## Project Structure & Architecture

The core package logic is modularized inside `masharikiweather/`:

### Core Data & Preprocessing (`masharikiweather/`)
- **`dataset.py`**: User-facing dataset interface. Implements `MasharikiWeatherDataset`, observation accessors (`get_source_observations`, `get_tahmo_observations`, `get_cds_insitu_observations`, `get_ghcn_observations`), multi-network alignment (`align_observations`), boolean validity masks (`mask_df`, `True=valid`, `False=missing`), and metadata catalogs (`installation.parquet`, `parameters.parquet`).
- **`extract/pipelines.py`**: High-level multi-source extraction orchestrators (`extract_stations`, `extract_gridded`, `pull_weather_data`).
- **`extract/apis/`**: Declarative plugin registry (`SourceRegistry`, `SourceSpec`, `@register_source`), canonical unit harmonization (`degC`, `mm`, `Pa`), multi-source API extraction layer (`TAHMOExtractor`, `GHCNExtractor`, `CDSInSituExtractor`, `ERA5Extractor`, `IMERGExtractor`, `CAMS`, `MERRA2`, `OpenMeteo`, `NASAPower`, `PVGIS`, `SARAH3`, `LANDSAF`, `TROPOMI`), optional Dagster control plane (`build_mashariki_definitions`, `ASSET_KEY_*`, blocking `@asset_check` gates, `ParquetStationIOManager`, `ZarrGriddedIOManager`), and Bring-Your-Own-Key resolution (`CredentialsManager`). See [docs/extensibility_and_dagster.md](docs/extensibility_and_dagster.md) for plugin registration and Dagster composition.
- **`rechunker.py`**: Dask and Zarr chunking optimizations.

---

## Roadmap & Design Alignment

| Design Objective | MasharikiWeather Adaptation |
|------------------|-----------------------------|
| Global ML-ready weather dataset | African-focused ML-ready dataset |
| Harmonized across ERA5, GFS, and observations | Fusion of TAHMO, GHCN, CDS In-Situ, ERA5, IMERG, static priors |
| Precipitation-focused benchmarking | Multi-variable (precip, temp, humidity, radiation, topography) |
| Cloud-scale Zarr exports | Cloud and local exports via Zarr, NetCDF, and Parquet |
| Open and reproducible ML access | Reproducible African weather research |

---

## Phased Roadmap

### Phase 1 — Exploration & Schema Study
- Study open meteorological schemas, documentation, and data loaders.
- Analyze variable harmonization and metadata organization.

### Phase 2 — MasharikiWeather Schema Design
- Define temporal resolution and coordinate references (lat/lon/time).
- Standardize variable names and CF-compliant metadata.

### Phase 3 — TAHMO + ERA5 Integration
- Align station-based and gridded data through interpolation.
- Preserve collocated sensor channels without destructive averaging.
- Store as unified datasets with metadata catalogs.

### Phase 4 — Multi-source Expansion
- Integrate TAHMO, CDS In-Situ, GHCN, ERA5, IMERG, CAMS, MERRA-2, Open-Meteo, NASA POWER, PVGIS, SARAH-3, LandSAF, and TROPOMI.
- Evaluate inter-product correlations and consistency.

### Phase 5 — Integrate Static Priors
- Merge static features (elevation, slope, aspect, land cover, distance to water).
- Cyclically encode aspect angles to prevent angular boundary discontinuities.

### Phase 6 — ML-Ready Export
- Export standardized datasets to Zarr, NetCDF, and Parquet.
- Provide data loaders for PyTorch Geometric, TensorFlow, and JAX.

### Phase 7 — Benchmark & Evaluation
- Implement baseline models using standardized spatiotemporal workflows.
- Compare performance across variables and African regions.

---

## Guiding Principles

- **Reproducibility** — Version-controlled, scriptable data processing.  
- **Transparency** — Clear documentation for transformation steps.  
- **Scalability** — Built for batch workflows (Dask, Zarr, Parquet).  
- **Inclusivity** — Designed around African data realities.  
- **Framework-agnosticism** — ML-ready for PyTorch, TensorFlow, JAX, and NumPy.

---

## Contributing
We welcome contributions from the DSAIL team and the broader scientific community. Please review our [Contribution Guidelines](CONTRIBUTING.md) before submitting pull requests.

## Credits & Affiliation
Developed at the **Centre for Data Science and Artificial Intelligence (DSAIL)**, Dedan Kimathi University of Technology, inspired by **[PeakWeather](https://arxiv.org/abs/2506.13652)** and **[WeatherBench2](https://sites.research.google/gr/weatherbench/)**, and integrating data services from TAHMO, ECMWF ERA5, Copernicus Atmosphere Monitoring Service (CAMS), Open-Meteo, NASA Earthdata (IMERG, MERRA-2, POWER), NOAA NCEI (GHCN), EUMETSAT CM SAF (SARAH-3) and LandSAF, EU PVGIS, and ESA Sentinel-5P TROPOMI.

MasharikiWeather is a contribution toward open, harmonized climate AI infrastructure for Africa.
