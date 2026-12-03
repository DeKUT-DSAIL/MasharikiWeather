# Step 3: Dataset Ingestion, Metadata & Data Interface

The core user interface of MasharikiWeather is the `MasharikiWeatherDataset` class in `masharikiweather.dataset`. It provides an offline-first, high-performance interface for reading, slicing, resampling, interpolating, and structuring meteorological observations, satellite products, reanalysis fields, and static topographic priors across Africa.

> **Sequential Workflow Position:**
> 1. **Step 1: Credentials & Environment Setup** ([credentials.md](credentials.md))
> 2. **Step 2: Data Extraction Pipelines** ([extraction.md](extraction.md))
> 3. **Step 3: Dataset Ingestion & Data Interface** (This guide)
> 4. **Step 4: System Architecture & Physical Standards** ([architecture.md](architecture.md))
> 5. **Step 5: Adding a New Extractor and Dagster Composition** ([extensibility_and_dagster.md](extensibility_and_dagster.md))
>
> **Prerequisites:** This guide assumes that you have already configured credentials (Step 1) and extracted weather station observations and/or gridded reanalyses into your local root directory (`root="./mashariki-data"`) via Step 2 (or enabled Hugging Face streaming via `use_hf=True`).

The interface provides framework-agnostic exports for PyTorch, NumPy, and JAX.

---

## 1. Getting Started

### 1.1 Local File Initialization
By default, `MasharikiWeatherDataset` operates in an offline-first mode. When data files are present in the root directory (`root` or `root_dir`), it loads observations and metadata without network requests:

```python
from masharikiweather.dataset import MasharikiWeatherDataset

dataset = MasharikiWeatherDataset(
    root="./mashariki-data",
    years=[2022, 2023],
    freq="h",
    source_obs=["tahmo"],
    aggregation_methods={"total_precipitation": "sum", "2m_temperature": "mean"},
)
```

### 1.2 Online Streaming via Hugging Face Hub
If observations or continental topography are not present on local disk, `MasharikiWeatherDataset` can lazily stream chunked Zarr stores and Parquet files directly from the `DeKUT-DSAIL/weather-data` repository on Hugging Face Hub using `fsspec`:

```python
# Enable online streaming by passing use_hf=True or setting HF_TOKEN in the environment
dataset = MasharikiWeatherDataset(
    root="./mashariki-data",
    years=[2023],
    source_obs=["tahmo"],
    use_hf=True,
)
```

Authentication is resolved automatically from the `HF_TOKEN` or `HUGGINGFACE_HUB_TOKEN` environment variables, local `.env` files, or direct constructor tokens.

### 1.3 Dataset Parameters

| Parameter | Type | Default | Description |
|---|---|---|---|
| `root` (or `root_dir`) | `str` or `Path` | `"./mashariki-data"` | Local directory (`MASHARIKI_DATA_DIR` or `./mashariki-data` fallback) containing `obs/`, `gridded/`, `metadata/`, and `topography/` |
| `years` | `Sequence[int]` | `[2018..2024]` | Calendar years loaded into the dataset |
| `source_obs` | `str` or `List[str]` | `["tahmo"]` | Observational source networks (`'tahmo'`, `'cds_insitu'`, `'ghcn'`) |
| `freq` | `Optional[str]` | `None` | Target temporal frequency (e.g., `'h'`, `'3h'`, `'D'`, or `None` for native sampling) |
| `parameters` | `Optional[Sequence[str]]` | `None` | Subset of physical parameters to load |
| `imputation_method` | `Optional[Union[str, Callable]]` | `None` | Window-scoped imputation (`'locf'`, `'temporal_linear'`, `'diurnal_climatology'`, `'zero'`, or callable fit over loaded observations) |
| `extended_topo_vars` | `Union[str, Sequence[str], None]` | `None` | Topographic variables to load (`'all'`, sequence of names, or `None`) |
| `aggregation_methods` | `Optional[Dict[str, str]]` | `None` | Variable-specific temporal aggregation overrides (`'sum'`, `'mean'`, `'max'`) |
| `prefer_zarr` (or `use_zarr`) | `bool` | `False` | Prioritize local or online Zarr store reading for station observations |
| `tahmo_dataset` | `Literal["controlled", "raw"]` | `"controlled"` | TAHMO quality tier to load (`'controlled'` or `'raw'`) from `obs/tahmo/{tier}/` or tagged Parquet/Zarr metadata |
| `use_hf` | `bool` | `False` | Opt-in to online Hugging Face Hub streaming |
| `token` | `Optional[str]` | `None` | Optional Hugging Face access token |

---

## 2. Dataset Properties & Scoped Metadata Registries

An instantiated `MasharikiWeatherDataset` exposes properties for querying active variables, temporal ranges, and station catalogs:

```python
# Active vs available parameters
print("Available Parameters:", dataset.available_parameters)
print("Active Parameters:", dataset.parameters)

# Active vs available years
print("Available Years:", dataset.available_years)

# Active stations
print(f"Active Station Count: {len(dataset.stations)}")
print("Sample Stations:", dataset.stations[:5])
```

### Station and Parameter Metadata Tables

Station and parameter metadata are scoped to the sources configured in `source_obs`:

```python
# Inspect station catalog (indexed by station_id)
stations_df = dataset.installation
print(stations_df[["name", "latitude", "longitude", "elevation", "start_date"]].head())

# Inspect parameter catalog (indexed by parameter)
params_df = dataset.parameters_table
print(params_df[["standard_name", "units", "resampling_method"]].head())
```

### Station Lifecycles & Naming

* **Operational Start Dates:** The dataset inspects valid non-null observation timestamps per station to resolve operational `start_date` bounds, falling back to installation records when needed.
* **Station Names:** Station names resolve cleanly from physical metadata (`location.name`, `location.city`, `label`, `name`) so stations have readable names alongside their `station_id`.

---

## 3. Complete 33-Variable TAHMO Parameter Catalog

MasharikiWeather supports the complete 33-parameter catalog for the TAHMO network (plus integrated `surface_solar_radiation_downwards` in `J m**-2`). All variables are mapped to CF-compliant standard names with canonical physical units (`degC` for temperature, `mm` for accumulated precipitation, `Pa` for pressure, `%` for relative humidity — converting TAHMO native `kPa` pressures and fractional `[0, 1]` relative humidity when `harmonize=True`) and default aggregation methods:

| Parameter Name | Canonical Name | Code | CF Standard Name | Units | Physical Type | Aggregation |
|---|---|---|---|---|---|---|
| Atmospheric Pressure | `surface_pressure` | `ap` | `surface_air_pressure` | `Pa` | PHYSICAL | `mean` |
| Convective Precipitation | `convective_precipitation` | `cp` | `convective_precipitation_amount` | `mm` | PRECIPITATION | `sum` |
| Water Depth | `water_depth` | `dw` | `depth` | `m` | HYDROLOGICAL | `mean` |
| Soil Electrical Conductivity | `soil_electrical_conductivity` | `ec` | `soil_electrical_conductivity` | `mS cm**-1` | ELECTRICAL | `mean` |
| Water Electrical Conductivity | `water_electrical_conductivity` | `ew` | `sea_water_electrical_conductivity` | `mS cm**-1` | ELECTRICAL | `mean` |
| Humidity Sensor Temp | `relative_humidity_sensor_temperature` | `ht` | `temperature` | `degC` | DIAGNOSTIC | `mean` |
| Logger Battery Voltage | `logger_battery_voltage` | `lb` | `battery_voltage` | `V` | DIAGNOSTIC | `mean` |
| Lightning Distance | `lightning_average_distance` | `ld` | `lightning_distance` | `km` | PHYSICAL | `mean` |
| Lightning Strike Count | `lightning_strike_count` | `le` | `number_of_lightning_discharges` | `count` | DIAGNOSTIC | `sum` |
| Logger Pressure | `logger_internal_pressure` | `lp` | `air_pressure` | `Pa` | DIAGNOSTIC | `mean` |
| Logger Temperature | `logger_internal_temperature` | `lt` | `temperature` | `degC` | DIAGNOSTIC | `mean` |
| Soil Matric Potential | `soil_matric_potential` | `mp` | `soil_water_potential` | `kPa` | HYDROLOGICAL | `mean` |
| Precipitation Drop Count | `precipitation_drop_count` | `pd` | `number_of_precipitation_drops` | `count` | PRECIPITATION | `sum` |
| Total Precipitation | `total_precipitation` | `pr` | `precipitation_amount` | `mm` | PRECIPITATION | `sum` |
| Tipping Bucket Tips | `tipping_bucket_tip_count` | `pt` | `number_of_rain_gauge_tips` | `count` | PRECIPITATION | `sum` |
| Pore Water Permittivity | `permittivity_pore_water` | `pw` | `relative_permittivity` | `1` | ELECTRICAL | `mean` |
| Relative Humidity | `relative_humidity` | `rh` | `relative_humidity` | `%` | PHYSICAL | `mean` |
| Precipitation Rate | `precipitation_rate` | `rn` | `rainfall_rate` | `mm h-1` | PRECIPITATION | `mean` |
| Sunshine Duration | `sunshine_duration` | `sd` | `duration_of_sunshine` | `s` | RADIATION | `sum` |
| Soil Moisture | `soil_moisture` | `sm` | `volume_fraction_of_water_in_soil` | `m**3 m**-3` | HYDROLOGICAL | `mean` |
| Downwelling Shortwave Flux | `surface_downwelling_shortwave_flux` | `ra` / `sr` | `surface_downwelling_shortwave_flux_in_air` | `W m**-2` | RADIATION | `mean` |
| Canopy Temperature | `canopy_temperature` | `tc` | `surface_temperature` | `degC` | PHYSICAL | `mean` |
| 2m Dewpoint Temperature | `2m_dewpoint_temperature` | `td` | `dew_point_temperature` | `degC` | PHYSICAL | `mean` |
| 2m Temperature | `2m_temperature` | `te` | `air_temperature` | `degC` | PHYSICAL | `mean` |
| Temperature Probe | `temperature_probe` | `tp` | `temperature` | `degC` | PHYSICAL | `mean` |
| Ultraviolet Index | `uv_index` | `uv` | `ultraviolet_index` | `1` | RADIATION | `mean` |
| Vapor Pressure | `vapor_pressure` | `vp` | `water_vapor_partial_pressure_in_air` | `Pa` | PHYSICAL | `mean` |
| Wind Direction | `wind_direction` | `wd` | `wind_from_direction` | `degrees` | PHYSICAL | `circular_mean` |
| Wind Gust Speed | `wind_speed_of_gust` | `wg` | `wind_speed_of_gust` | `m s**-1` | PHYSICAL | `max` |
| Water Level | `water_level` | `wl` | `water_surface_height_above_reference_datum` | `m` | HYDROLOGICAL | `mean` |
| River Water Discharge | `water_volume_transport_in_river` | `wq` | `water_volume_transport_in_river_channel` | `m**3 s**-1` | HYDROLOGICAL | `mean` |
| Wind Speed | `wind_speed` | `ws` | `wind_speed` | `m s**-1` | PHYSICAL | `mean` |
| Water Velocity | `water_velocity` | `wv` | `water_velocity` | `m s**-1` | HYDROLOGICAL | `mean` |

---

## 4. Multi-Scale Topography Streaming & Persistence

Topography strongly modulates convective precipitation, diurnal thermal cycles, and wind flow regimes across East Africa. MasharikiWeather integrates a 17-channel continental African topography dataset:

### 4.1 Topography Channels

| Channel Identifier | Physical Description | Units / Scale |
|---|---|---|
| `dem` | Surface digital elevation model | Metres above sea level |
| `Slope` | Terrain slope steepness | Degrees |
| `Aspect` | Terrain slope orientation | Degrees azimuth $[0^\circ, 360^\circ)$ |
| `LandCover` | Land cover classification category | Categorical integer code |
| `DistanceToWater` | Proximity to open surface water bodies | Metres |
| `ASPECT_2000M_SIGRATIO1` | Terrain aspect at 2 km spatial filter radius | Degrees azimuth |
| `ASPECT_10000M_SIGRATIO1` | Terrain aspect at 10 km spatial filter radius | Degrees azimuth |
| `SLOPE_2000M_SIGRATIO1` | Terrain slope at 2 km spatial filter radius | Degrees |
| `SLOPE_10000M_SIGRATIO1` | Terrain slope at 10 km spatial filter radius | Degrees |
| `SN_DERIVATIVE_2000M_SIGRATIO1` | South-North spatial terrain gradient at 2 km filter | Dimensionless |
| `SN_DERIVATIVE_10000M_SIGRATIO1` | South-North spatial terrain gradient at 10 km filter | Dimensionless |
| `WE_DERIVATIVE_2000M_SIGRATIO1` | West-East spatial terrain gradient at 2 km filter | Dimensionless |
| `WE_DERIVATIVE_10000M_SIGRATIO1` | West-East spatial terrain gradient at 10 km filter | Dimensionless |
| `STD_2000M` | Elevation standard deviation (roughness) at 2 km radius | Metres |
| `STD_10000M` | Elevation standard deviation (roughness) at 10 km radius | Metres |
| `TPI_2000M` | Topographic Position Index (ridge/valley) at 2 km radius | Metres |
| `TPI_10000M` | Topographic Position Index (ridge/valley) at 10 km radius | Metres |

### 4.2 Object-Oriented Interface

```python
# Query available static topographic variables
print("Available Topography Variables:", dataset.available_topography)

# Access the gridded 2D xarray.Dataset
topo_ds = dataset.topography
print("Gridded Topography Dataset:", topo_ds)

# Retrieve a cropped bounding box slice using canonical SpatialBoundingBox or [lat_min, lon_min, lat_max, lon_max]
from masharikiweather.extract.apis.base import SpatialBoundingBox

ea_bbox = SpatialBoundingBox(lat_min=-5.0, lat_max=5.0, lon_min=33.0, lon_max=42.0)
east_africa_topo = dataset.get_topography_data(
    variables=["dem", "Slope", "TPI_2000M", "TPI_10000M"],
    bbox=ea_bbox,  # Equivalent sequence: [-5.0, 33.0, 5.0, 42.0]
)
print("Cropped Topography Slice:", east_africa_topo)
```

### 4.3 Automatic Station Topography Interpolation

During dataset initialization, `interpolate_topography()` samples the continental terrain fields directly onto station coordinates:
* Continuous fields (`dem`, `Slope`, `TPI`, `STD`, directional derivatives) use bilinear interpolation.
* Categorical fields (`LandCover`) use nearest-neighbor interpolation.
* Aspect angles are decomposed into continuous sine and cosine columns (`Aspect_sin`, `Aspect_cos`):

  $$
  \mathrm{Aspect\_sin} = \sin\left(\theta \cdot \frac{\pi}{180}\right), \quad \mathrm{Aspect\_cos} = \cos\left(\theta \cdot \frac{\pi}{180}\right)
  $$

* These attributes are added to `stations_table` and `installation`, and saved to `{root_dir}/metadata/stations.parquet` and `{root_dir}/metadata/installation.parquet`.

```python
# Inspect station installation catalog with interpolated topographic attributes
stations_df = dataset.installation
print(stations_df[["dem", "Slope", "Aspect_sin", "Aspect_cos", "TPI_2000M", "TPI_10000M"]].head())
```

---

## 5. Station Observations

Observation methods return pandas DataFrames indexed by `time` with columns formatted as a two-level MultiIndex `(station_id, parameter)`. When `return_mask=True` is passed, the companion `mask_df` uses unified boolean validity semantics: **`True=valid`, `False=missing`**. Train, validation, and test partitioning is left to user code via explicit `first_date`/`last_date` slicing and `stations` filtering (there are no built-in dataset split parameters).

### 5.1 Generic Source Accessor (`get_source_observations`)

`get_source_observations(source=..., ...)` works identically for any built-in network (`"tahmo"`, `"ghcn"`, `"cds_insitu"`) as well as any third-party station plugin registered in `SourceRegistry`:

```python
obs_df, mask_df = dataset.get_source_observations(
    source="tahmo",
    stations=["TA00001", "TA00016"],
    parameters=["2m_temperature", "total_precipitation"],
    first_date="2023-01-01 00:00",
    last_date="2023-01-07 23:00",
    return_mask=True,  # mask_df: True=valid, False=missing
)
```

### 5.2 TAHMO Network

By default, `MasharikiWeatherDataset` loads quality-controlled TAHMO observations (`tahmo_dataset="controlled"`). Pass `tahmo_dataset="raw"` to load unmasked raw observations extracted with `dataset="raw"`:

```python
# Retrieve temperature and precipitation for specific TAHMO stations
df_tahmo, mask_tahmo = dataset.get_tahmo_observations(
    stations=["TA00001", "TA00016"],
    parameters=["2m_temperature", "total_precipitation"],
    first_date="2023-01-01 00:00",
    last_date="2023-01-07 23:00",
    return_mask=True,
)

# Load raw (unmasked) TAHMO tier when extracted alongside controlled data
raw_dataset = MasharikiWeatherDataset(
    root="./mashariki-data",
    years=[2023],
    source_obs=["tahmo"],
    tahmo_dataset="raw",
)

print(df_tahmo.head())
```

Output DataFrame structure:

```text
                                  TA00001                                  TA00016             
                       2m_temperature total_precipitation       2m_temperature total_precipitation  
time                                                                                       
2023-01-01 00:00:00              21.4                 0.0                 20.1                 0.0
2023-01-01 01:00:00              20.8                 0.2                 19.7                 0.0
```

### 5.3 Copernicus In-Situ Network

```python
df_cds = dataset.get_cds_insitu_observations(
    stations=["CDS_NBO"],
    parameters=["2m_temperature", "surface_pressure"],
    first_date="2023-01-01",
    last_date="2023-01-07",
)
print(df_cds.head())
```

### 5.4 NOAA GHCN Network (Daily & Hourly)

```python
df_ghcn = dataset.get_ghcn_observations(
    stations=["KE000063612"],
    parameters=["2m_temperature", "total_precipitation"],
    first_date="2023-01-01",
    last_date="2023-01-07",
)
print(df_ghcn.head())
```

### 5.5 Combined Observations & Multi-Source Alignment

`get_observations()` extracts data across all active networks:

```python
df_all = dataset.get_observations(
    parameters=["2m_temperature", "total_precipitation"],
    first_date="2023-01-01",
    last_date="2023-01-07",
)
```

`MasharikiWeatherDataset.align_observations()` combines multiple station observation tables onto a unified three-level MultiIndex `(source, station_id, parameter)`:

```python
tables = {
    "tahmo": dataset.get_tahmo_observations(parameters=["2m_temperature"]),
    "ghcn": dataset.get_ghcn_observations(parameters=["2m_temperature"]),
}

aligned_df = MasharikiWeatherDataset.align_observations(tables, how="outer")
print("Aligned MultiIndex Columns:", aligned_df.columns.names)
```

### 5.6 Collocated Sensor Preservation

When multiple sensors measure the same physical parameter at a single station (e.g. redundant relative humidity probes `rh_S001402` and `rh_S001403`):
* Each sensor stream is preserved in an independent column named `<variable>_<sensor_id>`.
* Quality-flagged values (flag $\neq 1$) are masked to `NaN`.
* Requesting canonical `relative_humidity` extracts and aligns both channels without destructive averaging.

### 5.7 NumPy Tensor Export

Setting `as_numpy=True` exports observations as 3D NumPy arrays:

```python
data_tensor, mask_tensor = dataset.get_tahmo_observations(
    stations=["TA00001", "TA00016"],
    parameters=["2m_temperature", "total_precipitation"],
    as_numpy=True,
    return_mask=True,
)

# Output tensor shape: (T_time_steps, N_stations, C_parameters)
print("Data Tensor Shape:", data_tensor.shape)
print("Mask Tensor Shape:", mask_tensor.shape)
```

---

## 6. Conservative Temporal Resampling

When converting observation time series between temporal resolutions (for example, 5-minute sampling to 1-hour or daily averages), MasharikiWeather applies physically conservative aggregation rules:

```python
# Resample dataset observations to 3-hourly intervals
dataset_3h = dataset.resample(freq="3h")
```

### Resampling Rules

* **Flux Quantities (Precipitation, Solar Radiation):**
  Accumulated fluxes are summed over each interval $\Delta t$ with `min_count=1` so all-missing intervals stay `NaN` rather than becoming `0.0`:

  $$
  Y_{\text{flux}}[t] = \sum_{k \in \Delta t} X_{\text{flux}}[k]
  $$

* **State Variables (Temperature, Pressure, Relative Humidity, Wind Speed):**
  Scalar state variables are averaged using arithmetic means (`"mean"`).
* **Circular Angles (Wind Direction):**
  Wind direction (`"wind_direction"`) is averaged using circular mean in $[0^\circ, 360^\circ)$ (`atan2(mean(sin), mean(cos))`) so angles near $359^\circ$ and $1^\circ$ wrap cleanly to $0^\circ$.
* **Extrema (Minimum/Maximum Temperature, Wind Gusts):**
  Minimum temperatures use interval minima (`"min"`) and wind gusts use interval maxima (`"max"`).
* **Quality Masks:**
  Boolean validity masks are combined using logical OR (`True` if at least one sample in the interval was valid).

---

## 7. Gridded Reanalysis Fusion

### 7.1 Loading Gridded Fields

Gridded reanalysis fields (such as ERA5) can be loaded into memory or lazily accessed as `xarray.Dataset` objects:

```python
# Load gridded datasets for specified years
gridded_dict = dataset.load_gridded_datasets(groups=["era5"], years=[2023])
era5_ds = gridded_dict["era5"]
print("Loaded ERA5 Fields:", list(era5_ds.data_vars))
```

### 7.2 Station-Level Gridded Extraction

`get_gridded_for_stations()` interpolates gridded reanalysis fields directly onto station coordinates in canonical physical units (`degC`, `mm`, `Pa`) and returns a matched boolean validity mask `mask_df` where **`True=valid` and `False=missing`**:

```python
gridded_station_df, mask_df = dataset.get_gridded_for_stations(
    groups=["era5"],
    stations=["TA00001", "TA00016"],
    variables=["total_precipitation", "2m_temperature"],
    method_overrides={"total_precipitation": "linear", "2m_temperature": "nearest"},
    first_date="2023-01-01",
    last_date="2023-01-07",
)

print("Station-Aligned ERA5 Features:")
print(gridded_station_df["era5"].head())
print("Valid Fraction:", mask_df["era5"].mean())
```
