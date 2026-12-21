# Impact of Conservation Agriculture (CA) and Terracing on Surface Runoff in Qamashi (HEC-HMS 4.14)

A comparative hydrologic modeling study evaluating how **Conservation Agriculture (CA)** adoption and **terracing** affect peak discharge and total surface runoff volume under design storm events in a semi-arid watershed in **Qamashi, Uzbekistan**.

## 1. Study Area & Model Setup

* **Location:** Qamashi District, Kashkadarya Region, Uzbekistan (semi-arid foothills)

* **Watershed Area:** `51.8 km²`

* **Software:** HEC-HMS `4.14` (hydrologic modeling), Python `3.13` (`matplotlib`, `numpy`)

* **Loss Method:** SCS Curve Number (`SCS-CN`), Antecedent Moisture Condition `AMC II`

* **Transform Method:** SCS Unit Hydrograph (`Lag Time`)

* **Design Storms:** SCS Type II 24-hour distribution

  * **T10 (10-year return period):** `34.60 mm`

  * **T25 (25-year return period):** `40.70 mm`

## 2. Management Scenarios

| Scenario ID | Description | Composite CN | 
| ----- | ----- | ----- | 
| **`S0_Baseline`** | Conventional tillage / baseline land management | `76.45` | 
| **`S50_CA50`** | 50% watershed adoption of Conservation Agriculture (mulch / reduced tillage) | `75.75` | 
| **`S100_CA100`** | 100% watershed adoption of Conservation Agriculture | `75.05` | 
| **`S100_Sens_Terr`** | Sensitivity scenario: 100% CA + contour terracing / water harvesting | `74.00` | 

## 3. Simulation Results

### Peak Discharge (`m³/s`)

| Scenario | T10 (`34.6 mm`) | Δ vs Baseline (T10) | T25 (`40.7 mm`) | Δ vs Baseline (T25) | 
| ----- | ----- | ----- | ----- | ----- | 
| **`S0_Baseline`** | `6.5` | — | `11.7` | — | 
| **`S50_CA50`** | `5.7` | **`-12.3%`** | `10.5` | **`-10.3%`** | 
| **`S100_CA100`** | `5.0` | **`-23.1%`** | `9.5` | **`-18.8%`** | 
| **`S100_Sens_Terr`** | `4.1` | **`-36.9%`** | `8.0` | **`-31.6%`** | 

### Total Runoff Volume (`1000 m³`)

| Scenario | T10 (`34.6 mm`) | Δ vs Baseline (T10) | T25 (`40.7 mm`) | Δ vs Baseline (T25) | 
| ----- | ----- | ----- | ----- | ----- | 
| **`S0_Baseline`** | `191.5` | — | `314.8` | — | 
| **`S50_CA50`** | `174.9` | **`-8.7%`** | `292.6` | **`-7.1%`** | 
| **`S100_CA100`** | `159.1` | **`-16.9%`** | `271.4` | **`-13.8%`** | 
| **`S100_Sens_Terr`** | `137.2` | **`-28.4%`** | `241.4` | **`-23.3%`** | 

## 4. Key Takeaways

1. **Disproportionate impact of small CN shifts:** A relatively modest reduction in composite `CN` from `76.45` to `74.00` (`-2.45` points) drives a **`-36.9%`** drop in peak discharge for `T10` and **`-31.6%`** for `T25` events, illustrating the strong non-linearity of the SCS-CN method in semi-arid conditions.

2. **Higher efficiency during moderate storms:** CA and terracing achieve greater relative runoff reduction during frequent, moderate storms (`T10`) compared to more extreme events (`T25`), where soil storage capacity fills more quickly.

3. **Practical implication:** Combining soil cover (Conservation Agriculture) with structural measures (terracing) substantially increases water retention and reduces peak flash-flood erosion risk.

### Key Visuals

![HEC-HMS Scenario Comparison](hec_hms/qamashi_hec_hms_comparison.png)

![Catchment Delineation](figures/01_catchment_delineation.png)
![Candidate Outlets](figures/01b_candidate_outlets.png)
![Climate and Water Balance](figures/02_climate_water_balance.png)
![Soil HSG and Curve Number](figures/03_soil_hsg_cn.png)

## 5. Modeling Limitations & Assumptions

This study is intended for **relative scenario comparison (`Δ%`)** rather than absolute flood forecasting. Key limitations include:

* **Ungauged basin:** No observed streamflow data were available for formal calibration and validation (`NSE`, `PBIAS`, `RMSE`).

* **Lumped modeling approach:** Spatial heterogeneity of soils, slope, and land management within the `51.8 km²` watershed is represented via composite parameters.

* **Uniform rainfall:** Design storms assume uniform spatial distribution across the entire watershed.

* **No baseflow or channel routing:** Baseflow separation and dynamic channel routing were excluded to isolate surface runoff generation response.

## 6. Repository Structure

```
agrohydrology-qamashi/
├── figures/                                # Catchment, climate, soil & CN maps
│   ├── 01_catchment_delineation.png
│   ├── 01b_candidate_outlets.png
│   ├── 02_climate_water_balance.png
│   └── 03_soil_hsg_cn.png
├── hec_hms/                                # Hydrologic modeling & visualization
│   ├── Qamashi_CA_Scenarios/               # HEC-HMS project files
│   ├── plot_results.py                     # Python visualization script
│   └── qamashi_hec_hms_comparison.png      # Comparative performance chart
├── notebooks/                              # Data processing & analysis notebooks
├── processed/                              # Cleaned tables, vector layers & parameters
├── raw/                                    # Raw climate datasets (CHIRPS, MODIS ET)
├── LICENSE
└── README.md

```

## 7. How to Reproduce the Chart

```
## 7. How to Reproduce the Study

1. **Data Preparation & Climate Analysis (`gee/` & `notebooks/`):**
   - Raw precipitation (`CHIRPS`) and evapotranspiration (`MODIS`) datasets are located in `raw/`.
   - Heavy raster layers (`Copernicus DEM 30m`, `ESA WorldCover 2021`, `OpenLandMap`) are excluded due to GitHub file size limits and can be exported via Google Earth Engine.
   - Pre-computed catchment boundaries, soil/landcover summaries, Curve Number (`CN`) tables, and Gumbel design storms are available in `processed/`.

2. **Hydrologic Modeling (`HEC-HMS 4.14`):**
   - Open the project inside `hec_hms/Qamashi_CA_Scenarios/` in **HEC-HMS 4.14**.
   - Run the basin and meteorological scenarios to reproduce peak discharge and total runoff volumes.

3. **Visualization (`Python 3.x`):**
   ```bash
   cd hec_hms
   python plot_results.py

```

### Software & Environment Requirements
   - **Hydrologic Modeling:** HEC-HMS `4.14`
   - **Remote Sensing:** Google Earth Engine (GEE)
   - **Python (`3.13`):**
     ```bash
     pip install matplotlib numpy pandas scipy geopandas shapely rasterio
     ```
     - *Visualization (`plot_results.py`):* `matplotlib`, `numpy`
     - *Data processing & geospatial analysis:* `pandas`, `scipy`, `geopandas`, `shapely`, `rasterio`

## Citation

If you use this repository or results in your work, please cite it as:

> Isabaev, N. (2026). *Impact of Conservation Agriculture (CA) and Terracing on Surface Runoff in Qamashi (HEC-HMS 4.14).* GitHub repository: `agrohydrology-qamashi`.

## License

This project is licensed under the **MIT License**.

## Author

**Nursulton Isabaev**

Agrohydrology & Water Resources Specialist, Independent Researcher

Email: [isabaev.nursulton.97@gmail.com](mailto:isabaev.nursulton.97@gmail.com)

LinkedIn: [linkedin.com/in/nursulton-isabaev-40737b310](https://www.linkedin.com/in/nursulton-isabaev-40737b310)

Qamashi, Uzbekistan
