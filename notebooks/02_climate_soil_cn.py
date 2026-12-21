"""
Step 3: Climate forcing analysis, Gumbel design storms, OpenLandMap HSG
classification, spatial Curve Number (CN) scenarios, and HEC-HMS parameter prep.

Case study: Qamashi foothill catchment (~51.82 km2, EPSG:32642), Uzbekistan.

Inputs (data/raw/ and data/processed/):
  - data/raw/qamashi_chirps_daily.csv          (CHIRPS v2.0 daily, 2000-2024)
  - data/raw/qamashi_mod16a2gf_8day.csv        (MOD16A2GF v061 8-day, 2015-2024)
  - data/raw/qamashi_soil_openlandmap.tif      (OpenLandMap clay/sand/tex, 250 m)
  - data/processed/catchment.gpkg
  - data/processed/outlet_snapped.gpkg
  - data/processed/dem_prepared.tif
  - data/processed/worldcover_catchment.tif

Outputs (data/processed/ and figures/):
  - climate_monthly_summary.csv
  - climate_annual_summary.csv
  - design_storms_gumbel.csv
  - soil_hsg_summary.csv
  - cn_landcover_hsg_table.csv
  - hec_hms_parameters.csv
  - figures/02_climate_water_balance.png
  - figures/03_soil_hsg_cn.png
"""

from collections import deque
from datetime import date, timedelta
from pathlib import Path
import math
import numpy as np

# Compatibility shim for NumPy 2.4+ where np.in1d was removed (still called by pysheds)
if not hasattr(np, "in1d"):
    np.in1d = lambda ar1, ar2, *args, **kwargs: np.isin(ar1, ar2, *args, **kwargs)

import pandas as pd
import geopandas as gpd
import rasterio
from rasterio.features import rasterize
from rasterio.mask import mask as rio_mask
from rasterio.warp import reproject, Resampling
from pysheds.grid import Grid
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch

# -----------------------------------------------------------------------------
# 1. Paths and input checks
# -----------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
DATA_RAW = DATA_DIR / "raw"
DATA_PROC = DATA_DIR / "processed"
FIGURES = ROOT / "figures"

FIGURES.mkdir(parents=True, exist_ok=True)

CHIRPS_CSV = DATA_RAW / "qamashi_chirps_daily.csv"
MOD16_CSV = DATA_RAW / "qamashi_mod16a2gf_8day.csv"
SOIL_TIF = DATA_RAW / "qamashi_soil_openlandmap.tif"

CATCH_GPKG = DATA_PROC / "catchment.gpkg"
OUTLET_GPKG = DATA_PROC / "outlet_snapped.gpkg"
DEM_PREP = DATA_PROC / "dem_prepared.tif"
WC_CLIP = DATA_PROC / "worldcover_catchment.tif"

REQUIRED = [CHIRPS_CSV, MOD16_CSV, SOIL_TIF, CATCH_GPKG, OUTLET_GPKG, DEM_PREP, WC_CLIP]
for p in REQUIRED:
    if not p.exists():
        alt = DATA_DIR / p.name
        hint = f" (Found in data\\ instead — please move it to data\\raw\\!)" if alt.exists() else ""
        raise FileNotFoundError(f"Missing required file: {p}{hint}")

# D8 directional map (N, NE, E, SE, S, SW, W, NW) matching Step 1.5
DIRMAP = (64, 128, 1, 2, 4, 8, 16, 32)
DIR_OFFSETS = {
    64: (-1, 0),
    128: (-1, 1),
    1: (0, 1),
    2: (1, 1),
    4: (1, 0),
    8: (1, -1),
    16: (0, -1),
    32: (-1, -1),
}

# OpenLandMap USDA texture class code -> (name, HSG numeric 1=A, 2=B, 3=C, 4=D)
TEX_TO_NAME_HSG = {
    1: ("Clay", 4),
    2: ("Silty clay", 4),
    3: ("Sandy clay", 4),
    4: ("Clay loam", 3),
    5: ("Silty clay loam", 3),
    6: ("Sandy clay loam", 3),
    7: ("Loam", 2),
    8: ("Silt loam", 2),
    9: ("Sandy loam", 2),
    10: ("Silt", 2),
    11: ("Loamy sand", 1),
    12: ("Sand", 1),
}
HSG_LABELS = {1: "A", 2: "B", 3: "C", 4: "D"}
HSG_COLORS = {1: "#fdae61", 2: "#a6d96a", 3: "#66bd63", 4: "#3288bd"}

# ESA WorldCover 2021 names
WC_NAMES = {
    10: "Tree cover",
    20: "Shrubland",
    30: "Grassland",
    40: "Cropland",
    50: "Built-up",
    60: "Bare / sparse veg.",
    80: "Permanent water",
}

# USDA-NRCS TR-55 (1986) AMC-II Curve Numbers by (WorldCover class, HSG)
# Note: Rural Built-up uses dirt/gravel roads & farmstead-mixed proxy (72/82/87/89).
CN_BASE = {
    10: {1: 36, 2: 60, 3: 73, 4: 79},  # Woods, fair
    20: {1: 35, 2: 56, 3: 70, 4: 77},  # Brush / shrubland, fair
    30: {1: 49, 2: 69, 3: 79, 4: 84},  # Grassland / rangeland, fair
    40: {1: 65, 2: 76, 3: 84, 4: 88},  # Small grain, straight row, poor (S0 baseline)
    50: {1: 72, 2: 82, 3: 87, 4: 89},  # Rural built-up & roads proxy
    60: {1: 77, 2: 86, 3: 91, 4: 94},  # Fallow / bare soil
    80: {1: 98, 2: 98, 3: 98, 4: 98},  # Permanent water
}
# Conservation agriculture on Cropland (class 40):
# S100: crop residue cover + contouring (good condition, TR-55 Table 2-2b)
CN_CROP_CA = {1: 60, 2: 72, 3: 80, 4: 84}
# Sensitivity upper bound: conservation residue + contouring & terracing (good)
CN_CROP_CA_TERR = {1: 58, 2: 69, 3: 77, 4: 80}

# -----------------------------------------------------------------------------
# 2. Load catchment geometry
# -----------------------------------------------------------------------------
print("1/6 Loading catchment vector and outlet...")
catch_gdf = gpd.read_file(CATCH_GPKG)
catch_geom = catch_gdf.geometry.iloc[0]
catch_area_km2 = float(catch_geom.area / 1e6)
outlet_gdf = gpd.read_file(OUTLET_GPKG)
snapped_pt = outlet_gdf.loc[outlet_gdf["type"] == "snapped", "geometry"].iloc[0]

# -----------------------------------------------------------------------------
# 3. Climate forcing: CHIRPS daily (2000-2024) & MOD16A2GF 8-day (2015-2024)
# -----------------------------------------------------------------------------
print("2/6 Processing CHIRPS daily precipitation and MOD16A2GF ET/PET...")
p_df = pd.read_csv(CHIRPS_CSV)
p_df["date"] = pd.to_datetime(p_df["date"])
p_df["precip_mm"] = pd.to_numeric(p_df["precip_mm"], errors="coerce")
p_df = p_df.sort_values("date").drop_duplicates("date")
p_df["year"] = p_df["date"].dt.year
p_df["month"] = p_df["date"].dt.month

p_missing = int(p_df["precip_mm"].isna().sum())
p_annual = p_df.groupby("year").agg(
    precip_mm=("precip_mm", "sum"),
    amp_1d_mm=("precip_mm", "max"),
    wet_days_gt1mm=("precip_mm", lambda s: int((s >= 1.0).sum())),
).reset_index()

p_monthly_by_yr = p_df.groupby(["year", "month"])["precip_mm"].sum().reset_index()
p_monthly_mean = p_monthly_by_yr.groupby("month")["precip_mm"].mean().rename("precip_mm")

# Expand MOD16A2GF composites to exact daily values (handles 5- or 6-day year-end composite)
et_raw = pd.read_csv(MOD16_CSV)
et_raw["date"] = pd.to_datetime(et_raw["date"])
et_raw["et_mm_8d"] = pd.to_numeric(et_raw["et_mm_8d"], errors="coerce")
et_raw["pet_mm_8d"] = pd.to_numeric(et_raw["pet_mm_8d"], errors="coerce")
et_raw = et_raw.sort_values("date").drop_duplicates("date")
et_missing = int(et_raw["et_mm_8d"].isna().sum())

daily_rows = []
for row in et_raw.itertuples(index=False):
    d0 = row.date.date()
    yr_end = date(d0.year, 12, 31)
    n_days = min(8, (yr_end - d0).days + 1)
    et_d = row.et_mm_8d / n_days if pd.notna(row.et_mm_8d) else np.nan
    pet_d = row.pet_mm_8d / n_days if pd.notna(row.pet_mm_8d) else np.nan
    for k in range(n_days):
        dk = d0 + timedelta(days=k)
        daily_rows.append((dk, dk.year, dk.month, et_d, pet_d))

et_daily = pd.DataFrame(daily_rows, columns=["date", "year", "month", "et_mm", "pet_mm"])
et_annual = et_daily.groupby("year").agg(
    et_mm=("et_mm", "sum"),
    pet_mm=("pet_mm", "sum"),
).reset_index()
et_monthly_by_yr = et_daily.groupby(["year", "month"])[["et_mm", "pet_mm"]].sum().reset_index()
et_monthly_mean = et_monthly_by_yr.groupby("month")[["et_mm", "pet_mm"]].mean()

# Combine monthly and annual summaries
month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
monthly_summary = pd.DataFrame({"month": range(1, 13), "month_name": month_names})
monthly_summary = (
    monthly_summary
    .merge(p_monthly_mean.reset_index(), on="month", how="left")
    .merge(et_monthly_mean.reset_index(), on="month", how="left")
)
monthly_summary["p_minus_et_mm"] = monthly_summary["precip_mm"] - monthly_summary["et_mm"]
monthly_summary["p_minus_pet_mm"] = monthly_summary["precip_mm"] - monthly_summary["pet_mm"]
monthly_summary = monthly_summary.round(2)
monthly_summary.to_csv(DATA_PROC / "climate_monthly_summary.csv", index=False)

annual_summary = p_annual.merge(et_annual, on="year", how="left").round(2)
annual_summary.to_csv(DATA_PROC / "climate_annual_summary.csv", index=False)

# Gumbel (EV1) Method of Moments frequency analysis on 25-yr AMP
amp_vals = p_annual["amp_1d_mm"].dropna().to_numpy(dtype=np.float64)
n_yrs = len(amp_vals)
amp_mean = float(np.mean(amp_vals))
amp_std = float(np.std(amp_vals, ddof=1))
euler_gamma = 0.5772156649
scale_alpha = (math.sqrt(6.0) / math.pi) * amp_std
loc_u = amp_mean - euler_gamma * scale_alpha

return_periods = [2, 5, 10, 25, 50]
storm_rows = []
for T in return_periods:
    y_T = -math.log(-math.log(1.0 - 1.0 / T))
    x_T = loc_u + scale_alpha * y_T
    storm_rows.append(
        {
            "return_period_yr": T,
            "exceedance_prob_pct": round(100.0 / T, 1),
            "gumbel_reduced_variate": round(y_T, 4),
            "precip_24h_mm": round(x_T, 2),
        }
    )
design_storms = pd.DataFrame(storm_rows)
design_storms.to_csv(DATA_PROC / "design_storms_gumbel.csv", index=False)

p10_mm = float(design_storms.loc[design_storms["return_period_yr"] == 10, "precip_24h_mm"].iloc[0])
p25_mm = float(design_storms.loc[design_storms["return_period_yr"] == 25, "precip_24h_mm"].iloc[0])

# Mean aridity index (P / PET) over overlapping 2015-2024 period
overlap = annual_summary.dropna(subset=["pet_mm"])
aridity_idx = float(overlap["precip_mm"].mean() / overlap["pet_mm"].mean())

# -----------------------------------------------------------------------------
# 4. Soil texture (OpenLandMap) -> HSG A/B/C/D
# -----------------------------------------------------------------------------
print("3/6 Classifying OpenLandMap soil texture into Hydrologic Soil Groups (HSG)...")
with rasterio.open(SOIL_TIF) as src:
    soil_clip, soil_tr = rio_mask(
        src, [catch_geom.__geo_interface__], crop=True, filled=True, nodata=np.nan
    )
    soil_crs = src.crs
    band_desc = src.descriptions

# Bands match gee/03_export_climate_soil.js order:
# 0..3: clay_b0, b10, b30, b60 | 4..7: sand_b0, b10, b30, b60 | 8..11: tex_b0, b10, b30, b60
clay_b0, clay_b10, clay_b30, clay_b60 = [soil_clip[i].astype(np.float32) for i in range(0, 4)]
sand_b0, sand_b10, sand_b30, sand_b60 = [soil_clip[i].astype(np.float32) for i in range(4, 8)]
tex_b30 = soil_clip[10]  # 30 cm subsoil texture class (1..12)

# Trapezoidal depth-weighted average 0-30 cm and 0-60 cm
clay_0_30 = (clay_b0 + 3.0 * clay_b10 + 2.0 * clay_b30) / 6.0
sand_0_30 = (sand_b0 + 3.0 * sand_b10 + 2.0 * sand_b30) / 6.0
clay_0_60 = (clay_b0 + 3.0 * clay_b10 + 5.0 * clay_b30 + 3.0 * clay_b60) / 12.0
sand_0_60 = (sand_b0 + 3.0 * sand_b10 + 5.0 * sand_b30 + 3.0 * sand_b60) / 12.0

valid_soil = (
    np.isfinite(clay_0_60)
    & (clay_0_60 >= 0)
    & (clay_0_60 <= 100)
    & np.isfinite(sand_0_60)
    & (sand_0_60 >= 0)
    & (sand_0_60 <= 100)
    & np.isfinite(tex_b30)
)
silt_0_60 = np.where(valid_soil, np.maximum(0.0, 100.0 - clay_0_60 - sand_0_60), np.nan)

# Map tex_b30 (1..12) to numeric HSG (1=A, 2=B, 3=C, 4=D)
hsg_soil = np.zeros(tex_b30.shape, dtype=np.uint8)
tex_int = np.rint(np.where(valid_soil, tex_b30, 0.0)).astype(np.int32)
for code, (_, hsg_num) in TEX_TO_NAME_HSG.items():
    hsg_soil[tex_int == code] = hsg_num

# Fallback if any valid pixel has missing texture code: assign via clay/sand thresholds
fallback_mask = valid_soil & (hsg_soil == 0)
if np.any(fallback_mask):
    hsg_soil[fallback_mask & (clay_0_60 >= 40)] = 4
    hsg_soil[fallback_mask & (clay_0_60 >= 27) & (clay_0_60 < 40)] = 3
    hsg_soil[fallback_mask & (sand_0_60 >= 70) & (clay_0_60 < 15)] = 1
    hsg_soil[fallback_mask & (hsg_soil == 0)] = 2

soil_px_area_km2 = abs(soil_tr.a * soil_tr.e) / 1e6
total_soil_px = int((hsg_soil > 0).sum())
if total_soil_px == 0:
    raise RuntimeError("No valid OpenLandMap soil pixels found inside catchment.")

hsg_rows = []
for h_num in [1, 2, 3, 4]:
    cnt = int((hsg_soil == h_num).sum())
    if cnt > 0:
        hsg_rows.append(
            {
                "hsg": HSG_LABELS[h_num],
                "pixel_count": cnt,
                "area_km2": round(cnt * soil_px_area_km2, 3),
                "share_pct": round(100.0 * cnt / total_soil_px, 2),
                "mean_clay_0_60_pct": round(float(np.nanmean(clay_0_60[hsg_soil == h_num])), 1),
                "mean_sand_0_60_pct": round(float(np.nanmean(sand_0_60[hsg_soil == h_num])), 1),
                "mean_silt_0_60_pct": round(float(np.nanmean(silt_0_60[hsg_soil == h_num])), 1),
            }
        )
soil_summary = pd.DataFrame(hsg_rows)
soil_summary.to_csv(DATA_PROC / "soil_hsg_summary.csv", index=False)

vals_h, cnts_h = np.unique(hsg_soil[hsg_soil > 0], return_counts=True)
dom_hsg_num = int(vals_h[np.argmax(cnts_h)])

tex_breakdown = []
for code in sorted(int(c) for c in np.unique(tex_int[tex_int > 0])):
    tname, hnum = TEX_TO_NAME_HSG.get(code, (f"Code {code}", dom_hsg_num))
    cnt = int((tex_int == code).sum())
    tex_breakdown.append((code, tname, HSG_LABELS[hnum], round(100.0 * cnt / total_soil_px, 1)))

# -----------------------------------------------------------------------------
# 5. Spatial Curve Number (CN) on 10 m WorldCover grid
# -----------------------------------------------------------------------------
print("4/6 Computing spatial Curve Number grids (S0, S50, S100)...")
with rasterio.open(WC_CLIP) as src:
    wc_arr = src.read(1)
    wc_tr = src.transform
    wc_crs = src.crs

px_area_wc_km2 = abs(wc_tr.a * wc_tr.e) / 1e6
valid_wc = wc_arr > 0

hsg_10m = np.zeros(wc_arr.shape, dtype=np.uint8)
reproject(
    source=hsg_soil,
    destination=hsg_10m,
    src_transform=soil_tr,
    src_crs=soil_crs,
    dst_transform=wc_tr,
    dst_crs=wc_crs,
    resampling=Resampling.nearest,
)
edge_filled = int(np.sum(valid_wc & (hsg_10m == 0)))
hsg_10m[valid_wc & (hsg_10m == 0)] = dom_hsg_num

cn_s0 = np.full(wc_arr.shape, np.nan, dtype=np.float32)
cn_s100 = np.full(wc_arr.shape, np.nan, dtype=np.float32)
cn_s100_terr = np.full(wc_arr.shape, np.nan, dtype=np.float32)

crosstab_rows = []
for lc_code in sorted(int(c) for c in np.unique(wc_arr[valid_wc])):
    base_map = CN_BASE.get(lc_code, {1: 65, 2: 76, 3: 84, 4: 88})
    for h_num in [1, 2, 3, 4]:
        m = (wc_arr == lc_code) & (hsg_10m == h_num)
        cnt = int(m.sum())
        if cnt == 0:
            continue
        c0 = base_map[h_num]
        c100 = CN_CROP_CA[h_num] if lc_code == 40 else c0
        ct = CN_CROP_CA_TERR[h_num] if lc_code == 40 else c0
        cn_s0[m] = c0
        cn_s100[m] = c100
        cn_s100_terr[m] = ct
        crosstab_rows.append(
            {
                "class_code": lc_code,
                "class_name": WC_NAMES.get(lc_code, f"Class {lc_code}"),
                "hsg": HSG_LABELS[h_num],
                "area_km2": round(cnt * px_area_wc_km2, 3),
                "share_pct": round(100.0 * cnt / int(valid_wc.sum()), 2),
                "cn_s0": c0,
                "cn_s50": round(0.5 * (c0 + c100), 1),
                "cn_s100": c100,
                "cn_s100_terr": ct,
            }
        )

cn_table = pd.DataFrame(crosstab_rows).sort_values("area_km2", ascending=False)
cn_table.to_csv(DATA_PROC / "cn_landcover_hsg_table.csv", index=False)

cn_s50 = 0.5 * (cn_s0 + cn_s100)
mean_cn_s0 = float(np.nanmean(cn_s0[valid_wc]))
mean_cn_s50 = float(np.nanmean(cn_s50[valid_wc]))
mean_cn_s100 = float(np.nanmean(cn_s100[valid_wc]))
mean_cn_terr = float(np.nanmean(cn_s100_terr[valid_wc]))

# -----------------------------------------------------------------------------
# 6. Catchment slope (%), exact longest D8 flow path L, SCS Lag & runoff check
# -----------------------------------------------------------------------------
print("5/6 Computing watershed slope, longest D8 flow path, and HEC-HMS parameters...")
with rasterio.open(DEM_PREP) as src:
    dem_full = src.read(1).astype(np.float32)
    dem_tr = src.transform
    dem_nodata = src.nodata
    dem_shape = dem_full.shape

dx = abs(dem_tr.a)
dy = abs(dem_tr.e)
catch_mask_full = rasterize(
    [(catch_geom.__geo_interface__, 1)],
    out_shape=dem_shape,
    transform=dem_tr,
    fill=0,
    dtype=np.uint8,
).astype(bool)

dem_for_grad = np.where((dem_full == dem_nodata) | np.isnan(dem_full), np.nan, dem_full)
dz_dy, dz_dx = np.gradient(dem_for_grad, dy, dx)
slope_pct_grid = np.hypot(dz_dx, dz_dy) * 100.0
mean_slope_pct = max(float(np.nanmean(slope_pct_grid[catch_mask_full])), 0.1)

grid = Grid.from_raster(str(DEM_PREP))
dem_r = grid.read_raster(str(DEM_PREP))
pit_filled = grid.fill_pits(dem_r)
flooded = grid.fill_depressions(pit_filled)
inflated = grid.resolve_flats(flooded)
fdir_arr = np.asarray(grid.flowdir(inflated, dirmap=DIRMAP), dtype=np.int32)

r_out, c_out = rasterio.transform.rowcol(dem_tr, snapped_pt.x, snapped_pt.y)
r_out = int(np.clip(r_out, 0, dem_shape[0] - 1))
c_out = int(np.clip(c_out, 0, dem_shape[1] - 1))
if not catch_mask_full[r_out, c_out]:
    rs_c, cs_c = np.where(catch_mask_full)
    idx_min = int(np.argmin((rs_c - r_out) ** 2 + (cs_c - c_out) ** 2))
    r_out, c_out = int(rs_c[idx_min]), int(cs_c[idx_min])

nrows, ncols = dem_shape
dist_m = np.full(dem_shape, -1.0, dtype=np.float64)
dist_m[r_out, c_out] = 0.0
q = deque([(r_out, c_out)])
reached = 0

while q:
    r, c = q.popleft()
    reached += 1
    d_curr = dist_m[r, c]
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr == 0 and dc == 0:
                continue
            nr, nc = r + dr, c + dc
            if nr < 0 or nr >= nrows or nc < 0 or nc >= ncols:
                continue
            if not catch_mask_full[nr, nc] or dist_m[nr, nc] >= 0:
                continue
            off = DIR_OFFSETS.get(int(fdir_arr[nr, nc]))
            if off is not None and (nr + off[0] == r) and (nc + off[1] == c):
                dist_m[nr, nc] = d_curr + math.hypot(dr * dy, dc * dx)
                q.append((nr, nc))

reach_pct = 100.0 * reached / int(catch_mask_full.sum())
if reach_pct >= 80.0:
    L_m = float(dist_m.max())
    L_method = f"Exact D8 upstream path ({reach_pct:.1f}% catchment reached)"
else:
    rs_c, cs_c = np.where(catch_mask_full)
    max_euc = float(np.max(np.hypot((rs_c - r_out) * dy, (cs_c - c_out) * dx)))
    L_m = 1.15 * max_euc
    L_method = f"1.15 x max Euclidean distance (D8 reached only {reach_pct:.1f}%)"

L_km = L_m / 1000.0
L_ft = L_m * 3.28084

def scs_metrics(cn_val: float, p_mm: float):
    S_mm = (25400.0 / cn_val) - 254.0
    Ia_mm = 0.2 * S_mm
    S_in = (1000.0 / cn_val) - 10.0
    tlag_hr = (L_ft ** 0.8) * ((S_in + 1.0) ** 0.7) / (1900.0 * (mean_slope_pct ** 0.5))
    Q_mm = ((p_mm - Ia_mm) ** 2) / (p_mm - Ia_mm + S_mm) if p_mm > Ia_mm else 0.0
    vol_m3 = Q_mm * 1e-3 * (catch_area_km2 * 1e6)
    return S_mm, Ia_mm, tlag_hr * 60.0, Q_mm, vol_m3

scenarios = [
    ("S0_Baseline", "Conventional tillage (SR poor)", mean_cn_s0),
    ("S50_CA50", "50% cropland CA (residue + contour)", mean_cn_s50),
    ("S100_CA100", "100% cropland CA (residue + contour)", mean_cn_s100),
    ("S100_Sens_Terr", "Sensitivity: 100% CA + terracing", mean_cn_terr),
]

hms_rows = []
base_q10, base_q25 = None, None
for code, desc, cn_val in scenarios:
    S_mm, Ia_mm, tlag_min, q10_mm, v10_m3 = scs_metrics(cn_val, p10_mm)
    _, _, _, q25_mm, v25_m3 = scs_metrics(cn_val, p25_mm)
    if base_q10 is None:
        base_q10, base_q25 = q10_mm, q25_mm
    red10 = ((q10_mm - base_q10) / base_q10 * 100.0) if base_q10 > 0 else 0.0
    red25 = ((q25_mm - base_q25) / base_q25 * 100.0) if base_q25 > 0 else 0.0
    hms_rows.append(
        {
            "scenario": code,
            "description": desc,
            "cn_amc2": round(cn_val, 2),
            "S_mm": round(S_mm, 1),
            "Ia_mm": round(Ia_mm, 1),
            "tlag_min_dynamic": round(tlag_min, 1),
            "Q10_mm": round(q10_mm, 2),
            "Vol10_k_m3": round(v10_m3 / 1000.0, 1),
            "Q10_delta_pct": round(red10, 1),
            "Q25_mm": round(q25_mm, 2),
            "Vol25_k_m3": round(v25_m3 / 1000.0, 1),
            "Q25_delta_pct": round(red25, 1),
        }
    )

hms_df = pd.DataFrame(hms_rows)
hms_df.to_csv(DATA_PROC / "hec_hms_parameters.csv", index=False)

# -----------------------------------------------------------------------------
# 7. Figures (English labels, GitHub-ready)
# -----------------------------------------------------------------------------
print("6/6 Generating diagnostic figures...")

fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16, 4.9), dpi=180, constrained_layout=True)

x = np.arange(1, 13)
ax1.bar(x, monthly_summary["precip_mm"], color="#2b83ba", alpha=0.88, width=0.68, label="Precip (CHIRPS 2000–2024)")
ax1.plot(x, monthly_summary["et_mm"], color="#1a9641", marker="o", linewidth=2.0, markersize=4.5, label="Actual ET (MOD16 2015–2024)")
ax1.plot(x, monthly_summary["pet_mm"], color="#d7191c", marker="s", linestyle="--", linewidth=1.8, markersize=4.0, label="PET (MOD16 2015–2024)")
ax1.set_xticks(x)
ax1.set_xticklabels(month_names, fontsize=8, rotation=30)
ax1.set_ylabel("Monthly depth (mm)")
ax1.set_title("Mean Monthly Water Balance\n(P vs ET & PET)", fontsize=10.5)
ax1.grid(axis="y", alpha=0.3)
ax1.legend(fontsize=7.5, loc="upper left", framealpha=0.92)

yrs = p_annual["year"].to_numpy()
p_yr = p_annual["precip_mm"].to_numpy()
p_yr_mean = float(np.mean(p_yr))
ax2.bar(yrs, p_yr, color="#4575b4", alpha=0.85, width=0.72)
ax2.axhline(p_yr_mean, color="#d73027", linestyle="--", linewidth=1.8, label=f"25-yr mean: {p_yr_mean:.0f} mm/yr")
ax2.set_xlabel("Year")
ax2.set_ylabel("Annual precipitation (mm)")
ax2.set_title("Annual Precipitation (CHIRPS)\n2000–2024", fontsize=10.5)
ax2.tick_params(axis="x", labelsize=8)
ax2.grid(axis="y", alpha=0.3)
ax2.legend(fontsize=8, loc="upper right", framealpha=0.92)

T_curve = np.logspace(np.log10(1.15), np.log10(60), 200)
p_curve = loc_u + scale_alpha * (-np.log(-np.log(1.0 - 1.0 / T_curve)))
amp_sorted = np.sort(amp_vals)
T_emp = (n_yrs + 1) / (n_yrs - np.arange(1, n_yrs + 1) + 1)

ax3.plot(T_curve, p_curve, color="#b2182b", linewidth=2.2, label="Gumbel (EV1) MOM fit")
ax3.scatter(T_emp, amp_sorted, color="#2166ac", edgecolor="white", s=40, zorder=5, label="Observed AMP (n = 25)")
for T_mark, p_mark in [(10, p10_mm), (25, p25_mm)]:
    ax3.scatter([T_mark], [p_mark], color="#fdae61", edgecolor="black", s=70, marker="D", zorder=6)
    ax3.annotate(
        f"T{T_mark}: {p_mark:.1f} mm",
        xy=(T_mark, p_mark),
        xytext=(0, 10),
        textcoords="offset points",
        ha="center",
        fontsize=8,
        fontweight="bold",
    )
ax3.set_xscale("log")
from matplotlib.ticker import NullFormatter
ax3.xaxis.set_minor_formatter(NullFormatter())
ax3.set_xticks([2, 5, 10, 25, 50])
ax3.set_xticklabels(["2", "5", "10", "25", "50"])
ax3.set_xlim(1.1, 65)
ax3.set_xlabel("Return period T (years, log scale)")
ax3.set_ylabel("Max 1-day precipitation (mm)")
ax3.set_title("Design Storm Frequency (24-h)\nCHIRPS Daily AMP (2000–2024)", fontsize=10.5)
ax3.grid(True, which="both", alpha=0.28)
ax3.legend(fontsize=8, loc="lower right", framealpha=0.92)

fig2_path = FIGURES / "02_climate_water_balance.png"
fig.savefig(fig2_path, bbox_inches="tight")
plt.close(fig)

fig, (ax1, ax2) = plt.subplots(
    1, 2, figsize=(13.2, 6.0), dpi=180, sharex=True, sharey=True, constrained_layout=True
)
wc_extent = [
    wc_tr.c,
    wc_tr.c + wc_arr.shape[1] * wc_tr.a,
    wc_tr.f + wc_arr.shape[0] * wc_tr.e,
    wc_tr.f,
]

present_hsg = sorted(int(h) for h in np.unique(hsg_10m[valid_wc]) if int(h) in HSG_COLORS)
cmap_hsg = ListedColormap([HSG_COLORS[h] for h in present_hsg])
norm_hsg = BoundaryNorm([i - 0.5 for i in range(len(present_hsg) + 1)], cmap_hsg.N)
hsg_idx = np.full(wc_arr.shape, -1, dtype=np.int16)
for i, h in enumerate(present_hsg):
    hsg_idx[valid_wc & (hsg_10m == h)] = i

ax1.imshow(np.ma.masked_where(hsg_idx < 0, hsg_idx), cmap=cmap_hsg, norm=norm_hsg, extent=wc_extent, origin="upper", interpolation="none")
catch_gdf.boundary.plot(ax=ax1, color="#222222", linewidth=1.8)
ax1.set_title("Hydrologic Soil Groups (HSG)\nOpenLandMap Texture (30 cm, 250 m)", fontsize=10.5)
ax1.set_xlabel("Easting (m, UTM 42N)", fontsize=9)
ax1.set_ylabel("Northing (m, UTM 42N)", fontsize=9)
ax1.ticklabel_format(style="plain", useOffset=False)
ax1.tick_params(axis="x", labelrotation=20, labelsize=8)
ax1.tick_params(axis="y", labelsize=8)
hsg_handles = [
    Patch(
        facecolor=HSG_COLORS[h],
        edgecolor="gray",
        label=f"HSG {HSG_LABELS[h]} ({100.0 * float(np.sum(valid_wc & (hsg_10m == h))) / float(valid_wc.sum()):.1f}%)",
    )
    for h in present_hsg
]
ax1.legend(handles=hsg_handles, loc="lower left", fontsize=8.5, framealpha=0.92)

im2 = ax2.imshow(
    np.ma.masked_where(~valid_wc, cn_s0),
    cmap="YlOrRd",
    vmin=65,
    vmax=95,
    extent=wc_extent,
    origin="upper",
    interpolation="none",
)
catch_gdf.boundary.plot(ax=ax2, color="#222222", linewidth=1.8)
ax2.set_title(
    f"Baseline Curve Number (S0, AMC-II)\nBasin mean CN: {mean_cn_s0:.1f} → S100: {mean_cn_s100:.1f}",
    fontsize=10.5,
)
ax2.set_xlabel("Easting (m, UTM 42N)", fontsize=9)
ax2.ticklabel_format(style="plain", useOffset=False)
ax2.tick_params(axis="x", labelrotation=20, labelsize=8)
ax2.tick_params(axis="y", labelleft=False)
cbar = fig.colorbar(im2, ax=ax2, fraction=0.046, pad=0.03)
cbar.set_label("SCS Curve Number (AMC-II)", fontsize=8.5)

fig3_path = FIGURES / "03_soil_hsg_cn.png"
fig.savefig(fig3_path, bbox_inches="tight")
plt.close(fig)

# -----------------------------------------------------------------------------
# 8. Console Summary Report
# -----------------------------------------------------------------------------
print("\n" + "=" * 72)
print("STEP 3 SUMMARY — CLIMATE, SOIL HSG, CN SCENARIOS & HEC-HMS PARAMETERS")
print("=" * 72)
print(f"Catchment area                : {catch_area_km2:.2f} km2")
print(f"Mean watershed slope (Y)      : {mean_slope_pct:.2f} %")
print(f"Longest flow path (L)         : {L_km:.2f} km  [{L_method}]")
print("-" * 72)
print(f"CHIRPS daily rows (2000-2024) : {len(p_df)} (missing: {p_missing})")
print(f"Annual precip (min/mean/max)  : {p_yr.min():.1f} / {p_yr_mean:.1f} / {p_yr.max():.1f} mm/yr")
print(f"MOD16A2GF composites (15-24)  : {len(et_raw)} (missing: {et_missing})")
print(f"Mean annual ET / PET (15-24)  : {et_annual['et_mm'].mean():.1f} / {et_annual['pet_mm'].mean():.1f} mm/yr")
print(f"Aridity Index (P / PET, 15-24): {aridity_idx:.2f}")
print("-" * 72)
print("Gumbel (EV1) 24-h Design Storms (CHIRPS AMP, n=25 yrs):")
print(design_storms.to_string(index=False))
print("-" * 72)
b_label = band_desc[10] if (band_desc and len(band_desc) > 10 and band_desc[10]) else "idx 11"
print(f"Soil texture (30 cm, OpenLandMap) | band desc check: {b_label}")
for code, tname, hlbl, pct in tex_breakdown:
    print(f"  Code {code:2d} — {tname:18s} -> HSG {hlbl} ({pct:.1f}%)")
print("Soil HSG summary (0-60 cm mean texture fractions):")
print(soil_summary.to_string(index=False))
if edge_filled:
    print(f"  (Note: {edge_filled} border 10 m pixels filled with dominant HSG {HSG_LABELS[dom_hsg_num]})")
print("-" * 72)
print("HEC-HMS 4.14 Parameter Sheet & Analytical SCS Check:")
print(hms_df.to_string(index=False))
print("-" * 72)
print(f"Saved figures : {fig2_path.name}, {fig3_path.name}")
print("Saved CSVs    : data/processed/ (6 files)")
print("=" * 72)
