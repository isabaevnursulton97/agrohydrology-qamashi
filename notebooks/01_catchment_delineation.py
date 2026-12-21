"""
Step 1.5: Automated catchment delineation and cropland share analysis.
Case study: Qamashi foothills catchment, Kashkadarya Region, Uzbekistan.

Selected outlet: Candidate #3 from Step 1.5b screening (balanced foothill relief,
~51.8 km2 interior basin, ~34.9% cropland, ~2.4% built-up).

Inputs (data/raw/):
  - qamashi_dem_glo30.tif         (Copernicus DEM GLO-30, ~30 m, EPSG:32642)
  - qamashi_worldcover_2021.tif   (ESA WorldCover 2021 v200, 10 m, EPSG:32642)

Outputs (data/processed/, figures/):
  - dem_prepared.tif              (DEM with explicit numeric nodata for pysheds)
  - dem_catchment.tif             (DEM clipped to delineated catchment)
  - worldcover_catchment.tif      (WorldCover clipped to delineated catchment)
  - catchment.gpkg                (Catchment polygon, EPSG:32642)
  - outlet_snapped.gpkg           (Snapped pour point, EPSG:32642)
  - landcover_summary.csv         (Area and share per WorldCover class)
  - figures/01_catchment_delineation.png
"""

from pathlib import Path
import numpy as np

# Compatibility shim for NumPy 2.4+ where np.in1d was removed (still called by pysheds)
if not hasattr(np, "in1d"):
    np.in1d = lambda ar1, ar2, *args, **kwargs: np.isin(ar1, ar2, *args, **kwargs)

import pandas as pd
import geopandas as gpd
import rasterio
from rasterio.features import shapes
from rasterio.mask import mask as rio_mask
from shapely.geometry import Point, shape
from pyproj import Transformer
from pysheds.grid import Grid
import matplotlib.pyplot as plt
from matplotlib.colors import LightSource, ListedColormap, BoundaryNorm
from matplotlib.patches import Patch

# -----------------------------------------------------------------------------
# 1. Configuration and paths
# -----------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = ROOT / "data" / "raw"
DATA_PROC = ROOT / "data" / "processed"
FIGURES = ROOT / "figures"

DATA_PROC.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)

DEM_RAW = DATA_RAW / "qamashi_dem_glo30.tif"
WC_RAW = DATA_RAW / "qamashi_worldcover_2021.tif"
DEM_PREP = DATA_PROC / "dem_prepared.tif"

# Final selected outlet: Candidate #3 from 01b_find_cropland_outlet.py
# (Alternative Candidate #4: OUTLET_LON = 66.45111, OUTLET_LAT = 38.78185)
OUTLET_LON = 66.56698
OUTLET_LAT = 38.86758
REF_AREA_KM2 = 51.82

# Flow accumulation thresholds (km2)
STREAM_AREA_KM2 = 1.0      # Threshold for plotting tributary network
SNAP_AREA_KM2 = 30.0       # Minimum upstream area for snapping to main channel

# D8 directional map (N, NE, E, SE, S, SW, W, NW)
DIRMAP = (64, 128, 1, 2, 4, 8, 16, 32)

# ESA WorldCover 2021 v200 classes: code -> (label, hex color)
WC_META = {
    10: ("Tree cover", "#006400"),
    20: ("Shrubland", "#ffbb22"),
    30: ("Grassland", "#ffff4c"),
    40: ("Cropland", "#f096ff"),
    50: ("Built-up", "#fa0000"),
    60: ("Bare / sparse veg.", "#b4b4b4"),
    70: ("Snow and ice", "#f0f0f0"),
    80: ("Permanent water", "#0064c8"),
    90: ("Herbaceous wetland", "#0096a0"),
    95: ("Mangroves", "#00cf75"),
    100: ("Moss and lichen", "#fae6a0"),
}

for p in (DEM_RAW, WC_RAW):
    if not p.exists():
        raise FileNotFoundError(f"Missing required input file: {p}")

# -----------------------------------------------------------------------------
# 2. Prepare DEM (explicit numeric nodata for safe pysheds processing)
# -----------------------------------------------------------------------------
print("1/6 Preparing DEM...")
with rasterio.open(DEM_RAW) as src:
    dem_meta = src.meta.copy()
    dem_arr = src.read(1).astype(np.float32)
    raw_nodata = src.nodata
    dem_crs = src.crs
    dem_transform = src.transform

if raw_nodata is not None and not np.isnan(raw_nodata):
    invalid_mask = (dem_arr == raw_nodata) | np.isnan(dem_arr)
else:
    invalid_mask = np.isnan(dem_arr)

CLEAN_NODATA = -9999.0
dem_arr[invalid_mask] = CLEAN_NODATA
valid_elev = dem_arr[~invalid_mask]

px_area_dem_km2 = abs(dem_transform.a * dem_transform.e) / 1e6
stream_px_thr = int(round(STREAM_AREA_KM2 / px_area_dem_km2))
snap_px_thr = int(round(SNAP_AREA_KM2 / px_area_dem_km2))

print(f"    DEM shape: {dem_arr.shape}, CRS: {dem_crs}")
print(f"    Pixel size: {abs(dem_transform.a):.1f} x {abs(dem_transform.e):.1f} m")
print(f"    Elevation range: {valid_elev.min():.1f} - {valid_elev.max():.1f} m")

dem_meta.update(dtype="float32", nodata=CLEAN_NODATA, compress="lzw")
with rasterio.open(DEM_PREP, "w", **dem_meta) as dst:
    dst.write(dem_arr, 1)

# -----------------------------------------------------------------------------
# 3. Hydrological conditioning and flow accumulation (pysheds)
# -----------------------------------------------------------------------------
print("2/6 Running hydro-conditioning (fill_pits -> fill_depressions -> resolve_flats)...")
grid = Grid.from_raster(str(DEM_PREP))
dem_r = grid.read_raster(str(DEM_PREP))

pit_filled = grid.fill_pits(dem_r)
flooded = grid.fill_depressions(pit_filled)
inflated = grid.resolve_flats(flooded)

print("3/6 Computing D8 flow direction and flow accumulation...")
fdir = grid.flowdir(inflated, dirmap=DIRMAP)
acc = grid.accumulation(fdir, dirmap=DIRMAP)
acc_arr = np.asarray(acc, dtype=np.float64)

# -----------------------------------------------------------------------------
# 4. Snap pour point and delineate catchment using exact pixel indices
# -----------------------------------------------------------------------------
print("4/6 Snapping outlet and delineating catchment...")
transformer = Transformer.from_crs("EPSG:4326", dem_crs, always_xy=True)
x_out, y_out = transformer.transform(OUTLET_LON, OUTLET_LAT)

x_snap, y_snap = grid.snap_to_mask(acc > snap_px_thr, (x_out, y_out))
r_snap, c_snap = rasterio.transform.rowcol(dem_transform, x_snap, y_snap)
r_snap = int(np.clip(r_snap, 0, dem_arr.shape[0] - 1))
c_snap = int(np.clip(c_snap, 0, dem_arr.shape[1] - 1))
x_snap, y_snap = rasterio.transform.xy(dem_transform, r_snap, c_snap, offset="center")
snap_dist_m = float(np.hypot(x_snap - x_out, y_snap - y_out))

catch = grid.catchment(
    x=c_snap,
    y=r_snap,
    fdir=fdir,
    dirmap=DIRMAP,
    xytype="index",
)
catch_arr = np.asarray(catch, dtype=bool)
catch_area_raster_km2 = float(catch_arr.sum()) * px_area_dem_km2
acc_area_km2 = float(acc_arr[r_snap, c_snap]) * px_area_dem_km2

# Sanity check against accumulated area
if catch_area_raster_km2 < 1.0 or abs(catch_area_raster_km2 - acc_area_km2) > max(1.0, 0.05 * acc_area_km2):
    raise RuntimeError(
        f"Delineation mismatch: raster={catch_area_raster_km2:.2f} km2 vs acc={acc_area_km2:.2f} km2"
    )

# Check whether catchment touches raster edge or GEE nodata margin
padded_inv = np.pad(invalid_mask, 1, mode="constant", constant_values=True)
touches_boundary = bool(
    np.any(
        catch_arr
        & (
            padded_inv[:-2, 1:-1]
            | padded_inv[2:, 1:-1]
            | padded_inv[1:-1, :-2]
            | padded_inv[1:-1, 2:]
        )
    )
)

elev_snap = float(dem_arr[r_snap, c_snap])

# Vectorize catchment mask -> keep largest contiguous polygon
mask_u8 = catch_arr.astype(np.uint8)
polys = [
    shape(geom)
    for geom, val in shapes(mask_u8, mask=mask_u8 == 1, transform=catch.affine)
    if val == 1
]
if not polys:
    raise RuntimeError("Delineation produced an empty catchment polygon.")
catchment_geom = max(polys, key=lambda p: p.area)
catch_area_poly_km2 = catchment_geom.area / 1e6

catch_elev = dem_arr[catch_arr & (~invalid_mask)]

# Save vectors
catchment_gdf = gpd.GeoDataFrame(
    {
        "name": ["qamashi_foothill_catchment"],
        "area_km2": [round(catch_area_poly_km2, 3)],
        "elev_min_m": [round(float(catch_elev.min()), 1)],
        "elev_mean_m": [round(float(catch_elev.mean()), 1)],
        "elev_max_m": [round(float(catch_elev.max()), 1)],
        "touches_border": [touches_boundary],
    },
    geometry=[catchment_geom],
    crs=dem_crs,
)
catchment_gdf.to_file(DATA_PROC / "catchment.gpkg", driver="GPKG")

outlet_gdf = gpd.GeoDataFrame(
    {
        "type": ["candidate", "snapped"],
        "lon_init": [OUTLET_LON, OUTLET_LON],
        "lat_init": [OUTLET_LAT, OUTLET_LAT],
        "snap_dist_m": [0.0, round(snap_dist_m, 1)],
        "elev_m": [np.nan, round(elev_snap, 1)],
        "area_km2": [REF_AREA_KM2, round(catch_area_poly_km2, 3)],
    },
    geometry=[Point(x_out, y_out), Point(x_snap, y_snap)],
    crs=dem_crs,
)
outlet_gdf.to_file(DATA_PROC / "outlet_snapped.gpkg", driver="GPKG")

# -----------------------------------------------------------------------------
# 5. Clip DEM and WorldCover to catchment + compute land-cover stats
# -----------------------------------------------------------------------------
print("5/6 Clipping DEM and ESA WorldCover 2021 to catchment...")
with rasterio.open(DEM_PREP) as src:
    dem_clip, dem_clip_tr = rio_mask(
        src, [catchment_geom.__geo_interface__], crop=True, filled=True, nodata=CLEAN_NODATA
    )
    dem_clip_meta = src.meta.copy()
dem_clip_meta.update(
    height=dem_clip.shape[1],
    width=dem_clip.shape[2],
    transform=dem_clip_tr,
    nodata=CLEAN_NODATA,
    compress="lzw",
)
with rasterio.open(DATA_PROC / "dem_catchment.tif", "w", **dem_clip_meta) as dst:
    dst.write(dem_clip)

with rasterio.open(WC_RAW) as src:
    if src.crs != dem_crs:
        raise ValueError(f"CRS mismatch: WorldCover {src.crs} vs DEM {dem_crs}")
    wc_clip, wc_clip_tr = rio_mask(
        src, [catchment_geom.__geo_interface__], crop=True, filled=True, nodata=0
    )
    wc_clip_meta = src.meta.copy()

wc_clip_meta.update(
    height=wc_clip.shape[1],
    width=wc_clip.shape[2],
    transform=wc_clip_tr,
    nodata=0,
    compress="lzw",
)
with rasterio.open(DATA_PROC / "worldcover_catchment.tif", "w", **wc_clip_meta) as dst:
    dst.write(wc_clip)

wc_data = wc_clip[0]
px_area_wc_km2 = abs(wc_clip_tr.a * wc_clip_tr.e) / 1e6
valid_wc = wc_data > 0
total_wc_px = int(valid_wc.sum())

rows_summary = []
for code in sorted(int(c) for c in np.unique(wc_data[valid_wc])):
    count = int(np.sum(wc_data == code))
    label = WC_META.get(code, (f"Class {code}", "#888888"))[0]
    area_km2 = count * px_area_wc_km2
    share_pct = (count / total_wc_px) * 100.0 if total_wc_px > 0 else 0.0
    rows_summary.append(
        {
            "class_code": code,
            "class_name": label,
            "pixel_count": count,
            "area_km2": round(area_km2, 3),
            "share_pct": round(share_pct, 2),
        }
    )

lc_df = pd.DataFrame(rows_summary).sort_values("share_pct", ascending=False)
lc_df.to_csv(DATA_PROC / "landcover_summary.csv", index=False)

cropland_row = lc_df[lc_df["class_code"] == 40]
cropland_pct = float(cropland_row["share_pct"].iloc[0]) if not cropland_row.empty else 0.0
cropland_km2 = float(cropland_row["area_km2"].iloc[0]) if not cropland_row.empty else 0.0

# -----------------------------------------------------------------------------
# 6. Diagnostic figure (clean layout, no overlapping colorbar)
# -----------------------------------------------------------------------------
print("6/6 Generating summary map...")
fig, (ax1, ax2) = plt.subplots(
    1, 2, figsize=(13.5, 6.2), dpi=180, sharex=True, sharey=True, constrained_layout=True
)

minx, miny, maxx, maxy = catchment_geom.bounds
pad_m = 1500.0

dem_extent = [
    dem_transform.c,
    dem_transform.c + dem_arr.shape[1] * dem_transform.a,
    dem_transform.f + dem_arr.shape[0] * dem_transform.e,
    dem_transform.f,
]
dem_for_hs = np.where(invalid_mask, valid_elev.min(), dem_arr)
ls = LightSource(azdeg=315, altdeg=45)
hs = ls.hillshade(dem_for_hs, vert_exag=1.5, dx=abs(dem_transform.a), dy=abs(dem_transform.e))
dem_masked = np.ma.masked_where(invalid_mask, dem_arr)

ax1.imshow(hs, cmap="gray", extent=dem_extent, origin="upper", alpha=0.55)
im1 = ax1.imshow(
    dem_masked,
    cmap="terrain",
    extent=dem_extent,
    origin="upper",
    alpha=0.65,
    vmin=float(np.percentile(catch_elev, 2)),
    vmax=float(np.percentile(catch_elev, 98)),
)
streams_mask = np.ma.masked_where(acc_arr <= stream_px_thr, np.ones_like(dem_arr))
ax1.imshow(
    streams_mask,
    cmap=ListedColormap(["#08519c"]),
    extent=dem_extent,
    origin="upper",
    interpolation="none",
)
catchment_gdf.boundary.plot(ax=ax1, color="#d73027", linewidth=2.0, label="Catchment boundary")
ax1.scatter([x_out], [y_out], c="white", edgecolor="black", s=55, zorder=5, label="Candidate outlet")
ax1.scatter([x_snap], [y_snap], c="#ff0000", edgecolor="white", s=75, marker="^", zorder=6, label="Snapped outlet")
ax1.set_xlim(minx - pad_m, maxx + pad_m)
ax1.set_ylim(miny - pad_m, maxy + pad_m)
ax1.set_title(
    f"Delineated Catchment ({catch_area_poly_km2:.1f} km²)\n"
    f"Copernicus DEM GLO-30 & Streams (> {STREAM_AREA_KM2:.0f} km²)",
    fontsize=10.5,
)
ax1.set_xlabel("Easting (m, UTM 42N)", fontsize=9)
ax1.set_ylabel("Northing (m, UTM 42N)", fontsize=9)
ax1.ticklabel_format(style="plain", useOffset=False)
ax1.tick_params(axis="x", labelrotation=20, labelsize=8)
ax1.tick_params(axis="y", labelsize=8)
ax1.legend(loc="lower left", fontsize=8, framealpha=0.92)
cbar = fig.colorbar(im1, ax=ax1, fraction=0.046, pad=0.03)
cbar.set_label("Elevation (m)", fontsize=8.5)

# Right panel: WorldCover 2021 inside catchment
wc_extent = [
    wc_clip_tr.c,
    wc_clip_tr.c + wc_data.shape[1] * wc_clip_tr.a,
    wc_clip_tr.f + wc_data.shape[0] * wc_clip_tr.e,
    wc_clip_tr.f,
]
present_codes = sorted(int(c) for c in np.unique(wc_data[valid_wc]) if int(c) in WC_META)
cmap_wc = ListedColormap([WC_META[c][1] for c in present_codes])
norm_wc = BoundaryNorm([i - 0.5 for i in range(len(present_codes) + 1)], cmap_wc.N)
idx_map = np.full(wc_data.shape, -1, dtype=np.int16)
for i, code in enumerate(present_codes):
    idx_map[wc_data == code] = i
idx_masked = np.ma.masked_where(idx_map < 0, idx_map)

ax2.imshow(idx_masked, cmap=cmap_wc, norm=norm_wc, extent=wc_extent, origin="upper", interpolation="none")
catchment_gdf.boundary.plot(ax=ax2, color="#222222", linewidth=1.8)
ax2.scatter([x_snap], [y_snap], c="#ff0000", edgecolor="white", s=75, marker="^", zorder=6)
ax2.set_title(
    f"ESA WorldCover 2021 (10 m)\n"
    f"Cropland (class 40): {cropland_km2:.1f} km² ({cropland_pct:.1f}%)",
    fontsize=10.5,
)
ax2.set_xlabel("Easting (m, UTM 42N)", fontsize=9)
ax2.ticklabel_format(style="plain", useOffset=False)
ax2.tick_params(axis="x", labelrotation=20, labelsize=8)
ax2.tick_params(axis="y", labelleft=False)

legend_handles = []
for code in present_codes:
    name, color = WC_META[code]
    pct_val = float(lc_df.loc[lc_df["class_code"] == code, "share_pct"].iloc[0])
    legend_handles.append(Patch(facecolor=color, edgecolor="gray", label=f"{code} {name} ({pct_val:.1f}%)"))
ax2.legend(handles=legend_handles, loc="lower left", fontsize=7.8, framealpha=0.92)

fig_path = FIGURES / "01_catchment_delineation.png"
fig.savefig(fig_path, bbox_inches="tight")
plt.close(fig)

# -----------------------------------------------------------------------------
# Print summary report
# -----------------------------------------------------------------------------
print("\n" + "=" * 60)
print("STEP 1.5 SUMMARY — FINAL QAMASHI CATCHMENT")
print("=" * 60)
print(f"Snap distance to main channel : {snap_dist_m:.1f} m")
print(f"Outlet elevation (DEM GLO-30) : {elev_snap:.1f} m")
print(f"Catchment area (raster)       : {catch_area_raster_km2:.2f} km2")
print(f"Catchment area (polygon)      : {catch_area_poly_km2:.2f} km2")
print(f"Screening reference area      : {REF_AREA_KM2:.2f} km2")
print(f"Touches DEM edge / nodata?    : {'YES (WARNING!)' if touches_boundary else 'NO (OK)'}")
print(f"Elevation (min / mean / max)  : {catch_elev.min():.1f} / {catch_elev.mean():.1f} / {catch_elev.max():.1f} m")
print("-" * 60)
print("Land cover inside catchment (ESA WorldCover 2021):")
print(lc_df.to_string(index=False))
print("-" * 60)
print(f"Cropland (class 40)           : {cropland_km2:.2f} km2 ({cropland_pct:.1f}%)")
print(f"Saved map                     : {fig_path}")
print("=" * 60)