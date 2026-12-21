"""
Step 1.5b (v2): Automated screening for non-overlapping, unclipped foothill
catchments with mixed cropland share using exact index-based delineation.

Inputs:
  - data/processed/dem_prepared.tif
  - data/raw/qamashi_worldcover_2021.tif

Outputs:
  - data/processed/candidate_outlets.csv
  - figures/01b_candidate_outlets.png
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
from rasterio.warp import reproject, Resampling
from shapely.geometry import shape
from pyproj import Transformer
from pysheds.grid import Grid
import matplotlib.pyplot as plt
from matplotlib.colors import LightSource, ListedColormap
from matplotlib.patches import Patch

# -----------------------------------------------------------------------------
# 1. Paths and screening criteria
# -----------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = ROOT / "data" / "raw"
DATA_PROC = ROOT / "data" / "processed"
FIGURES = ROOT / "figures"

DEM_PREP = DATA_PROC / "dem_prepared.tif"
WC_RAW = DATA_RAW / "qamashi_worldcover_2021.tif"

DIRMAP = (64, 128, 1, 2, 4, 8, 16, 32)
MAX_CANDIDATES = 5
MIN_OUTLET_DIST_M = 3500.0
EDGE_BUFFER_PX = 20          # ~600 m safety margin from raster border / nodata
MAX_OVERLAP_MIN_RATIO = 0.05 # Reject nested or overlapping basins (>5% of smaller one)
MAX_CATCHMENT_CALLS = 150

for p in (DEM_PREP, WC_RAW):
    if not p.exists():
        raise FileNotFoundError(f"Missing required file: {p}")

# -----------------------------------------------------------------------------
# 2. Load DEM and resample ESA WorldCover fractions to 30 m grid
# -----------------------------------------------------------------------------
print("1/4 Loading DEM and resampling ESA WorldCover fractions to 30 m...")
with rasterio.open(DEM_PREP) as src:
    dem_arr = src.read(1).astype(np.float32)
    dem_nodata = src.nodata
    dem_crs = src.crs
    dem_tr = src.transform

if dem_nodata is not None and not np.isnan(dem_nodata):
    invalid_mask = (dem_arr == dem_nodata) | np.isnan(dem_arr)
else:
    invalid_mask = np.isnan(dem_arr)
valid_mask = ~invalid_mask
px_area_km2 = abs(dem_tr.a * dem_tr.e) / 1e6

with rasterio.open(WC_RAW) as src:
    wc_data = src.read(1)
    wc_tr = src.transform
    wc_crs = src.crs

crop_frac = np.zeros(dem_arr.shape, dtype=np.float32)
built_frac = np.zeros(dem_arr.shape, dtype=np.float32)

reproject(
    source=(wc_data == 40).astype(np.float32),
    destination=crop_frac,
    src_transform=wc_tr,
    src_crs=wc_crs,
    dst_transform=dem_tr,
    dst_crs=dem_crs,
    resampling=Resampling.average,
)
reproject(
    source=(wc_data == 50).astype(np.float32),
    destination=built_frac,
    src_transform=wc_tr,
    src_crs=wc_crs,
    dst_transform=dem_tr,
    dst_crs=dem_crs,
    resampling=Resampling.average,
)

# Pure-NumPy integral image to flag valid pixels within EDGE_BUFFER_PX of border/nodata
def near_invalid_buffer(v_mask: np.ndarray, half_w: int) -> np.ndarray:
    inv = (~v_mask).astype(np.int32)
    p = np.pad(inv, half_w, mode="constant", constant_values=1)
    cs = np.pad(p, ((1, 0), (1, 0)), mode="constant", constant_values=0).cumsum(0).cumsum(1)
    k = 2 * half_w + 1
    win_sum = cs[k:, k:] - cs[:-k, k:] - cs[k:, :-k] + cs[:-k, :-k]
    return win_sum > 0

buffer_mask = (valid_mask & near_invalid_buffer(valid_mask, EDGE_BUFFER_PX)).astype(np.float64)
elev_zeroed = np.where(valid_mask, dem_arr, 0.0).astype(np.float64)

# -----------------------------------------------------------------------------
# 3. Hydro-conditioning and weighted flow accumulation
# -----------------------------------------------------------------------------
print("2/4 Computing flow direction and weighted accumulations...")
grid = Grid.from_raster(str(DEM_PREP))
dem_r = grid.read_raster(str(DEM_PREP))

pit_filled = grid.fill_pits(dem_r)
flooded = grid.fill_depressions(pit_filled)
inflated = grid.resolve_flats(flooded)
fdir = grid.flowdir(inflated, dirmap=DIRMAP)

def as_raster(arr, template):
    return type(template)(
        np.ascontiguousarray(arr, dtype=np.float64),
        viewfinder=template.viewfinder,
    )

acc = np.asarray(grid.accumulation(fdir, dirmap=DIRMAP), dtype=np.float64)
crop_acc = np.asarray(
    grid.accumulation(fdir, weights=as_raster(crop_frac, fdir), dirmap=DIRMAP),
    dtype=np.float64,
)
built_acc = np.asarray(
    grid.accumulation(fdir, weights=as_raster(built_frac, fdir), dirmap=DIRMAP),
    dtype=np.float64,
)
elev_acc = np.asarray(
    grid.accumulation(fdir, weights=as_raster(elev_zeroed, fdir), dirmap=DIRMAP),
    dtype=np.float64,
)
buffer_acc = np.asarray(
    grid.accumulation(fdir, weights=as_raster(buffer_mask, fdir), dirmap=DIRMAP),
    dtype=np.float64,
)

area_km2 = acc * px_area_km2
safe_acc = np.maximum(acc, 1.0)
crop_pct = np.where(acc > 0, 100.0 * crop_acc / safe_acc, 0.0)
built_pct = np.where(acc > 0, 100.0 * built_acc / safe_acc, 0.0)
mean_elev = np.where(acc > 0, elev_acc / safe_acc, np.nan)
relief_m = mean_elev - dem_arr

# -----------------------------------------------------------------------------
# 4. Screen and verify non-overlapping, unclipped foothill catchments
# -----------------------------------------------------------------------------
print("3/4 Screening interior non-overlapping candidate outlets...")
to_wgs84 = Transformer.from_crs(dem_crs, "EPSG:4326", always_xy=True)

def run_screening(min_area, max_area, min_crop, max_crop, min_relief, max_built, label):
    cand_mask = (
        valid_mask
        & (buffer_acc == 0)
        & (area_km2 >= min_area)
        & (area_km2 <= max_area)
        & (built_pct <= max_built)
        & (relief_m >= min_relief)
        & (crop_pct >= min_crop)
        & (crop_pct <= max_crop)
    )
    cand_r, cand_c = np.where(cand_mask)
    if len(cand_r) == 0:
        return [], [], [], [], 0, label

    # Score peaks for mixed cropland (~45%), 40-160 km2 area, and clear foothill relief
    c_val = crop_pct[cand_r, cand_c]
    r_val = relief_m[cand_r, cand_c]
    a_val = area_km2[cand_r, cand_c]

    crop_score = np.exp(-0.5 * ((c_val - 45.0) / 22.0) ** 2)
    relief_score = np.clip((r_val - 50.0) / 250.0, 0.0, 1.0)
    area_score = np.where((a_val >= 40.0) & (a_val <= 160.0), 1.0, 0.6)
    scores = 0.55 * crop_score + 0.25 * relief_score + 0.20 * area_score

    order = np.argsort(scores)[::-1]
    used_mask = np.zeros(dem_arr.shape, dtype=bool)
    selected_masks = []
    records, polys_out, xy_out = [], [], []
    calls = 0
    skipped_mismatch = 0

    for idx in order:
        if len(records) >= MAX_CANDIDATES or calls >= MAX_CATCHMENT_CALLS:
            break
        r = int(cand_r[idx])
        c = int(cand_c[idx])
        if used_mask[r, c]:
            continue

        x_out, y_out = rasterio.transform.xy(dem_tr, r, c, offset="center")
        if any(np.hypot(x_out - sx, y_out - sy) < MIN_OUTLET_DIST_M for sx, sy in xy_out):
            continue

        calls += 1
        # Use exact pixel indices (x=col, y=row) to avoid rounding off the channel
        catch = grid.catchment(x=c, y=r, fdir=fdir, dirmap=DIRMAP, xytype="index")
        catch_arr = np.asarray(catch, dtype=bool)
        n_px = int(catch_arr.sum())
        ex_area_km2 = n_px * px_area_km2
        exp_area_km2 = float(area_km2[r, c])

        # Verify delineated catchment actually matches expected upstream area
        if (
            ex_area_km2 < min_area
            or ex_area_km2 > max_area
            or abs(ex_area_km2 - exp_area_km2) > max(2.0, 0.10 * exp_area_km2)
        ):
            skipped_mismatch += 1
            continue

        # Reject any pixel touching the 600 m border buffer
        if np.any(catch_arr & (buffer_mask > 0)):
            continue

        # Reject nesting/overlap relative to the SMALLER catchment
        overlaps = False
        for prev_mask, prev_px in selected_masks:
            ov = int(np.sum(catch_arr & prev_mask))
            if ov > MAX_OVERLAP_MIN_RATIO * min(n_px, prev_px):
                overlaps = True
                break
        if overlaps:
            continue

        ex_crop_km2 = float(crop_frac[catch_arr].sum()) * px_area_km2
        ex_crop_pct = (ex_crop_km2 / ex_area_km2) * 100.0
        ex_built_pct = float(built_frac[catch_arr].mean()) * 100.0
        ex_elev_mean = float(dem_arr[catch_arr].mean())
        ex_elev_max = float(dem_arr[catch_arr].max())
        ex_elev_out = float(dem_arr[r, c])
        ex_relief = ex_elev_mean - ex_elev_out

        if ex_crop_pct < min_crop or ex_crop_pct > max_crop or ex_relief < min_relief:
            continue

        mask_u8 = catch_arr.astype(np.uint8)
        polys = [
            shape(geom)
            for geom, val in shapes(mask_u8, mask=mask_u8 == 1, transform=catch.affine)
            if val == 1
        ]
        if not polys:
            continue
        poly = max(polys, key=lambda p: p.area)

        lon, lat = to_wgs84.transform(x_out, y_out)
        rank = len(records) + 1
        records.append(
            {
                "rank": rank,
                "lon": round(lon, 5),
                "lat": round(lat, 5),
                "outlet_elev_m": round(ex_elev_out, 1),
                "mean_elev_m": round(ex_elev_mean, 1),
                "max_elev_m": round(ex_elev_max, 1),
                "relief_m": round(ex_relief, 1),
                "area_km2": round(ex_area_km2, 2),
                "cropland_km2": round(ex_crop_km2, 2),
                "cropland_pct": round(ex_crop_pct, 1),
                "builtup_pct": round(ex_built_pct, 1),
            }
        )
        polys_out.append(poly)
        xy_out.append((x_out, y_out))
        selected_masks.append((catch_arr, n_px))
        used_mask |= catch_arr

    return records, polys_out, xy_out, selected_masks, skipped_mismatch, label

(
    selected_records,
    selected_polys,
    selected_xy,
    _,
    skipped_cnt,
    filter_note,
) = run_screening(
    min_area=25.0,
    max_area=220.0,
    min_crop=15.0,
    max_crop=75.0,
    min_relief=75.0,
    max_built=10.0,
    label="primary (25-220 km2, crop 15-75%, relief >= 75 m, 600 m edge buffer)",
)

if len(selected_records) < 3:
    print("    Fewer than 3 strict matches; retrying with relaxed thresholds...")
    (
        selected_records,
        selected_polys,
        selected_xy,
        _,
        skipped_cnt,
        filter_note,
    ) = run_screening(
        min_area=20.0,
        max_area=250.0,
        min_crop=10.0,
        max_crop=85.0,
        min_relief=45.0,
        max_built=12.0,
        label="relaxed (20-250 km2, crop 10-85%, relief >= 45 m, 600 m edge buffer)",
    )

if not selected_records:
    raise RuntimeError(
        f"No valid catchments found (skipped due to area mismatch: {skipped_cnt})."
    )

df = pd.DataFrame(selected_records)
csv_path = DATA_PROC / "candidate_outlets.csv"
df.to_csv(csv_path, index=False)

# -----------------------------------------------------------------------------
# 5. Plot overview map (clean numbered markers, details in legend)
# -----------------------------------------------------------------------------
print("4/4 Rendering candidate catchments map...")
fig, ax = plt.subplots(figsize=(12, 8.5), dpi=180)

dem_extent = [
    dem_tr.c,
    dem_tr.c + dem_arr.shape[1] * dem_tr.a,
    dem_tr.f + dem_arr.shape[0] * dem_tr.e,
    dem_tr.f,
]
valid_elev = dem_arr[valid_mask]
dem_for_hs = np.where(invalid_mask, valid_elev.min(), dem_arr)
ls = LightSource(azdeg=315, altdeg=45)
hs = ls.hillshade(dem_for_hs, vert_exag=1.5, dx=abs(dem_tr.a), dy=abs(dem_tr.e))
dem_masked = np.ma.masked_where(invalid_mask, dem_arr)

ax.imshow(hs, cmap="gray", extent=dem_extent, origin="upper", alpha=0.55)
im = ax.imshow(
    dem_masked,
    cmap="terrain",
    extent=dem_extent,
    origin="upper",
    alpha=0.55,
    vmin=float(np.percentile(valid_elev, 2)),
    vmax=float(np.percentile(valid_elev, 98)),
)

crop_vis = np.ma.masked_where(crop_frac < 0.25, np.ones_like(crop_frac))
ax.imshow(
    crop_vis,
    cmap=ListedColormap(["#f096ff"]),
    extent=dem_extent,
    origin="upper",
    alpha=0.55,
    interpolation="none",
)

streams = np.ma.masked_where(area_km2 <= 2.0, np.ones_like(area_km2))
ax.imshow(
    streams,
    cmap=ListedColormap(["#08519c"]),
    extent=dem_extent,
    origin="upper",
    alpha=0.50,
    interpolation="none",
)

palette = ["#e41a1c", "#00b4d8", "#2ca02c", "#ff7f00", "#ffd700"]
legend_handles = [
    Patch(facecolor="#f096ff", edgecolor="none", alpha=0.7, label="Cropland (class 40)")
]

for i, (rec, poly, (sx, sy)) in enumerate(zip(selected_records, selected_polys, selected_xy)):
    col = palette[i % len(palette)]
    gpd.GeoSeries([poly], crs=dem_crs).boundary.plot(ax=ax, color=col, linewidth=2.3, zorder=5)
    ax.scatter([sx], [sy], c=col, edgecolor="black", s=110, marker="^", zorder=7)
    ax.annotate(
        f"#{rec['rank']}",
        xy=(sx, sy),
        xytext=(0, 10),
        textcoords="offset points",
        ha="center",
        fontsize=9,
        fontweight="bold",
        color="black",
        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=col, lw=1.5, alpha=0.95),
        zorder=8,
    )
    legend_handles.append(
        Patch(
            facecolor="none",
            edgecolor=col,
            linewidth=2.2,
            label=(
                f"#{rec['rank']}: {rec['area_km2']:.1f} km², "
                f"crop {rec['cropland_pct']:.1f}%, relief {rec['relief_m']:.0f} m"
            ),
        )
    )

ax.set_title(
    "Verified Interior Foothill Catchments (Qamashi AOI)\n"
    f"Filter: {filter_note}",
    fontsize=11,
)
ax.set_xlabel("Easting (m, UTM 42N)")
ax.set_ylabel("Northing (m, UTM 42N)")
ax.ticklabel_format(style="plain", useOffset=False)
ax.tick_params(axis="x", labelrotation=15, labelsize=8.5)
ax.tick_params(axis="y", labelsize=8.5)
ax.legend(handles=legend_handles, loc="lower right", fontsize=8.2, framealpha=0.94)

cbar = fig.colorbar(im, ax=ax, fraction=0.032, pad=0.02)
cbar.set_label("Elevation (m)", fontsize=9)

fig_path = FIGURES / "01b_candidate_outlets.png"
fig.savefig(fig_path, bbox_inches="tight")
plt.close(fig)

print("\n" + "=" * 78)
print(f"CANDIDATE OUTLETS (v2) — {filter_note}")
if skipped_cnt:
    print(f"(Skipped {skipped_cnt} pixel(s) due to catchment area mismatch)")
print("=" * 78)
print(df.to_string(index=False))
print("-" * 78)
print(f"Saved table : {csv_path}")
print(f"Saved map   : {fig_path}")
print("=" * 78)