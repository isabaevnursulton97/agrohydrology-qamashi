"""
Step 2.1: Export a simplified WGS84 catchment polygon snippet for Google Earth Engine
(avoids manual shapefile asset uploads while preserving exact catchment bounds).

Input:
  - data/processed/catchment.gpkg (EPSG:32642)

Outputs:
  - data/processed/catchment_wgs84.geojson
  - data/processed/catchment_gee_snippet.txt
"""

from pathlib import Path
import json
import geopandas as gpd

ROOT = Path(__file__).resolve().parent.parent
DATA_PROC = ROOT / "data" / "processed"
CATCH_PATH = DATA_PROC / "catchment.gpkg"

if not CATCH_PATH.exists():
    raise FileNotFoundError(f"Missing catchment file: {CATCH_PATH}")

# Load in projected CRS (UTM 42N, meters) and simplify with 80 m tolerance
gdf_utm = gpd.read_file(CATCH_PATH)
geom_utm = gdf_utm.geometry.iloc[0]
if geom_utm.geom_type == "MultiPolygon":
    geom_utm = max(geom_utm.geoms, key=lambda p: p.area)

orig_area_km2 = geom_utm.area / 1e6
geom_simp_utm = geom_utm.simplify(80.0, preserve_topology=True)
if geom_simp_utm.geom_type == "MultiPolygon":
    geom_simp_utm = max(geom_simp_utm.geoms, key=lambda p: p.area)
simp_area_km2 = geom_simp_utm.area / 1e6
area_diff_pct = ((simp_area_km2 - orig_area_km2) / orig_area_km2) * 100.0

# Reproject simplified polygon to WGS84 for GEE and QGIS/GitHub
gdf_wgs84 = gpd.GeoDataFrame(
    gdf_utm.drop(columns=["geometry"]).copy(),
    geometry=[geom_simp_utm],
    crs=gdf_utm.crs,
).to_crs("EPSG:4326")

geojson_path = DATA_PROC / "catchment_wgs84.geojson"
gdf_wgs84.to_file(geojson_path, driver="GeoJSON")

poly_wgs84 = gdf_wgs84.geometry.iloc[0]
coords = [[round(x, 5), round(y, 5)] for x, y in poly_wgs84.exterior.coords]
minx, miny, maxx, maxy = poly_wgs84.bounds
pad = 0.015
bbox = [round(minx - pad, 4), round(miny - pad, 4), round(maxx + pad, 4), round(maxy + pad, 4)]

snippet = (
    f"var catchment = ee.Geometry.Polygon({json.dumps(coords)});\n"
    f"var bbox = ee.Geometry.Rectangle({json.dumps(bbox)});\n"
)

snippet_path = DATA_PROC / "catchment_gee_snippet.txt"
snippet_path.write_text(snippet, encoding="utf-8")

print("=" * 60)
print("STEP 2.1 SUMMARY — GEE POLYGON SNIPPET")
print("=" * 60)
print(f"Original area (UTM 42N)   : {orig_area_km2:.3f} km2")
print(f"Simplified area (80 m)    : {simp_area_km2:.3f} km2 ({area_diff_pct:+.2f}%)")
print(f"Exterior vertices         : {len(coords)}")
print(f"Padded WGS84 bbox         : {bbox}")
print(f"Saved GeoJSON             : {geojson_path}")
print(f"Saved GEE snippet         : {snippet_path}")
print("-" * 60)
print("COPY BELOW INTO GEE (Step 2.2):")
print(snippet.strip())
print("=" * 60)