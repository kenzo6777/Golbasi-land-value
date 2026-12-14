"""
CME434 Final Project – Step 3b: remote-sensing features from Google Earth Engine
-------------------------------------------------------------------------------
Input : outputs/value_points.gpkg
Output: data/gee_features.csv   (one row per point)

Features (30 m):
  elevation_m      SRTM DEM
  slope_deg        from SRTM
  ndvi             Sentinel-2 median Jun–Nov 2026 (vegetation)
  ndbi             Sentinel-2 median Jun–Nov 2026 (built-up index)
  built_share_500m share of ESA WorldCover "built-up" pixels within 500 m
  crop_share_500m  share of ESA WorldCover "cropland" pixels within 500 m
  night_light      VIIRS night-time lights (median 2024–2026)

First time only: a browser window opens to log in to Google Earth Engine.
Run from the CME34 folder:
    python NOTEBOOK/03_gee_features.py
"""
from pathlib import Path

import ee
import geopandas as gpd
import pandas as pd

PROJECT = "fati-515301"                 # your GEE cloud project
S2_START, S2_END = "2026-06-01", "2026-11-30"

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
DATA = ROOT / "data"

# ----------------------------------------------------------------- login
try:
    ee.Initialize(project=PROJECT)
except Exception:
    ee.Authenticate()
    ee.Initialize(project=PROJECT)
print("Earth Engine OK")

# ----------------------------------------------------------------- points
pts = gpd.read_file(OUT / "value_points.gpkg", layer="value_points")
fc = ee.FeatureCollection([
    ee.Feature(ee.Geometry.Point([float(r.longitude), float(r.latitude)]), {"point_id": int(r.point_id)})
    for r in pts.itertuples()
])
aoi = fc.geometry().bounds().buffer(5000)

# ----------------------------------------------------------------- layers
def mask_s2(img):
    scl = img.select("SCL")                       # remove clouds, shadows, snow
    ok = scl.neq(3).And(scl.neq(8)).And(scl.neq(9)).And(scl.neq(10)).And(scl.neq(11))
    return img.updateMask(ok)

s2_col = (ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
          .filterBounds(aoi).filterDate(S2_START, S2_END)
          .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 30))
          .map(mask_s2))
print(f"Sentinel-2 images used: {s2_col.size().getInfo()}  ({S2_START} to {S2_END})")
s2 = s2_col.median()
ndvi = s2.normalizedDifference(["B8", "B4"]).rename("ndvi")
ndbi = s2.normalizedDifference(["B11", "B8"]).rename("ndbi")

dem = ee.Image("USGS/SRTMGL1_003").select("elevation").rename("elevation_m")
slope = ee.Terrain.slope(dem).rename("slope_deg")

wc = ee.ImageCollection("ESA/WorldCover/v200").first().select("Map")
kernel = ee.Kernel.circle(500, "meters")
built500 = wc.eq(50).reduceNeighborhood(ee.Reducer.mean(), kernel).rename("built_share_500m")
crop500 = wc.eq(40).reduceNeighborhood(ee.Reducer.mean(), kernel).rename("crop_share_500m")

viirs = (ee.ImageCollection("NOAA/VIIRS/DNB/MONTHLY_V1/VCMSLCFG")
         .filterDate("2024-01-01", "2026-12-01").select("avg_rad").median().rename("night_light"))

stack = ee.Image.cat([dem, slope, ndvi, ndbi, built500, crop500, viirs])

# ----------------------------------------------------------------- sample
res = stack.reduceRegions(collection=fc, reducer=ee.Reducer.first(), scale=30).getInfo()
rows = [f["properties"] for f in res["features"]]
feat = pd.DataFrame(rows)
cols = ["point_id", "elevation_m", "slope_deg", "ndvi", "ndbi", "built_share_500m", "crop_share_500m", "night_light"]
for c in cols:
    if c not in feat.columns:
        feat[c] = float("nan")
feat = feat[cols].sort_values("point_id")
feat[cols[1:]] = feat[cols[1:]].astype(float).round(4)
feat.to_csv(DATA / "gee_features.csv", index=False)

print("\n===== GEE FEATURES =====")
print(feat.drop(columns="point_id").describe().round(3).T[["mean", "min", "max"]].to_string())
print(f"\nMissing values: {int(feat.isna().sum().sum())}")
print(f"Saved: {DATA / 'gee_features.csv'}")
