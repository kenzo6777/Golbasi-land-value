"""
CME434 Final Project – Step 6: 30 m land-value map of Gölbaşı
------------------------------------------------------------
Inputs : models/best_model.joblib, models/model_info.json   (05_models.py)
         outputs/regression_dataset.csv                     (04_dataset_moran.py)
         data/osm_layers.gpkg                               (02_osm_features.py)
         Google Earth Engine (same satellite layers as 03_gee_features.py)
Outputs: outputs/value_map_30m.tif        predicted TL/m² for every 30 m cell (EPSG:32636)
         outputs/price_index_30m.tif      same map as an index: district median = 100
         outputs/fig_value_map.png        map for the report
         outputs/fig_price_index_map.png
         outputs/golbasi_boundary.geojson district boundary (FAO GAUL)
         models/reference_profiles.json   "typical parcel" for each zoning type (used by the app)
         app_data/grid_90m.csv.gz         spatial features on a 90 m grid – the app uses this,
                                          so the app never needs GEE or the internet

How the map is made: every 30 m cell gets the same 29 features as the listings
(OSM distances, satellite values). The listing-specific features (area, zoning, KAKS …) are set to a
"typical parcel": 1,000 m², zoning Tarla, other attributes = most common value for Tarla listings.
The app lets the user change these (scenarios).

Run from the CME34 folder (needs internet for GEE, about 2–5 minutes):
    python NOTEBOOK/06_value_map.py
"""
from pathlib import Path
import io
import json
import os
import time
import warnings
import zipfile

import numpy as np
import pandas as pd
import geopandas as gpd
import joblib
import rasterio
from rasterio.features import rasterize, geometry_mask
from rasterio.transform import from_origin
from rasterio.warp import reproject, Resampling
from scipy.ndimage import distance_transform_edt
from scipy.signal import fftconvolve
from shapely.geometry import Point, shape
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
OUT, DATA, MODELS, APP = ROOT / "outputs", ROOT / "data", ROOT / "models", ROOT / "app_data"
APP.mkdir(exist_ok=True)
UTM, RES = 32636, 30
PROJECT = "fati-515301"
S2_START, S2_END = "2026-06-01", "2026-11-30"
TEST = os.environ.get("CME434_TEST") == "1"          # only for testing without GEE
REF_AREA_M2 = 1000
CENTRES = {"dist_golbasi_centre_m": (32.8065, 39.7920), "dist_ankara_centre_m": (32.8541, 39.9208)}
t0 = time.time()

info = json.loads((MODELS / "model_info.json").read_text(encoding="utf-8"))
model = joblib.load(MODELS / "best_model.joblib")
FEATURES = info["features"]
data = pd.read_csv(OUT / "regression_dataset.csv")
train = data[data.model_use == 1]
print(f"Model: {info['best_model']}  ({len(FEATURES)} features)")

# ----------------------------------------------------------------- 1. district boundary
if not TEST:
    import ee
    try:
        ee.Initialize(project=PROJECT)
    except Exception:
        ee.Authenticate()
        ee.Initialize(project=PROJECT)
    point = ee.Geometry.Point(32.80, 39.78)
    district_geom = None
    for asset in ["FAO/GAUL/2025/level2", "FAO/GAUL/2015/level2"]:      # newest boundary first
        try:
            fc = ee.FeatureCollection(asset).filterBounds(point)
            district_geom = shape(fc.first().geometry().getInfo())
            print(f"District boundary: {asset}")
            break
        except Exception as e:
            print(f"  ({asset} not available: {str(e)[:80]})")
    district = gpd.GeoDataFrame(geometry=[district_geom], crs=4326)
else:
    pts = gpd.GeoSeries(gpd.points_from_xy(data.longitude, data.latitude), crs=4326)
    district = gpd.GeoDataFrame(geometry=[pts.union_all().convex_hull.buffer(0.03)], crs=4326)
# listings outside the official boundary (old/coarse boundaries) -> extend the mapped area to cover them
pts_ll = gpd.GeoSeries(gpd.points_from_xy(data.longitude, data.latitude), crs=4326)
outside = ~pts_ll.within(district.geometry.iloc[0])
print(f"Listings inside the district boundary: {(~outside).sum()} of {len(pts_ll)}")
if outside.any():
    extra = pts_ll[outside].to_crs(UTM).buffer(2000).union_all()        # 2 km around each listing outside
    area = district.to_crs(UTM).geometry.iloc[0].union(extra)
    district = gpd.GeoDataFrame(geometry=[area], crs=UTM).to_crs(4326)
    print(f"  -> mapped area = district boundary + 2 km around the {outside.sum()} listings outside it")
district.to_file(OUT / "golbasi_boundary.geojson", driver="GeoJSON")
dist_utm = district.to_crs(UTM).geometry.iloc[0]
print(f"District area: {dist_utm.area / 1e6:,.0f} km²")

# ----------------------------------------------------------------- 2. 30 m grid
minx, miny, maxx, maxy = dist_utm.bounds
x0, y1 = np.floor(minx / RES) * RES, np.ceil(maxy / RES) * RES
W, H = int(np.ceil((maxx - x0) / RES)), int(np.ceil((y1 - miny) / RES))
transform = from_origin(x0, y1, RES, RES)
inside = ~geometry_mask([dist_utm], out_shape=(H, W), transform=transform)
xs = x0 + (np.arange(W) + 0.5) * RES
ys = y1 - (np.arange(H) + 0.5) * RES
XX, YY = np.meshgrid(xs, ys)
print(f"Grid: {W} × {H} cells of {RES} m  ({inside.sum():,} cells inside the district)")
feat = {}

# ----------------------------------------------------------------- 3. OSM distance layers
layers_path = DATA / "osm_layers.gpkg"


def read_layer(name):
    try:
        return gpd.read_file(layers_path, layer=name).to_crs(UTM)
    except Exception:
        return gpd.GeoDataFrame(geometry=[], crs=UTM)


def distance_raster(g):
    """Distance (m) from every cell to the nearest feature, via a distance transform."""
    if len(g) == 0:
        return np.full((H, W), np.nan, np.float32)
    shapes = [(geom.buffer(RES / 2) if geom.geom_type.startswith("Point") else geom, 1) for geom in g.geometry]
    hit = rasterize(shapes, out_shape=(H, W), transform=transform, fill=0, all_touched=True, dtype="uint8")
    if hit.sum() == 0:      # nothing inside the grid -> measure to the nearest feature directly (rare)
        tree = g.geometry.union_all()
        return np.full((H, W), dist_utm.centroid.distance(tree), np.float32)
    return (distance_transform_edt(hit == 0) * RES).astype(np.float32)


OSM_LAYERS = {"dist_motorway_m": "motorway", "dist_main_road_m": "main_road", "dist_lake_m": "water",
              "dist_school_m": "school", "dist_health_m": "health", "dist_shop_m": "shop",
              "dist_industry_m": "industry"}
loaded = {}
for col, layer in OSM_LAYERS.items():
    loaded[layer] = read_layer(layer)
    if col in FEATURES:
        feat[col] = distance_raster(loaded[layer])
for col, (lon, lat) in CENTRES.items():
    c = gpd.GeoSeries([Point(lon, lat)], crs=4326).to_crs(UTM).iloc[0]
    feat[col] = np.hypot(XX - c.x, YY - c.y).astype(np.float32)

if "n_services_2km" in FEATURES:
    svc = pd.concat([loaded["school"], loaded["shop"], loaded["health"]])
    counts = np.zeros((H, W), np.float32)
    if len(svc):
        cen = svc.geometry.centroid
        ci = ((cen.x - x0) // RES).astype(int).values
        ri = ((y1 - cen.y) // RES).astype(int).values
        ok = (ci >= 0) & (ci < W) & (ri >= 0) & (ri < H)
        np.add.at(counts, (ri[ok], ci[ok]), 1)
    r = int(2000 / RES)
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    kernel = ((xx ** 2 + yy ** 2) * RES ** 2 <= 2000 ** 2).astype(np.float32)
    feat["n_services_2km"] = np.round(fftconvolve(counts, kernel, mode="same")).clip(0).astype(np.float32)
print(f"OSM layers done ({time.time() - t0:.0f} s)")

# ----------------------------------------------------------------- 4. satellite layers from GEE
GEE_BANDS = ["elevation_m", "slope_deg", "ndvi", "ndbi", "built_share_500m", "crop_share_500m", "night_light"]
if not TEST:
    import requests
    region = ee.Geometry.Rectangle([x0, y1 - H * RES, x0 + W * RES, y1], ee.Projection(f"EPSG:{UTM}"), False)

    def mask_s2(img):
        scl = img.select("SCL")
        ok = scl.neq(3).And(scl.neq(8)).And(scl.neq(9)).And(scl.neq(10)).And(scl.neq(11))
        return img.updateMask(ok)

    s2 = (ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED").filterBounds(region).filterDate(S2_START, S2_END)
          .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 30)).map(mask_s2).median())
    dem = ee.Image("USGS/SRTMGL1_003").select("elevation")
    wc = ee.ImageCollection("ESA/WorldCover/v200").first().select("Map")
    kern = ee.Kernel.circle(500, "meters")
    images = {
        "elevation_m": dem,
        "slope_deg": ee.Terrain.slope(dem),
        "ndvi": s2.normalizedDifference(["B8", "B4"]),
        "ndbi": s2.normalizedDifference(["B11", "B8"]),
        "built_share_500m": wc.eq(50).reduceNeighborhood(ee.Reducer.mean(), kern),
        "crop_share_500m": wc.eq(40).reduceNeighborhood(ee.Reducer.mean(), kern),
        "night_light": ee.ImageCollection("NOAA/VIIRS/DNB/MONTHLY_V1/VCMSLCFG")
                         .filterDate("2024-01-01", "2026-12-01").select("avg_rad").median(),
    }
    for name in GEE_BANDS:
        if name not in FEATURES:
            continue
        img = images[name].rename("b").toFloat().unmask(-9999)
        for attempt in range(4):
            try:
                url = img.getDownloadURL({"crs": f"EPSG:{UTM}", "crs_transform": [RES, 0, x0, 0, -RES, y1],
                                          "dimensions": f"{W}x{H}", "format": "GEO_TIFF"})
                content = requests.get(url, timeout=600).content
                if content[:2] == b"PK":                       # zipped answer
                    z = zipfile.ZipFile(io.BytesIO(content))
                    content = z.read([n for n in z.namelist() if n.endswith(".tif")][0])
                with rasterio.MemoryFile(content) as mf, mf.open() as src:
                    arr = np.full((H, W), np.nan, np.float32)
                    reproject(src.read(1).astype(np.float32), arr, src_transform=src.transform,
                              src_crs=src.crs, dst_transform=transform, dst_crs=f"EPSG:{UTM}",
                              resampling=Resampling.bilinear, src_nodata=-9999, dst_nodata=np.nan)
                feat[name] = arr
                print(f"  GEE {name:17s} ok")
                break
            except Exception as e:
                print(f"  GEE {name}: try {attempt + 1} failed ({str(e)[:90]}) – retrying")
                time.sleep(10 * (attempt + 1))
        else:
            raise SystemExit(f"Could not download {name} from GEE – run the script again later.")
else:
    rng = np.random.default_rng(0)
    tr = train.set_index("point_id")
    for name in GEE_BANDS:
        if name in FEATURES:
            feat[name] = (tr[name].median() + rng.normal(0, tr[name].std() * 0.3, (H, W))).astype(np.float32)
print(f"Satellite layers done ({time.time() - t0:.0f} s)")

# ----------------------------------------------------------------- 5. typical parcel per zoning type
LISTING = [c for c in FEATURES if c not in feat]          # area, zoning, KAKS, gabari, flags …
group = np.select([train.imar_villa == 1, train.imar_konut == 1, train.imar_other == 1],
                  ["Villa", "Konut", "Other"], "Tarla")
profiles = {}
for g in ["Tarla", "Villa", "Konut", "Other"]:
    sub = train[group == g] if (group == g).sum() >= 3 else train
    p = {}
    for c in LISTING:
        vals = sub[c].dropna()
        p[c] = float(vals.mode().iloc[0]) if set(vals.unique()) <= {0, 1} else float(vals.median())
    p["imar_villa"], p["imar_konut"], p["imar_other"] = float(g == "Villa"), float(g == "Konut"), float(g == "Other")
    p["log_m2"] = float(np.log(REF_AREA_M2))
    profiles[g] = {k: v for k, v in p.items() if k in FEATURES}
(MODELS / "reference_profiles.json").write_text(json.dumps(profiles, indent=2), encoding="utf-8")

# ----------------------------------------------------------------- 6. predict
water = read_layer("water")
lake = np.zeros((H, W), bool)
if len(water):
    lake = rasterize([(g, 1) for g in water.geometry], out_shape=(H, W), transform=transform,
                     fill=0, dtype="uint8").astype(bool)
valid = inside & ~lake
for c in feat:
    valid &= np.isfinite(feat[c])
idx = np.flatnonzero(valid)
print(f"Predicting {len(idx):,} cells …")

ref = profiles["Tarla"]
pred = np.empty(len(idx), np.float32)
CHUNK = 200_000
for s in range(0, len(idx), CHUNK):
    part = idx[s:s + CHUNK]
    X = pd.DataFrame({c: (feat[c].ravel()[part] if c in feat else np.full(len(part), ref[c], np.float32))
                      for c in FEATURES})
    pred[s:s + CHUNK] = model.predict(X)
value = np.full(H * W, np.nan, np.float32)
value[idx] = np.exp(pred)
value = value.reshape(H, W)
median_value = float(np.nanmedian(value))
index = value / median_value * 100

profile = dict(driver="GTiff", height=H, width=W, count=1, dtype="float32", crs=f"EPSG:{UTM}",
               transform=transform, nodata=np.nan, compress="deflate", predictor=3, tiled=True)
with rasterio.open(OUT / "value_map_30m.tif", "w", **profile) as dst:
    dst.write(value, 1)
    dst.set_band_description(1, "Predicted price TL/m2 (typical 1000 m2 Tarla parcel)")
with rasterio.open(OUT / "price_index_30m.tif", "w", **profile) as dst:
    dst.write(index.astype(np.float32), 1)
    dst.set_band_description(1, "Price index, district median = 100")

# ----------------------------------------------------------------- 7. 90 m grid for the app
step = 3
sub = (slice(1, None, step), slice(1, None, step))
keep = valid[sub]
from pyproj import Transformer
gx, gy = XX[sub][keep], YY[sub][keep]
lon, lat = Transformer.from_crs(UTM, 4326, always_xy=True).transform(gx, gy)
grid = pd.DataFrame({"x_utm": gx.round(1), "y_utm": gy.round(1), "lon": np.round(lon, 6), "lat": np.round(lat, 6)})
for c in feat:
    grid[c] = np.round(feat[c][sub][keep], 4)
grid.to_csv(APP / "grid_90m.csv.gz", index=False, compression="gzip")
meta = {"res_m": RES * step, "crs": f"EPSG:{UTM}", "median_value_tl_m2_tarla_1000m2": round(median_value, 1),
        "ref_area_m2": REF_AREA_M2, "spatial_features": list(feat)}
(APP / "grid_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

# ----------------------------------------------------------------- 8. figures
pts = data[data.model_use == 1]
ext = [x0, x0 + W * RES, y1 - H * RES, y1]                 # metres; ticks are shown in km
for arr, fname, title, kw, label in [
    (value, "fig_value_map.png", "Predicted land value – typical 1,000 m² Tarla parcel",
     dict(cmap="magma_r", norm=LogNorm(vmin=np.nanpercentile(value, 2), vmax=np.nanpercentile(value, 98))), "TL/m²"),
    (index, "fig_price_index_map.png", "Land price index (district median = 100)",
     dict(cmap="RdYlBu_r", vmin=0, vmax=300), "index (median = 100)")]:
    fig, ax = plt.subplots(figsize=(8, 9))
    im = ax.imshow(arr, extent=ext, **kw)
    if len(water):
        water.plot(ax=ax, color="#a6cee3", edgecolor="#3b8bc2", lw=0.5)
    gpd.GeoSeries([dist_utm], crs=UTM).boundary.plot(ax=ax, color="k", lw=0.8)
    ax.scatter(pts.x_utm, pts.y_utm, s=7, c="white", edgecolor="k", lw=0.3, label="listings", zorder=5)
    ax.set_xlim(ext[0], ext[1]); ax.set_ylim(ext[2], ext[3])
    ax.xaxis.set_major_formatter(lambda v, _: f"{v / 1000:.0f}")
    ax.yaxis.set_major_formatter(lambda v, _: f"{v / 1000:.0f}")
    cb = fig.colorbar(im, ax=ax, shrink=0.7); cb.set_label(label)
    ax.set_title(title, fontsize=11)
    ax.set_xlabel("Easting (km, UTM 36N)"); ax.set_ylabel("Northing (km)")
    ax.legend(loc="lower left", fontsize=8)
    fig.tight_layout(); fig.savefig(OUT / fname, dpi=200); plt.close(fig)

# ----------------------------------------------------------------- 9. summary
v = value[np.isfinite(value)]
print("\n===== VALUE MAP (typical 1,000 m² Tarla parcel) =====")
print(f"cells: {v.size:,}   median: {np.median(v):,.0f} TL/m²   5–95 %: {np.percentile(v, 5):,.0f} – "
      f"{np.percentile(v, 95):,.0f} TL/m²")
print(f"Saved: outputs/value_map_30m.tif, price_index_30m.tif, fig_value_map.png, fig_price_index_map.png,")
print(f"       golbasi_boundary.geojson, models/reference_profiles.json, app_data/grid_90m.csv.gz "
      f"({len(grid):,} cells)")
print(f"Total time: {time.time() - t0:.0f} s")
