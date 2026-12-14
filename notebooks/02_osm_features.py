"""
CME434 Final Project – Step 3a: distance features from OpenStreetMap
--------------------------------------------------------------------
Input : outputs/value_points.gpkg   (from 01_clean_listings.py)
Output: data/osm_features.csv       (one row per point, distances in metres)
        data/osm_layers.gpkg        (the OSM layers, re-used later for the 30 m value map)

Needs internet (downloads OSM data once, then uses a cache).
Run from the CME34 folder:
    python NOTEBOOK/02_osm_features.py
"""
from pathlib import Path
import time
import warnings

import geopandas as gpd
import pandas as pd
import osmnx as ox
from shapely.geometry import Point, box

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
DATA = ROOT / "data"
UTM = 32636                                     # WGS84 / UTM zone 36N (metres)

ox.settings.use_cache = True
ox.settings.cache_folder = str(DATA / "osm_cache")
ox.settings.requests_timeout = 300

# ----------------------------------------------------------------- study area
pts = gpd.read_file(OUT / "value_points.gpkg", layer="value_points")
pts_utm = pts.to_crs(UTM)
area_utm = box(*pts_utm.total_bounds).buffer(5000)            # all points + 5 km
area_wgs = gpd.GeoSeries([area_utm], crs=UTM).to_crs(4326).iloc[0]
print(f"Points: {len(pts)}   study area: {area_utm.area / 1e6:,.0f} km²")


# Overpass server. The backup servers (kumi.systems, private.coffee) wrongly answered
# "no features" for lakes and hospitals, so we use only the main server and are patient.
SERVER = "https://overpass-api.de/api"
FAILED = []
for attr in ("overpass_url", "overpass_endpoint"):              # osmnx 2.x / 1.x
    if hasattr(ox.settings, attr):
        setattr(ox.settings, attr, SERVER)


def empty():
    return gpd.GeoDataFrame({"name": []}, geometry=[], crs=UTM)


def download(name, tags, geom_types, tries=10):
    """Download one OSM layer inside the study area, keep only the wanted geometry types.
    Busy server or empty answer -> wait longer and try again."""
    for attempt in range(tries):
        print(f"  downloading {name} (try {attempt + 1}/{tries}) ...", end=" ", flush=True)
        try:
            g = ox.features_from_polygon(area_wgs, tags)
            if len(g):
                break
            reason = "empty answer"
        except Exception as e:
            reason = "empty answer" if "insufficientresponse" in type(e).__name__.lower() \
                or "no matching features" in str(e).lower() else f"busy ({type(e).__name__})"
        wait = min(30 * (attempt + 1), 180)
        print(f"{reason} – waiting {wait} s")
        time.sleep(wait)
    else:
        print(f"  !! {name} FAILED – run the script again later")
        FAILED.append(name)
        return empty()
    g = g[g.geometry.geom_type.isin(geom_types)].copy()
    name_col = g["name"].astype(str) if "name" in g.columns else ""
    g = gpd.GeoDataFrame({"name": name_col}, geometry=g.geometry, crs=g.crs).to_crs(UTM)
    print(f"{len(g)} features")
    time.sleep(10)                      # small pause so the server does not block us
    return g.reset_index(drop=True)


LINES = ["LineString", "MultiLineString"]
POLYS = ["Polygon", "MultiPolygon"]
ANY = LINES + POLYS + ["Point", "MultiPoint"]

layers = {
    "motorway": download("motorways", {"highway": ["motorway", "motorway_link", "trunk", "trunk_link"]}, LINES),
    "main_road": download("main roads", {"highway": ["motorway", "trunk", "primary", "secondary", "tertiary",
                                                    "primary_link", "secondary_link"]}, LINES),
    "water": download("lakes", {"natural": "water"}, POLYS),
    "school": download("schools", {"amenity": ["school", "kindergarten", "university"]}, ANY),
    "health": download("hospitals/clinics", {"amenity": ["hospital", "clinic"]}, ANY),
    "shop": download("shops/markets", {"shop": ["supermarket", "convenience", "mall"]}, ANY),
    "industry": download("industrial areas", {"landuse": ["industrial", "quarry"]}, POLYS),
}
# only the big lakes (Mogan, Eymir), not small ponds
if len(layers["water"]):
    layers["water"] = layers["water"][layers["water"].area > 1_000_000].reset_index(drop=True)
    print(f"  big lakes kept: {len(layers['water'])} {layers['water']['name'].tolist()}")

# fixed reference points
centres = gpd.GeoDataFrame(
    {"name": ["Gölbaşı centre (Belediye)", "Ankara centre (Kızılay)"]},
    geometry=[Point(32.8065, 39.7920), Point(32.8541, 39.9208)], crs=4326).to_crs(UTM)

# ----------------------------------------------------------------- distances
def dist_to(layer):
    if layer is None or len(layer) == 0:
        return pd.Series([float("nan")] * len(pts_utm))
    geom = layer.geometry.union_all() if hasattr(layer.geometry, "union_all") else layer.geometry.unary_union
    return pts_utm.geometry.distance(geom).round(0)

feat = pd.DataFrame({"point_id": pts["point_id"]})
feat["dist_motorway_m"] = dist_to(layers["motorway"])
feat["dist_main_road_m"] = dist_to(layers["main_road"])
feat["dist_lake_m"] = dist_to(layers["water"])
feat["dist_school_m"] = dist_to(layers["school"])
feat["dist_health_m"] = dist_to(layers["health"])
feat["dist_shop_m"] = dist_to(layers["shop"])
feat["dist_industry_m"] = dist_to(layers["industry"])
feat["dist_golbasi_centre_m"] = pts_utm.geometry.distance(centres.geometry.iloc[0]).round(0)
feat["dist_ankara_centre_m"] = pts_utm.geometry.distance(centres.geometry.iloc[1]).round(0)

# number of schools + shops within 2 km = simple "services" density
def count_within(layer, radius):
    if len(layer) == 0:
        return 0
    c = layer.geometry.centroid
    return pts_utm.geometry.apply(lambda p: int((c.distance(p) <= radius).sum()))
feat["n_services_2km"] = count_within(pd.concat([layers["school"], layers["shop"], layers["health"]]), 2000)

feat.to_csv(DATA / "osm_features.csv", index=False)

# save layers for the value-map step
gpkg = DATA / "osm_layers.gpkg"
if gpkg.exists():
    gpkg.unlink()
for name, g in list(layers.items()) + [("centres", centres)]:
    if len(g):
        g.to_file(gpkg, layer=name, driver="GPKG")

print("\n===== OSM FEATURES (km) =====")
print((feat.drop(columns=["point_id", "n_services_2km"]) / 1000).describe().round(2).T[["mean", "min", "max"]].to_string())
print(f"\nMissing values: {int(feat.isna().sum().sum())}")
print(f"Saved: {DATA / 'osm_features.csv'}  and  {gpkg}")
if FAILED:
    print(f"\n!! These layers could not be downloaded: {FAILED}. Wait 10 minutes and run the script again –\n   the layers that worked are cached, so it will be quick.")
