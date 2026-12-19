"""
CME434 Final Project – Step 3a: distance features from OpenStreetMap
--------------------------------------------------------------------
Input : outputs/value_points.gpkg   (from 01_clean_listings.py)
Output: data/osm_features.csv       (one row per point, distances in metres)
        data/osm_layers.gpkg        (the OSM layers, re-used later for the 30 m value map)

v4 (19 Dec): each layer is downloaded in small TILES (4 x 4 grid) instead of one big
request, because the busy Overpass server refuses big requests. Every tile that works
is cached, so running the script again only downloads the tiles that are still missing.
If a tile still fails, the features of that tile are taken from the previous
data/osm_layers.gpkg (14 Dec run) so the script always finishes.

Needs internet. Run from the CME34 folder:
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
GRID = 4                                        # 4 x 4 = 16 tiles per layer
TRIES = 6                                       # tries per tile

ox.settings.use_cache = True
ox.settings.cache_folder = str(DATA / "osm_cache")
ox.settings.requests_timeout = 180
if hasattr(ox.settings, "overpass_rate_limit"):
    ox.settings.overpass_rate_limit = True      # osmnx waits for a free server slot itself

# Overpass server. The backup servers (kumi.systems, private.coffee) wrongly answered
# "no features" for lakes and hospitals, so we use only the main server and are patient.
SERVER = "https://overpass-api.de/api"
for attr in ("overpass_url", "overpass_endpoint"):              # osmnx 2.x / 1.x
    if hasattr(ox.settings, attr):
        setattr(ox.settings, attr, SERVER)

# ----------------------------------------------------------------- study area + tiles
pts = gpd.read_file(OUT / "value_points.gpkg", layer="value_points")
pts_utm = pts.to_crs(UTM)
area_utm = box(*pts_utm.total_bounds).buffer(5000)            # all points + 5 km
print(f"Points: {len(pts)}   study area: {area_utm.area / 1e6:,.0f} km²   tiles per layer: {GRID * GRID}")

x0, y0, x1, y1 = area_utm.bounds
dx, dy = (x1 - x0) / GRID, (y1 - y0) / GRID
TILES = []                                       # (utm polygon, wgs polygon)
for i in range(GRID):
    for j in range(GRID):
        t = box(x0 + i * dx, y0 + j * dy, x0 + (i + 1) * dx, y0 + (j + 1) * dy).intersection(area_utm)
        if not t.is_empty:
            TILES.append((t, gpd.GeoSeries([t], crs=UTM).to_crs(4326).iloc[0]))

# previous run's layers (14 Dec) = fallback for tiles that still fail
OLD_GPKG = DATA / "osm_layers.gpkg"
OLD = {}
if OLD_GPKG.exists():
    for lyr in ("motorway", "main_road", "water", "school", "health", "shop", "industry"):
        try:
            OLD[lyr] = gpd.read_file(OLD_GPKG, layer=lyr).to_crs(UTM)
        except Exception:
            pass

FALLBACK_USED = []


def empty():
    return gpd.GeoDataFrame({"name": []}, geometry=[], crs=UTM)


def get_tile(tags, poly_wgs):
    """One tile. Returns GeoDataFrame (maybe empty) or None if the server kept refusing."""
    for attempt in range(TRIES):
        try:
            return ox.features_from_polygon(poly_wgs, tags)
        except Exception as e:
            if "insufficientresponse" in type(e).__name__.lower() or "no matching features" in str(e).lower():
                return gpd.GeoDataFrame(geometry=[], crs=4326)          # really nothing in this tile
            wait = 20 * (attempt + 1)
            print(f"busy({attempt + 1}) wait {wait}s", end=" ", flush=True)
            time.sleep(wait)
    return None


def download(key, label, tags, geom_types):
    print(f"  {label}: ", end="", flush=True)
    parts, failed_tiles = [], []
    for k, (t_utm, t_wgs) in enumerate(TILES, 1):
        g = get_tile(tags, t_wgs)
        if g is None:
            failed_tiles.append(t_utm)
            print(f"[{k} FAILED]", end=" ", flush=True)
            continue
        if len(g):
            parts.append(g)
        print(k, end=" ", flush=True)
        time.sleep(2)
    if parts:
        g = pd.concat(parts)
        g = g[~g.index.duplicated()]                        # a road crossing 2 tiles comes twice
        g = g[g.geometry.geom_type.isin(geom_types)].copy()
        name_col = g["name"].astype(str) if "name" in g.columns else ""
        g = gpd.GeoDataFrame({"name": name_col}, geometry=g.geometry, crs=g.crs).to_crs(UTM)
    else:
        g = empty()
    if failed_tiles:
        if key in OLD and len(OLD[key]):
            holes = gpd.GeoSeries(failed_tiles, crs=UTM).union_all() \
                if hasattr(gpd.GeoSeries, "union_all") else gpd.GeoSeries(failed_tiles, crs=UTM).unary_union
            old = OLD[key]
            old = old[old.geometry.centroid.within(holes)]
            g = pd.concat([g, old[["name", "geometry"]]], ignore_index=True)
            FALLBACK_USED.append(f"{label} ({len(failed_tiles)} tiles from 14 Dec)")
        else:
            FALLBACK_USED.append(f"{label} ({len(failed_tiles)} tiles MISSING)")
    print(f"-> {len(g)} features")
    return gpd.GeoDataFrame(g, geometry="geometry", crs=UTM).reset_index(drop=True)


LINES = ["LineString", "MultiLineString"]
POLYS = ["Polygon", "MultiPolygon"]
ANY = LINES + POLYS + ["Point", "MultiPoint"]

import sys
if "--saved" in sys.argv:
    # use the layers downloaded on 14 Dec (all 300 points lie inside that area) – no internet needed
    need = ["motorway", "main_road", "water", "school", "health", "shop", "industry"]
    missing = [k for k in need if k not in OLD]
    if missing:
        sys.exit(f"!! data/osm_layers.gpkg has no layer(s) {missing} – run without --saved")
    layers = {k: OLD[k][["name", "geometry"]] if "name" in OLD[k].columns
              else gpd.GeoDataFrame({"name": [""] * len(OLD[k])}, geometry=OLD[k].geometry, crs=UTM)
              for k in need}
    print("  using saved layers from data/osm_layers.gpkg: " + ", ".join(f"{k} {len(v)}" for k, v in layers.items()))
else:
  layers = {
    "motorway": download("motorway", "motorways", {"highway": ["motorway", "motorway_link", "trunk", "trunk_link"]}, LINES),
    "main_road": download("main_road", "main roads", {"highway": ["motorway", "trunk", "primary", "secondary", "tertiary",
                                                                 "primary_link", "secondary_link"]}, LINES),
    "water": download("water", "lakes", {"natural": "water"}, POLYS),
    "school": download("school", "schools", {"amenity": ["school", "kindergarten", "university"]}, ANY),
    "health": download("health", "hospitals/clinics", {"amenity": ["hospital", "clinic"]}, ANY),
    "shop": download("shop", "shops/markets", {"shop": ["supermarket", "convenience", "mall"]}, ANY),
    "industry": download("industry", "industrial areas", {"landuse": ["industrial", "quarry"]}, POLYS),
}

# only the big lakes (Mogan, Eymir), not small ponds. A lake cut by tile edges is put back together first.
if len(layers["water"]):
    w = layers["water"]
    u = w.geometry.union_all() if hasattr(w.geometry, "union_all") else w.geometry.unary_union
    merged = gpd.GeoDataFrame(geometry=gpd.GeoSeries([u], crs=UTM).explode(index_parts=False).values, crs=UTM)
    merged = merged[merged.area > 1_000_000].reset_index(drop=True)
    names = gpd.sjoin(merged, w[w["name"] != "nan"][["name", "geometry"]], how="left", predicate="intersects")
    merged["name"] = names.groupby(level=0)["name"].first().reindex(merged.index).fillna("")
    layers["water"] = merged[["name", "geometry"]]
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


# number of schools + shops + health within 2 km = simple "services" density
def count_within(layer, radius):
    if len(layer) == 0:
        return 0
    c = layer.geometry.centroid
    return pts_utm.geometry.apply(lambda p: int((c.distance(p) <= radius).sum()))


feat["n_services_2km"] = count_within(pd.concat([layers["school"], layers["shop"], layers["health"]]), 2000)

feat.to_csv(DATA / "osm_features.csv", index=False)

# save layers for the value-map step (the old file is kept as osm_layers_old.gpkg)
gpkg = DATA / "osm_layers.gpkg"
if gpkg.exists():
    gpkg.replace(DATA / "osm_layers_old.gpkg")
for name, g in list(layers.items()) + [("centres", centres)]:
    if len(g):
        g.to_file(gpkg, layer=name, driver="GPKG")

print("\n===== OSM FEATURES (km) =====")
print((feat.drop(columns=["point_id", "n_services_2km"]) / 1000).describe().round(2).T[["mean", "min", "max"]].to_string())
print("\nFeatures per layer: " + ", ".join(f"{k} {len(v)}" for k, v in layers.items()))
print(f"Missing values: {int(feat.isna().sum().sum())}")
print(f"Saved: {DATA / 'osm_features.csv'}  and  {gpkg}")
if FALLBACK_USED:
    print(f"\n!! Some tiles could not be downloaded: {FALLBACK_USED}.\n"
          "   You can go on to 03. For a fully fresh download, wait 10 minutes and run 02 again –\n"
          "   finished tiles are cached, so it only fetches the missing ones.")
