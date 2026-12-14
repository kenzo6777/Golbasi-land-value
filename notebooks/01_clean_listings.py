"""
CME434 Final Project – Step 2: clean the Sahibinden listings
-----------------------------------------------------------
Input : data/listings_raw.csv          (downloaded from the Claude Sheet "Listings")
Output: data/value_points_private.csv  (ALL columns incl. URL / ilan no  -> PRIVATE, never on GitHub)
        outputs/value_points.csv       (public columns only)
        outputs/value_points.gpkg      (GeoPackage, layer "value_points", EPSG:4326)
        outputs/value_points.geojson
        outputs/value_points_map.html  (quick check map)

Run from the CME434 folder:
    conda activate cme434
    python notebooks/01_clean_listings.py
"""
from pathlib import Path
import math
import re

import numpy as np
import pandas as pd
import geopandas as gpd
import folium

# ----------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parents[1]          # .../CME434
RAW = ROOT / "data" / "listings_raw.csv"
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)

# Gölbaşı district bounding box (generous) – points outside are wrong
LAT_MIN, LAT_MAX = 39.25, 39.90
LON_MIN, LON_MAX = 32.50, 33.10

MAX_KM_FROM_MAHALLE = 5.0     # a "CHECK" point further than this from its mahalle is replaced
OUTLIER_RATIO = 10.0          # local outlier: price/m² 10x lower or higher than its neighbours
K_NEIGHBOURS = 6

COLS = ["no", "ilan_no", "fiyat_tl", "m2", "unit_sheet", "imar_durumu",
        "latitude", "longitude", "mahalle", "kaks_emsal", "gabari",
        "tapu_durumu", "kimden", "ilan_tarihi", "collection_date", "url", "notes"]


# ----------------------------------------------------------------- helpers
def to_number(x):
    """'7,400,000' -> 7400000 ; "'1355446781" -> 1355446781 ; 'Serbest' -> NaN"""
    if pd.isna(x):
        return np.nan
    s = str(x).strip().replace("'", "").replace(",", "").replace(" ", "")
    s = s.replace("TL", "")
    try:
        return float(s)
    except ValueError:
        return np.nan


def haversine_km(lat1, lon1, lat2, lon2):
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def coord_status(row):
    notes = str(row["notes"]).lower() if pd.notna(row["notes"]) else ""
    if pd.isna(row["latitude"]) or pd.isna(row["longitude"]):
        return "missing"
    if "check" in notes:
        return "check"
    if "exact" in notes:
        return "exact"
    return "approx"


# ----------------------------------------------------------------- 1. read
df = pd.read_csv(RAW, encoding="utf-8-sig", dtype=str)
if df.shape[1] < 17:
    raise SystemExit(f"Expected 17 columns, found {df.shape[1]}. Did you download the 'Listings' sheet?")
df = df.iloc[:, :17]
df.columns = COLS

# keep only filled rows
df["ilan_no"] = df["ilan_no"].map(to_number)
df = df[df["ilan_no"].notna()].copy()
df["ilan_no"] = df["ilan_no"].astype("int64")
print(f"Rows read: {len(df)}")

# ----------------------------------------------------------------- 2. types
for c in ["fiyat_tl", "m2", "latitude", "longitude", "kaks_emsal"]:
    df[c] = df[c].map(to_number)
df["gabari_serbest"] = df["gabari"].fillna("").str.lower().str.contains("serbest").astype(int)
df["gabari"] = df["gabari"].map(to_number)
def to_date(x):
    if pd.isna(x):
        return pd.NaT
    s = str(x).strip()
    if re.match(r"^\d{4}-\d{2}-\d{2}", s):          # 2026-12-07
        return pd.to_datetime(s[:10], format="%Y-%m-%d", errors="coerce")
    return pd.to_datetime(s, dayfirst=True, errors="coerce")   # 07/12/2026
for c in ["ilan_tarihi", "collection_date"]:
    df[c] = df[c].map(to_date)
for c in ["imar_durumu", "mahalle", "tapu_durumu", "kimden"]:
    df[c] = df[c].fillna("Belirtilmemiş").str.strip()

df["unit_tl_m2"] = df["fiyat_tl"] / df["m2"]
df = df.drop(columns=["unit_sheet"])

# duplicates (same ilan no) -> keep first
dups = df["ilan_no"].duplicated()
if dups.any():
    print(f"Removed {dups.sum()} duplicate listing(s): {df.loc[dups, 'ilan_no'].tolist()}")
df = df[~dups].copy()

# ----------------------------------------------------------------- 3. flags from notes
notes_l = df["notes"].fillna("").str.lower()
df["is_hobi"] = notes_l.str.contains("hobi").astype(int)
df["is_hisseli"] = df["tapu_durumu"].str.contains("Hisseli").astype(int)

# ----------------------------------------------------------------- 4. coordinates
df["coord_status"] = df.apply(coord_status, axis=1)

# outside Gölbaşı -> treat as missing
outside = df["latitude"].notna() & ~(
    df["latitude"].between(LAT_MIN, LAT_MAX) & df["longitude"].between(LON_MIN, LON_MAX))
df.loc[outside, "coord_status"] = "missing"
df.loc[outside, ["latitude", "longitude"]] = np.nan

# mahalle centres from the trusted points only (exact + approx)
good = df[df["coord_status"].isin(["exact", "approx"]) & (df["mahalle"] != "Belirtilmemiş")]
centres = good.groupby("mahalle")[["latitude", "longitude"]].median()

df["coord_source"] = "ad_map"
for i, r in df.iterrows():
    if r["coord_status"] not in ("check", "missing"):
        continue
    m = r["mahalle"]
    if m not in centres.index:
        continue                                    # no other listing in this mahalle
    clat, clon = centres.loc[m, "latitude"], centres.loc[m, "longitude"]
    if r["coord_status"] == "missing":
        df.loc[i, ["latitude", "longitude"]] = [clat, clon]
        df.loc[i, "coord_source"] = "mahalle_median"
        df.loc[i, "coord_status"] = "mahalle_centre"
    else:                                            # "check"
        d = haversine_km(r["latitude"], r["longitude"], clat, clon)
        if d > MAX_KM_FROM_MAHALLE:
            df.loc[i, ["latitude", "longitude"]] = [clat, clon]
            df.loc[i, "coord_source"] = "mahalle_median"
            df.loc[i, "coord_status"] = "mahalle_centre"
            print(f"  No {int(r['no'])}: CHECK point was {d:.1f} km from {m} -> moved to mahalle centre")
        else:
            df.loc[i, "coord_status"] = "approx"     # close enough, keep it

no_xy = df["latitude"].isna()
if no_xy.any():
    print(f"Dropped {no_xy.sum()} listing(s) with no usable coordinates: No {df.loc[no_xy, 'no'].tolist()}")
df = df[~no_xy].copy()

# ----------------------------------------------------------------- 5. outliers
df["is_outlier"] = 0
bad_basic = (df["fiyat_tl"] <= 0) | (df["m2"] <= 0) | ~df["unit_tl_m2"].between(50, 100_000)
df.loc[bad_basic, "is_outlier"] = 1

# local (spatial) outlier: compare with the K nearest listings
lat = df["latitude"].to_numpy()
lon = df["longitude"].to_numpy()
unit = df["unit_tl_m2"].to_numpy()
ratio = np.ones(len(df))
for a in range(len(df)):
    d = np.array([haversine_km(lat[a], lon[a], lat[b], lon[b]) for b in range(len(df))])
    d[a] = np.inf
    nn = np.argsort(d)[:K_NEIGHBOURS]
    ratio[a] = unit[a] / np.median(unit[nn])
df["neighbour_ratio"] = ratio.round(3)
local = (df["neighbour_ratio"] < 1 / OUTLIER_RATIO) | (df["neighbour_ratio"] > OUTLIER_RATIO)
df.loc[local, "is_outlier"] = 1

df["model_use"] = (df["is_outlier"] == 0).astype(int)
df["log_unit_tl_m2"] = np.log(df["unit_tl_m2"])
df = df.rename(columns={"no": "point_id"})
df["point_id"] = df["point_id"].map(to_number).astype(int)

# ----------------------------------------------------------------- 6. save
# PRIVATE (keep on your computer only – contains URL and ilan no)
df.to_csv(ROOT / "data" / "value_points_private.csv", index=False, encoding="utf-8-sig")

PUBLIC = ["point_id", "latitude", "longitude", "fiyat_tl", "m2", "unit_tl_m2", "log_unit_tl_m2",
          "imar_durumu", "kaks_emsal", "gabari", "gabari_serbest", "tapu_durumu", "is_hisseli",
          "kimden", "mahalle", "ilan_tarihi", "is_hobi", "coord_status", "coord_source",
          "neighbour_ratio", "is_outlier", "model_use"]
pub = df[PUBLIC].copy()
pub["ilan_tarihi"] = pub["ilan_tarihi"].dt.strftime("%Y-%m-%d")
pub.to_csv(OUT / "value_points.csv", index=False, encoding="utf-8-sig")

gdf = gpd.GeoDataFrame(pub, geometry=gpd.points_from_xy(pub["longitude"], pub["latitude"]), crs="EPSG:4326")
utm = gdf.to_crs("EPSG:32636")
gdf["x_utm"] = utm.geometry.x.round(1)
gdf["y_utm"] = utm.geometry.y.round(1)
gdf.to_file(OUT / "value_points.gpkg", layer="value_points", driver="GPKG")
gdf.to_file(OUT / "value_points.geojson", driver="GeoJSON")

# ----------------------------------------------------------------- 7. quick map
m = folium.Map(location=[39.70, 32.78], zoom_start=10, tiles="OpenStreetMap")
q = np.quantile(pub.loc[pub.model_use == 1, "unit_tl_m2"], [0.25, 0.5, 0.75])
def colour(v, out):
    if out:
        return "black"
    return "#2c7bb6" if v < q[0] else "#abd9e9" if v < q[1] else "#fdae61" if v < q[2] else "#d7191c"
for _, r in gdf.iterrows():
    folium.CircleMarker(
        [r["latitude"], r["longitude"]], radius=6, weight=1, fill=True, fill_opacity=0.85,
        color="black", fill_color=colour(r["unit_tl_m2"], r["is_outlier"]),
        tooltip=f"#{r['point_id']} {r['mahalle']} – {r['unit_tl_m2']:,.0f} TL/m² ({r['imar_durumu']}, {r['coord_status']})",
    ).add_to(m)
m.save(OUT / "value_points_map.html")

# ----------------------------------------------------------------- 8. summary
print("\n===== SUMMARY =====")
print(f"Listings kept          : {len(df)}")
print(f"Used for the model     : {df['model_use'].sum()}")
print(f"Outliers (excluded)    : {df['is_outlier'].sum()} -> point_id {df.loc[df.is_outlier == 1, 'point_id'].tolist()}")
print(f"Coordinates            : {df['coord_status'].value_counts().to_dict()}")
print(f"Moved to mahalle centre: {(df['coord_source'] == 'mahalle_median').sum()}")
print(f"Mahalles               : {df['mahalle'].nunique()}")
print("\nPrice per m² (model rows):")
print(df.loc[df.model_use == 1, "unit_tl_m2"].describe().round(0).to_string())
print("\nBy imar durumu (median TL/m², count):")
print(df[df.model_use == 1].groupby("imar_durumu")["unit_tl_m2"].agg(["median", "count"]).round(0).to_string())
print(f"\nFiles written to {OUT}")
