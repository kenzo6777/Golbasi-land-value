"""
CME434 Final Project – Step 4: regression dataset, data dictionary, Moran's I and LISA
-------------------------------------------------------------------------------------
Inputs : outputs/value_points.gpkg   (01_clean_listings.py)
         data/osm_features.csv       (02_osm_features.py)
         data/gee_features.csv       (03_gee_features.py)
         data/osm_layers.gpkg        (lakes / roads for the map background, optional)
Outputs: outputs/regression_dataset.csv   one row per listing, target + all features
         outputs/data_dictionary.md        what every column means
         outputs/moran_results.txt         global Moran's I
         outputs/lisa_points.gpkg/.geojson LISA cluster of every point
         outputs/fig_moran_scatter.png     Moran scatter plot   (for the report)
         outputs/fig_lisa_map.png          LISA cluster map     (for the report)
         outputs/lisa_map.html             interactive LISA map
         outputs/feature_correlations.csv  correlation of every feature with log price

Run from the CME34 folder:
    python NOTEBOOK/04_dataset_moran.py
"""
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from libpysal.weights import KNN
from esda.moran import Moran, Moran_Local

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
OUT, DATA = ROOT / "outputs", ROOT / "data"
UTM = 32636
K_NEIGHBOURS = 8          # spatial weights: each listing is compared with its 8 nearest listings
PERMUTATIONS = 999        # for the significance (pseudo p-values)
np.random.seed(42)

# ----------------------------------------------------------------- 1. merge
pts = gpd.read_file(OUT / "value_points.gpkg", layer="value_points")
osm = pd.read_csv(DATA / "osm_features.csv")
gee = pd.read_csv(DATA / "gee_features.csv")
df = pts.drop(columns="geometry").merge(osm, on="point_id", how="left").merge(gee, on="point_id", how="left")
print(f"Listings: {len(df)}   OSM rows: {len(osm)}   GEE rows: {len(gee)}")

# ----------------------------------------------------------------- 2. listing features
df["log_m2"] = np.log(df["m2"])

# imar: Tarla is the reference group; rare classes are joined into "other"
imar = df["imar_durumu"].fillna("Belirtilmemiş")
df["imar_villa"] = (imar == "Villa").astype(int)
df["imar_konut"] = (imar == "Konut").astype(int)
df["imar_other"] = (~imar.isin(["Tarla", "Villa", "Konut"])).astype(int)   # Ticari, Bağ & Bahçe, Belirtilmemiş
df["from_owner"] = (df["kimden"] == "Sahibinden").astype(int)

# Kaks and Gabari are often not given in the ad -> fill with the median of the same imar group + a "missing" flag
group = np.select([df.imar_villa == 1, df.imar_konut == 1, df.imar_other == 1], ["villa", "konut", "other"], "tarla")
for col in ["kaks_emsal", "gabari"]:
    df[f"{col}_missing"] = df[col].isna().astype(int)
    med = df.groupby(group)[col].transform("median")
    df[col] = df[col].fillna(med).fillna(df[col].median()).fillna(0)

LISTING = ["log_m2", "imar_villa", "imar_konut", "imar_other", "kaks_emsal", "kaks_emsal_missing",
           "gabari", "gabari_missing", "gabari_serbest", "is_hisseli", "is_hobi", "from_owner"]
OSM = [c for c in osm.columns if c != "point_id"]
GEE = [c for c in gee.columns if c != "point_id"]

# drop a feature column if it is completely empty (e.g. a layer that could not be downloaded)
FEATURES = []
for c in LISTING + OSM + GEE:
    if df[c].notna().sum() == 0:
        print(f"  !! {c} is empty – left out")
        continue
    if df[c].isna().any():
        df[c] = df[c].fillna(df[c].median())
    FEATURES.append(c)

ID = ["point_id", "latitude", "longitude", "x_utm", "y_utm", "mahalle", "ilan_tarihi", "coord_status", "model_use"]
TARGET = ["unit_tl_m2", "log_unit_tl_m2"]
data = df[ID + TARGET + FEATURES].copy()
data.to_csv(OUT / "regression_dataset.csv", index=False)
model = data[data.model_use == 1].reset_index(drop=True)
print(f"Features: {len(FEATURES)}  (listing {len([c for c in LISTING if c in FEATURES])}, "
      f"OSM {len([c for c in OSM if c in FEATURES])}, GEE {len([c for c in GEE if c in FEATURES])})")
print(f"Rows used for modelling: {len(model)} (outliers removed: {len(data) - len(model)})")

# correlations with the target – a first look for the report
corr = model[FEATURES].corrwith(model["log_unit_tl_m2"]).sort_values(key=abs, ascending=False)
corr.rename("corr_with_log_price").to_csv(OUT / "feature_correlations.csv")

# ----------------------------------------------------------------- 3. data dictionary
INFO = {
    "point_id": ("id", "-", "listing", "Listing number in this project (No column of the sheet)"),
    "latitude": ("id", "degrees", "listing", "WGS84 latitude of the parcel"),
    "longitude": ("id", "degrees", "listing", "WGS84 longitude of the parcel"),
    "x_utm": ("id", "m", "computed", "Easting, UTM zone 36N (EPSG:32636)"),
    "y_utm": ("id", "m", "computed", "Northing, UTM zone 36N (EPSG:32636)"),
    "mahalle": ("id", "-", "listing", "Neighbourhood / village"),
    "ilan_tarihi": ("id", "date", "listing", "Date the ad was published"),
    "coord_status": ("id", "-", "computed", "exact / approx / check / mahalle_centre – how reliable the location is"),
    "model_use": ("id", "0/1", "computed", "1 = used for modelling, 0 = removed as a local price outlier"),
    "unit_tl_m2": ("target", "TL/m²", "listing", "Asking price per m² = fiyat_tl / m2"),
    "log_unit_tl_m2": ("target", "ln(TL/m²)", "computed", "Natural log of unit_tl_m2 – the value the models predict"),
    "log_m2": ("listing", "ln(m²)", "listing", "Log of parcel area"),
    "imar_villa": ("listing", "0/1", "listing", "Zoning = Villa (reference: Tarla)"),
    "imar_konut": ("listing", "0/1", "listing", "Zoning = Konut (housing)"),
    "imar_other": ("listing", "0/1", "listing", "Zoning = Ticari, Bağ & Bahçe or not given"),
    "kaks_emsal": ("listing", "ratio", "listing", "Floor-area ratio (KAKS/emsal); missing values filled with the imar-group median"),
    "kaks_emsal_missing": ("listing", "0/1", "computed", "1 = KAKS was not given in the ad"),
    "gabari": ("listing", "m", "listing", "Maximum building height; missing values filled with the imar-group median"),
    "gabari_missing": ("listing", "0/1", "computed", "1 = Gabari was not given in the ad"),
    "gabari_serbest": ("listing", "0/1", "listing", "1 = height is 'serbest' (no limit)"),
    "is_hisseli": ("listing", "0/1", "listing", "1 = shared title deed (hisseli tapu)"),
    "is_hobi": ("listing", "0/1", "listing", "1 = hobby garden plot"),
    "from_owner": ("listing", "0/1", "listing", "1 = sold by the owner (sahibinden), 0 = by an agency"),
    "dist_motorway_m": ("OSM", "m", "OpenStreetMap", "Distance to the nearest motorway / trunk road"),
    "dist_main_road_m": ("OSM", "m", "OpenStreetMap", "Distance to the nearest primary / secondary / tertiary road"),
    "dist_lake_m": ("OSM", "m", "OpenStreetMap", "Distance to the nearest big lake (> 1 km²: Mogan, Eymir…)"),
    "dist_school_m": ("OSM", "m", "OpenStreetMap", "Distance to the nearest school / kindergarten / university"),
    "dist_health_m": ("OSM", "m", "OpenStreetMap", "Distance to the nearest hospital / clinic"),
    "dist_shop_m": ("OSM", "m", "OpenStreetMap", "Distance to the nearest supermarket / market / mall"),
    "dist_industry_m": ("OSM", "m", "OpenStreetMap", "Distance to the nearest industrial area / quarry"),
    "dist_golbasi_centre_m": ("OSM", "m", "computed", "Distance to Gölbaşı Municipality (32.8065 E, 39.7920 N)"),
    "dist_ankara_centre_m": ("OSM", "m", "computed", "Distance to Kızılay, Ankara (32.8541 E, 39.9208 N)"),
    "n_services_2km": ("OSM", "count", "OpenStreetMap", "Schools + shops + health facilities within 2 km"),
    "elevation_m": ("GEE", "m", "SRTM 30 m (USGS/SRTMGL1_003)", "Height above sea level"),
    "slope_deg": ("GEE", "degrees", "SRTM 30 m", "Terrain slope"),
    "ndvi": ("GEE", "-1…1", "Sentinel-2 SR, Jun–Nov 2026 median", "Vegetation index (B8−B4)/(B8+B4)"),
    "ndbi": ("GEE", "-1…1", "Sentinel-2 SR, Jun–Nov 2026 median", "Built-up index (B11−B8)/(B11+B8)"),
    "built_share_500m": ("GEE", "0–1", "ESA WorldCover 2021 (10 m)", "Share of built-up land within 500 m"),
    "crop_share_500m": ("GEE", "0–1", "ESA WorldCover 2021 (10 m)", "Share of cropland within 500 m"),
    "night_light": ("GEE", "nW/cm²/sr", "VIIRS DNB monthly, 2024–2026 median", "Night-time light brightness"),
}
lines = ["# Data dictionary – regression_dataset.csv", "",
         f"Study area: Gölbaşı, Ankara. Listings collected manually from public ads that were published 25 Nov – 18 Dec 2026. "
         f"Rows: {len(data)} ({len(model)} used for modelling). Coordinate system of x_utm/y_utm: EPSG:32636.", "",
         "Seller names, phone numbers, ad URLs and ad numbers are **not** included (kept privately).", "",
         "| Column | Group | Unit | Source | Description | Mean | Min | Max |",
         "|---|---|---|---|---|---|---|---|"]
for c in data.columns:
    grp, unit, src, desc = INFO.get(c, ("-", "-", "-", "-"))
    if pd.api.types.is_numeric_dtype(data[c]) and grp != "id":
        s = data[c]
        stats = f"{s.mean():,.3g} | {s.min():,.3g} | {s.max():,.3g}"
    else:
        stats = " | | "
    lines.append(f"| `{c}` | {grp} | {unit} | {src} | {desc} | {stats} |")
missing_layers = [c for c in LISTING + OSM + GEE if c not in FEATURES]
if missing_layers:
    lines += ["", f"Not available in this version: {', '.join(missing_layers)}."]
(OUT / "data_dictionary.md").write_text("\n".join(lines), encoding="utf-8")

# ----------------------------------------------------------------- 4. Moran's I + LISA
gdf = gpd.GeoDataFrame(model, geometry=gpd.points_from_xy(model.x_utm, model.y_utm), crs=UTM)
y = gdf["log_unit_tl_m2"].values
w = KNN.from_dataframe(gdf, k=K_NEIGHBOURS)
w.transform = "r"
mi = Moran(y, w, permutations=PERMUTATIONS)

lisa = Moran_Local(y, w, permutations=PERMUTATIONS, seed=42)
labels = {1: "High-High", 2: "Low-High", 3: "Low-Low", 4: "High-Low"}
sig = lisa.p_sim < 0.05
gdf["lisa_I"] = lisa.Is.round(4)
gdf["lisa_p"] = lisa.p_sim
gdf["lisa_cluster"] = np.where(sig, pd.Series(lisa.q).map(labels), "Not significant")

result = (f"Global Moran's I of log(price per m²)  (KNN k={K_NEIGHBOURS}, row-standardised, {PERMUTATIONS} permutations)\n"
          f"  n = {len(y)}\n  I = {mi.I:.4f}   (expected under randomness E[I] = {mi.EI:.4f})\n"
          f"  z = {mi.z_sim:.2f}   pseudo p-value = {mi.p_sim:.4f}\n"
          f"  -> {'significant positive spatial autocorrelation: similar prices cluster together' if (mi.p_sim < 0.05 and mi.I > 0) else 'no significant spatial autocorrelation at 5 %'}\n\n"
          f"LISA clusters (p < 0.05):\n{gdf['lisa_cluster'].value_counts().to_string()}\n")
(OUT / "moran_results.txt").write_text(result, encoding="utf-8")

keep = ["point_id", "mahalle", "unit_tl_m2", "log_unit_tl_m2", "lisa_I", "lisa_p", "lisa_cluster", "geometry"]
g_out = gdf[keep].to_crs(4326)
g_out.to_file(OUT / "lisa_points.gpkg", layer="lisa_points", driver="GPKG")
g_out.to_file(OUT / "lisa_points.geojson", driver="GeoJSON")

# ----------------------------------------------------------------- 5. figures
COL = {"High-High": "#d7191c", "Low-Low": "#2c7bb6", "High-Low": "#fdae61", "Low-High": "#abd9e9",
       "Not significant": "#d9d9d9"}

# Moran scatter plot
z = (y - y.mean()) / y.std()
lag = w.sparse @ z
fig, ax = plt.subplots(figsize=(6, 5.5))
ax.scatter(z, lag, c=[COL[c] for c in gdf.lisa_cluster], edgecolor="k", linewidth=0.4, s=40)
b = np.polyfit(z, lag, 1)
xs = np.linspace(z.min(), z.max(), 50)
ax.plot(xs, np.polyval(b, xs), color="k", lw=1)
ax.axhline(0, color="grey", lw=0.6); ax.axvline(0, color="grey", lw=0.6)
ax.set_xlabel("log price per m² (standardised)")
ax.set_ylabel("spatial lag (mean of 8 nearest listings)")
ax.set_title(f"Moran scatter plot – I = {mi.I:.3f}, p = {mi.p_sim:.3f}")
fig.tight_layout(); fig.savefig(OUT / "fig_moran_scatter.png", dpi=200); plt.close(fig)

# LISA cluster map (with lakes and main roads if available)
fig, ax = plt.subplots(figsize=(8, 8))
layers = DATA / "osm_layers.gpkg"
for name, kw in [("water", dict(color="#a6cee3", zorder=1)), ("main_road", dict(color="#bbbbbb", lw=0.4, zorder=2))]:
    try:
        gpd.read_file(layers, layer=name).to_crs(UTM).plot(ax=ax, **kw)
    except Exception:
        pass
for cl, colour in COL.items():
    part = gdf[gdf.lisa_cluster == cl]
    if len(part):
        part.plot(ax=ax, color=colour, edgecolor="k", linewidth=0.4, markersize=45, zorder=3,
                  label=f"{cl} ({len(part)})")
pad = 3000
xmin, ymin, xmax, ymax = gdf.total_bounds
ax.set_xlim(xmin - pad, xmax + pad); ax.set_ylim(ymin - pad, ymax + pad)
ax.set_title("LISA clusters of land price per m² – Gölbaşı, Ankara")
ax.xaxis.set_major_formatter(lambda v, _: f"{v / 1000:.0f}")
ax.yaxis.set_major_formatter(lambda v, _: f"{v / 1000:.0f}")
ax.set_xlabel("Easting (km, UTM 36N)"); ax.set_ylabel("Northing (km, UTM 36N)")
ax.legend(loc="lower left", fontsize=8)
fig.tight_layout(); fig.savefig(OUT / "fig_lisa_map.png", dpi=200); plt.close(fig)

# interactive map
try:
    import folium
    m = folium.Map(location=[g_out.geometry.y.mean(), g_out.geometry.x.mean()], zoom_start=10, tiles="OpenStreetMap")
    for _, r in g_out.iterrows():
        folium.CircleMarker([r.geometry.y, r.geometry.x], radius=7, color="black", weight=1, fill=True,
                            fill_color=COL[r.lisa_cluster], fill_opacity=0.9,
                            popup=f"#{r.point_id} {r.mahalle}<br>{r.unit_tl_m2:,.0f} TL/m²<br>{r.lisa_cluster} (p={r.lisa_p:.3f})"
                            ).add_to(m)
    m.save(OUT / "lisa_map.html")
except Exception as e:
    print("  (interactive map skipped:", e, ")")

# ----------------------------------------------------------------- 6. summary
print("\n===== MORAN'S I =====")
print(result)
print("Strongest correlations with log price:")
print(corr.head(8).round(3).to_string())
print("\nSaved in outputs/: regression_dataset.csv, data_dictionary.md, moran_results.txt, lisa_points.gpkg,")
print("                   fig_moran_scatter.png, fig_lisa_map.png, lisa_map.html, feature_correlations.csv")
