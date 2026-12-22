"""
Gölbaşı Land Value – GIS & ML decision-support web app (CME434 Final Project, Step 7)

Run locally from the CME34 folder:
    streamlit run app.py

The app is standalone: it only reads files saved by the pipeline (no GEE / Google calls):
    models/best_model.joblib, models/model_info.json, models/reference_profiles.json
    app_data/grid_90m.csv.gz, app_data/grid_meta.json
    outputs/value_points.csv, outputs/regression_dataset.csv, outputs/golbasi_boundary.geojson
    outputs/*.png, outputs/data_dictionary.md, outputs/model_results.csv (optional extras)
"""
from pathlib import Path
import base64
import io
import json

import numpy as np
import pandas as pd
import joblib
import streamlit as st
import folium
from folium.plugins import Fullscreen
from streamlit_folium import st_folium
from scipy.spatial import cKDTree
from pyproj import Transformer
from shapely.geometry import shape, Point
from shapely.prepared import prep
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

# ----------------------------------------------------------------- settings
AUTHORS = ["Souleymane NDOYE (2110205667)", "El Moustapha OVA (2110213629)"]
COURSE = "CME434 Geographic Information Systems · Karabük University · Supervisor: Dr. Öğr. Üyesi Sohaib K. M. Abujayyab"
TITLE = "A GIS and ML-Based Land Parcel Valuation System for Decision Support – Gölbaşı (Ankara)"
FAIR_BAND = 0.15                       # ±15 % = fair price
ZONINGS = ["Tarla", "Villa", "Konut", "Other"]
ZONING_HELP = "Other = Ticari, Bağ & Bahçe or not specified"
UTM = "EPSG:32636"
ROOT = Path(__file__).resolve().parent
DISCLAIMER = (
    "**Disclaimer.** This is a student project for education only. The values are estimates of a machine-learning "
    "model trained on a small number of *asking prices* from publicly visible online listings (Gölbaşı, Nov–Dec 2026). "
    "Asking prices are not sale prices, and the model has a typical error of tens of percent. The results are **not an "
    "official or licensed valuation** and must not be the only basis for buying, selling, lending or tax decisions. "
    "No personal data (seller names, phone numbers, ad URLs) is stored or shown."
)

st.set_page_config(page_title="Gölbaşı Land Value", page_icon="🗺️", layout="wide")

# ----------------------------------------------------------------- look (colours and font: .streamlit/config.toml)
LAKE, WATER, FLOWER, INK = "#0E3B43", "#1F6F7B", "#B4235A", "#14292E"   # Lake Mogan + the yanardöner flower
st.markdown("""<style>
[data-testid="stMainBlockContainer"]{padding-top:3.6rem;padding-bottom:3rem;max-width:1500px}
[data-testid="stMain"] h3{font-weight:700;letter-spacing:-.01em;padding-top:.4rem}
[data-testid="stMain"] h4{font-weight:700;padding-top:.6rem}
/* banner */
.band{display:flex;align-items:center;justify-content:space-between;gap:2rem;background:#0E3B43;color:#fff;
  border-radius:10px;padding:1rem 2rem;margin-bottom:1rem}
.band .t{font-size:1.65rem;line-height:1.22;font-weight:800;letter-spacing:-.015em;max-width:26em;margin:0 0 .6rem;
  text-wrap:balance}
.band .m{font-size:.9rem;line-height:1.5;color:#C6DEE0;margin:0}
.band figure{margin:0;flex:none;text-align:center;font-size:.78rem;color:#C6DEE0}
.band img{height:138px;display:block;margin:0 auto .2rem}
@media (max-width:760px){.band{padding:1rem 1.1rem}.band .t{font-size:1.2rem}.band figure{display:none}}
/* page menu */
.st-key-nav [role="radiogroup"]{gap:2px;width:100%}
.st-key-nav,.st-key-nav [data-testid="stRadio"]{width:100%!important}
.st-key-nav [role="radiogroup"] label{width:100%;padding:.5rem .7rem;border-radius:6px;margin:0;cursor:pointer}
.st-key-nav [role="radiogroup"] label>div>div:first-child:not([data-testid]){display:none}
.st-key-nav [role="radiogroup"] label:hover{background:rgba(127,190,198,.18)}
.st-key-nav [role="radiogroup"] label:has(input:checked){background:#B4235A;color:#fff}
.st-key-nav [role="radiogroup"] label:has(input:checked) p{font-weight:700;color:#fff}
.st-key-nav [role="radiogroup"] label:has(input:focus-visible){outline:2px solid #F7B6CD;outline-offset:1px}
[data-testid="stSidebar"] .brand{font-size:1.6rem;font-weight:800;line-height:1.1;margin:0 0 .6rem}
/* maps, result panel, legend */
[data-testid="stMain"] iframe{border-radius:8px;border:1px solid #C9D8D9}
.st-key-result{background:#EDF3F3;border-radius:8px;padding:1.1rem 1.2rem 1.3rem}
[data-testid="stMetricValue"]{font-weight:700;font-size:1.7rem;font-variant-numeric:tabular-nums}
.st-key-result [data-testid="stMetric"]:first-of-type [data-testid="stMetricValue"]{color:#B4235A}
.leg{display:flex;margin:.1rem 0 .7rem}
.leg div{flex:1;min-width:0;font-size:.78rem;line-height:1.3;font-variant-numeric:tabular-nums}
.leg i{display:block;height:14px;margin-bottom:.25rem}
.leg div:first-child i{border-radius:4px 0 0 4px}.leg div:last-child i{border-radius:0 4px 4px 0}
.legt{font-size:.875rem;font-weight:600;margin:0 0 .3rem}
</style>""", unsafe_allow_html=True)



# ----------------------------------------------------------------- data
@st.cache_resource
def load_model():
    info = json.loads((ROOT / "models/model_info.json").read_text(encoding="utf-8"))
    model = joblib.load(ROOT / "models/best_model.joblib")
    profiles = json.loads((ROOT / "models/reference_profiles.json").read_text(encoding="utf-8"))
    return model, info, profiles


@st.cache_data
def load_data():
    grid = pd.read_csv(ROOT / "app_data/grid_90m.csv.gz")
    meta = json.loads((ROOT / "app_data/grid_meta.json").read_text(encoding="utf-8"))
    listings = pd.read_csv(ROOT / "outputs/value_points.csv")
    reg = pd.read_csv(ROOT / "outputs/regression_dataset.csv")
    boundary = json.loads((ROOT / "outputs/golbasi_boundary.geojson").read_text(encoding="utf-8"))
    return grid, meta, listings, reg, boundary


model0, INFO, PROFILES = load_model()
GRID, META, LISTINGS, REG, BOUNDARY_GJ = load_data()
FEATURES = INFO["features"]
SPATIAL = META["spatial_features"]
RES = META["res_m"]
BOUNDARY = shape(BOUNDARY_GJ["features"][0]["geometry"])
BOUNDARY_P = prep(BOUNDARY)
TO_UTM = Transformer.from_crs("EPSG:4326", UTM, always_xy=True)
TREE = cKDTree(GRID[["x_utm", "y_utm"]].values)
RESID_SD = INFO.get("residual_sd_log", 0.5)

# grid -> image indices
XMIN, YMAX = GRID.x_utm.min(), GRID.y_utm.max()
COL = np.rint((GRID.x_utm - XMIN) / RES).astype(int).values
ROW = np.rint((YMAX - GRID.y_utm) / RES).astype(int).values
H, W = ROW.max() + 1, COL.max() + 1

if "model" not in st.session_state:
    st.session_state.model, st.session_state.model_name = model0, f"{INFO['best_model']} (original)"
if "point" not in st.session_state:
    st.session_state.point = None             # (lat, lon) chosen on the map or by search


# ----------------------------------------------------------------- shared helpers
@st.cache_data
def district_svg():
    """Small map for the banner: the real district outline with every listing coloured by its price per m²."""
    from shapely.ops import transform
    g = transform(TO_UTM.transform, BOUNDARY).simplify(150)
    x0, y0, x1, y1 = g.bounds
    k = 300 / (y1 - y0)
    parts = list(getattr(g, "geoms", [g]))
    path = "".join("M" + "L".join(f"{(x - x0) * k:.1f},{(y1 - y) * k:.1f}" for x, y in p.exterior.coords) + "Z"
                   for p in parts)
    ramp = ["#FFF3D6", "#FFD0A6", "#FF9E8F", "#F4699B", "#D92E77"]
    df = LISTINGS.sort_values("unit_tl_m2")
    cls = np.minimum((df.unit_tl_m2.rank(pct=True) * 5).astype(int), 4)
    xs, ys = TO_UTM.transform(df.longitude.values, df.latitude.values)
    dots = "".join(f"<circle cx='{(x - x0) * k:.1f}' cy='{(y1 - y) * k:.1f}' r='4.2' fill='{ramp[c]}'/>"
                   for x, y, c, la, lo in zip(xs, ys, cls, df.latitude, df.longitude)
                   if BOUNDARY_P.contains(Point(lo, la)))
    svg = (f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='-3 -3 {(x1 - x0) * k + 6:.0f} 306'>"
           f"<path d='{path}' fill='#1C5C67' stroke='#8FC3CA' stroke-width='2'/>{dots}</svg>")
    return "data:image/svg+xml;base64," + base64.b64encode(svg.encode()).decode()


def header():
    course, uni, sup = COURSE.split(" · ")
    st.markdown(f"<div class='band'><div><p class='t'>{TITLE}</p><p class='m'>{' and '.join(AUTHORS)}</p>"
                f"<p class='m'>{course}, {uni}</p><p class='m'>{sup}</p></div>"
                f"<figure><img src='{district_svg()}' alt='Map of Gölbaşı district with the listings'>"
                f"Land listings, pale to pink = low to high price</figure></div>", unsafe_allow_html=True)


def legend(title, cols, labels):
    cells = "".join(f"<div><i style='background:{c}'></i>{l}</div>" for c, l in zip(cols, labels))
    st.markdown(f"<p class='legt'>{title}</p><div class='leg'>{cells}</div>", unsafe_allow_html=True)


def footer():
    st.divider()
    st.caption(DISCLAIMER)
    st.caption(f"Prepared by {' and '.join(AUTHORS)} — {COURSE}")


def parcel_settings():
    """Sidebar: the parcel / scenario used for the map, click-for-value and fair-price check."""
    st.sidebar.markdown("### Parcel / scenario")
    zoning = st.sidebar.selectbox("Zoning (imar)", ZONINGS, help=ZONING_HELP)
    area = st.sidebar.number_input("Parcel area (m²)", 50, 200_000, 1000, step=50)
    prof = PROFILES[zoning]
    manual = st.sidebar.checkbox("Set KAKS / Gabari myself", False,
                                 help="Off = the most common values of this zoning in the listings are used")
    kaks = st.sidebar.number_input("KAKS / emsal", 0.0, 5.0, float(round(prof.get("kaks_emsal", 0.3), 2)), 0.05,
                                   disabled=not manual)
    gabari = st.sidebar.number_input("Gabari (m)", 0.0, 60.0, float(round(prof.get("gabari", 6.5), 1)), 0.5,
                                     disabled=not manual)
    hisseli = st.sidebar.checkbox("Shared title (hisseli tapu)", bool(prof.get("is_hisseli", 0)))
    owner = st.sidebar.checkbox("Sold by owner (sahibinden)", bool(prof.get("from_owner", 0)))
    p = dict(prof)
    p["log_m2"] = float(np.log(area))
    p["is_hisseli"], p["from_owner"] = float(hisseli), float(owner)
    if manual:
        p.update(kaks_emsal=kaks, gabari=gabari, kaks_emsal_missing=0.0, gabari_missing=0.0)
    st.sidebar.caption(f"Model in use: **{st.session_state.model_name}**")
    return zoning, area, {k: v for k, v in p.items() if k in FEATURES}


def predict(spatial_df, parcel, model=None):
    model = model or st.session_state.model
    X = pd.DataFrame({c: (spatial_df[c].values if c in spatial_df else np.full(len(spatial_df), parcel[c]))
                      for c in FEATURES})
    return np.exp(model.predict(X))


@st.cache_data(max_entries=16, show_spinner="Computing the value map …")
def base_values(parcel_items):
    return predict(GRID, dict(parcel_items), model0)


def scenario_values(parcel):
    if st.session_state.model is model0:
        return base_values(tuple(sorted(parcel.items())))
    return predict(GRID, parcel)


def to_image(values):
    img = np.full((H, W), np.nan, np.float32)
    img[ROW, COL] = values
    return img


def classes(kind, values):
    if kind == "index":
        breaks = [0, 50, 75, 90, 110, 150, 200, 1e9]
        cmap = plt.get_cmap("RdYlBu_r")
        cols = [matplotlib.colors.to_hex(cmap(t)) for t in np.linspace(0.05, 0.95, 7)]
        labels = ["< 50", "50–75", "75–90", "90–110", "110–150", "150–200", "> 200"]
    else:
        q = np.nanpercentile(values, [0, 10, 25, 50, 75, 90, 97, 100])
        breaks = list(np.unique(np.round(q, -1)))
        cmap = plt.get_cmap("magma_r")
        cols = [matplotlib.colors.to_hex(cmap(t)) for t in np.linspace(0.05, 0.95, len(breaks) - 1)]
        labels = [f"{breaks[i]:,.0f}–{breaks[i + 1]:,.0f}" for i in range(len(breaks) - 1)]
    return breaks, cols, labels


def overlay_png(img, breaks, cols):
    """Colour the UTM image, re-project to Web Mercator and return (data-url, lat/lon bounds)."""
    import rasterio
    from rasterio.transform import from_origin
    from rasterio.warp import calculate_default_transform, reproject, Resampling
    src_t = from_origin(XMIN - RES / 2, YMAX + RES / 2, RES, RES)
    left, top = XMIN - RES / 2, YMAX + RES / 2
    right, bottom = left + W * RES, top - H * RES
    dst_t, dw, dh = calculate_default_transform(UTM, "EPSG:3857", W, H, left, bottom, right, top)
    dst = np.full((dh, dw), np.nan, np.float32)
    reproject(img, dst, src_transform=src_t, src_crs=UTM, dst_transform=dst_t, dst_crs="EPSG:3857",
              resampling=Resampling.nearest, src_nodata=np.nan, dst_nodata=np.nan)
    k = np.clip(np.digitize(dst, breaks[1:-1]), 0, len(cols) - 1)
    rgba = np.zeros((dh, dw, 4), np.uint8)
    lut = np.array([[int(c[i:i + 2], 16) for i in (1, 3, 5)] for c in cols], np.uint8)
    rgba[..., :3] = lut[k]
    rgba[..., 3] = np.where(np.isfinite(dst), 190, 0)
    buf = io.BytesIO()
    Image.fromarray(rgba).save(buf, format="PNG")
    to_ll = Transformer.from_crs("EPSG:3857", "EPSG:4326", always_xy=True)
    lon0, lat1 = to_ll.transform(dst_t.c, dst_t.f)
    lon1, lat0 = to_ll.transform(dst_t.c + dw * dst_t.a, dst_t.f + dh * dst_t.e)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode(), [[lat0, lon0], [lat1, lon1]]


def cell_at(lat, lon):
    """Spatial features of the 90 m cell at a location, or None outside the district."""
    if not BOUNDARY_P.contains(Point(lon, lat)):
        return None
    x, y = TO_UTM.transform(lon, lat)
    d, i = TREE.query([x, y])
    if d > RES * 1.5:
        return None
    return GRID.iloc[[i]].reset_index(drop=True)


def base_map(center=None, zoom=10):
    c = center or [BOUNDARY.centroid.y, BOUNDARY.centroid.x]
    m = folium.Map(location=c, zoom_start=zoom, tiles=None, control_scale=True)
    folium.TileLayer("OpenStreetMap", name="Street map", opacity=0.6).add_to(m)
    folium.GeoJson(BOUNDARY_GJ, name="Gölbaşı boundary",
                   style_function=lambda _: {"color": LAKE, "weight": 2.5, "fill": False}).add_to(m)
    Fullscreen().add_to(m)
    return m


def tl(v):
    return f"{v:,.0f} TL"


MAHALLE = (LISTINGS.groupby("mahalle")[["latitude", "longitude"]].median().sort_index()
           if "mahalle" in LISTINGS else pd.DataFrame())


# ----------------------------------------------------------------- pages
def page_map(zoning, area, parcel):
    header()
    st.subheader("Value map and price index")
    vals = scenario_values(parcel)
    med = float(np.nanmedian(vals))

    c1, c2, c4, c3 = st.columns([1.8, .9, 1, 1.05])
    kind = c1.radio("Show", ["Value (TL/m²)", "Price index (median = 100)"], horizontal=True)
    show_pts = c1.checkbox("Show listings", True)
    mh = c2.selectbox("Search a mahalle", ["—"] + list(MAHALLE.index))
    coords = c4.text_input("Or type coordinates (lat, lon)", placeholder="39.79, 32.80")
    c3.metric("Median of this map", f"{med:,.0f} TL/m²", help=f"{zoning}, {area:,} m² parcel")

    center, zoom = None, 10
    if coords.strip():
        try:
            la, lo = [float(v) for v in coords.replace(";", ",").split(",")[:2]]
            st.session_state.point, center, zoom = (la, lo), [la, lo], 14
        except ValueError:
            st.warning("Write coordinates as: latitude, longitude (e.g. 39.79, 32.80)")
    elif mh != "—":
        la, lo = MAHALLE.loc[mh, ["latitude", "longitude"]]
        st.session_state.point, center, zoom = (float(la), float(lo)), [float(la), float(lo)], 13

    plot = vals / med * 100 if kind.startswith("Price") else vals
    breaks, cols, labels = classes("index" if kind.startswith("Price") else "value", plot)
    picked = st.pills("Value-class filter: show only these classes (none selected = all)", labels, selection_mode="multi",
                            help="Hide every cell that is not in the selected value classes")
    shown = plot
    if picked:
        k = np.clip(np.digitize(plot, breaks[1:-1]), 0, len(cols) - 1)
        keep = np.isin(k, [labels.index(s) for s in picked])
        shown = np.where(keep, plot, np.nan)
        st.caption(f"Selected classes cover {keep.mean():.0%} of the district "
                   f"(about {keep.sum() * RES * RES / 1e6:,.0f} km²).")
    url, bounds = overlay_png(to_image(shown), breaks, cols)
    m = base_map(center, zoom)
    folium.raster_layers.ImageOverlay(url, bounds=bounds, name=kind, opacity=0.85).add_to(m)
    if show_pts:
        fg = folium.FeatureGroup("Listings (asking prices)")
        for r in LISTINGS.itertuples():
            folium.CircleMarker([r.latitude, r.longitude], radius=4, color="white", weight=1, fill=True,
                                fill_color=LAKE, fill_opacity=0.8,
                                tooltip=f"{r.mahalle}: {r.unit_tl_m2:,.0f} TL/m² · {r.imar_durumu} · {r.m2:,.0f} m²"
                                ).add_to(fg)
        fg.add_to(m)
    if st.session_state.point:
        folium.Marker(st.session_state.point, icon=folium.Icon(color="red", icon="map-marker")).add_to(m)
    folium.LayerControl(collapsed=True).add_to(m)

    left, right = st.columns([2.3, 1])
    with left:
        unit = "index" if kind.startswith("Price") else "TL/m²"
        legend(f"Legend ({unit})", cols, labels)
        out = st_folium(m, height=620, use_container_width=True, returned_objects=["last_clicked"], key="valuemap")
    if out and out.get("last_clicked"):
        p = (out["last_clicked"]["lat"], out["last_clicked"]["lng"])
        if p != st.session_state.get("last_click"):
            st.session_state.last_click = st.session_state.point = p
            st.rerun()
    with right, st.container(key="result"):
        st.markdown("#### Selected point")
        if not st.session_state.point:
            st.info("Click anywhere inside the district outline, or search a mahalle / coordinates.")
        else:
            la, lo = st.session_state.point
            cell = cell_at(la, lo)
            st.caption(f"Location: {la:.5f}, {lo:.5f}")
            if cell is None:
                st.warning("This point is outside the Gölbaşı district (or on a lake). Pick a point inside the boundary.")
            else:
                v = float(predict(cell, parcel)[0])
                lo68, hi68 = v * np.exp(-RESID_SD), v * np.exp(RESID_SD)
                st.metric(f"Estimated value ({zoning}, {area:,} m²)", f"{v:,.0f} TL/m²")
                st.metric("Estimated total price", tl(v * area))
                st.metric("Price index (median = 100)", f"{v / med * 100:.0f}")
                st.caption(f"Typical range (±1 model error): {lo68:,.0f} – {hi68:,.0f} TL/m²")
                with st.expander("Location features of this cell"):
                    show = cell[SPATIAL].T.rename(columns={0: "value"})
                    st.dataframe(show.style.format("{:,.2f}"), width="stretch")
                d = np.hypot(LISTINGS.latitude - la, (LISTINGS.longitude - lo) * np.cos(np.radians(la))) * 111_000
                near = LISTINGS.assign(distance_km=(d / 1000).round(2)).nsmallest(3, "distance_km")
                st.markdown("**Nearest listings**")
                st.dataframe(near[["mahalle", "unit_tl_m2", "distance_km", "imar_durumu", "m2"]].rename(
                             columns={"unit_tl_m2": "TL/m²", "distance_km": "km", "imar_durumu": "zoning", "m2": "m²"}),
                             hide_index=True, width="stretch",
                             column_config={"TL/m²": st.column_config.NumberColumn(format="%.0f")})

    st.markdown("#### Download this scenario")
    g = GRID[["lon", "lat", "x_utm", "y_utm"]].assign(value_tl_m2=np.round(vals, 0),
                                                     price_index=np.round(vals / med * 100, 1))
    d1, d2 = st.columns(2)
    d1.download_button("Scenario grid (CSV, 90 m)", g.to_csv(index=False).encode(),
                       f"golbasi_value_{zoning}_{area}m2.csv", "text/csv")
    d2.download_button("Scenario map (GeoTIFF, 90 m, EPSG:32636)", geotiff_bytes(to_image(vals)),
                       f"golbasi_value_{zoning}_{area}m2.tif", "image/tiff")
    footer()


def geotiff_bytes(img):
    import rasterio
    from rasterio.transform import from_origin
    prof = dict(driver="GTiff", height=H, width=W, count=1, dtype="float32", crs=UTM, nodata=np.nan,
                transform=from_origin(XMIN - RES / 2, YMAX + RES / 2, RES, RES), compress="deflate")
    with rasterio.MemoryFile() as mf:
        with mf.open(**prof) as dst:
            dst.write(img.astype(np.float32), 1)
        return mf.read()


def page_fair(zoning, area, parcel):
    header()
    st.subheader("Fair-price check")
    st.write(f"Compare an asking price with the model estimate. A price within **±{FAIR_BAND:.0%}** of the "
             "estimate is called *fair*. Parcel type and size come from the sidebar.")
    c1, c2 = st.columns(2)
    with c1:
        how = st.radio("Location", ["Point selected on the map", "Mahalle", "Coordinates"], horizontal=True,
                       index=0 if st.session_state.point else 1)
        la = lo = None
        if how == "Mahalle" and len(MAHALLE):
            mh = st.selectbox("Mahalle", list(MAHALLE.index))
            la, lo = map(float, MAHALLE.loc[mh, ["latitude", "longitude"]])
        elif how == "Coordinates":
            la = st.number_input("Latitude", 39.0, 40.5, 39.79, 0.001, format="%.5f")
            lo = st.number_input("Longitude", 32.0, 33.5, 32.80, 0.001, format="%.5f")
        else:
            if not st.session_state.point:
                st.info("No point selected yet. Click on the Value map page first, or choose Mahalle / Coordinates.")
            else:
                la, lo = st.session_state.point
                st.caption(f"Selected point: {la:.5f}, {lo:.5f}")
    with c2:
        asking = st.number_input("Asking price (TL, total)", 0, 2_000_000_000, 2_500_000, step=50_000)
    if la is None:
        footer()
        return
    cell = cell_at(la, lo)
    if cell is None:
        st.warning("This location is outside the Gölbaşı district.")
        footer()
        return
    est = float(predict(cell, parcel)[0])
    est_total = est * area
    diff = asking / est_total - 1 if est_total else np.nan
    a, b, c = st.columns(3)
    a.metric("Estimated value", tl(est_total), f"{est:,.0f} TL/m²", delta_color="off")
    b.metric("Asking price", tl(asking), f"{asking / area:,.0f} TL/m²", delta_color="off")
    c.metric("Difference", f"{diff:+.0%}")
    if abs(diff) <= FAIR_BAND:
        st.success(f"**Fair** – the asking price is within ±{FAIR_BAND:.0%} of the estimate.")
    elif diff > 0:
        st.error(f"**Above the estimate** by {diff:.0%} – possibly overpriced. Check what justifies it "
                 "(view, road frontage, permits, infrastructure).")
    else:
        st.warning(f"**Below the estimate** by {-diff:.0%} – possibly a bargain, or there is a reason "
                   "(shared title, no access, legal issues). Check carefully.")
    fig, ax = plt.subplots(figsize=(11, 1.9))
    ax.barh(0, est_total * (np.exp(RESID_SD) - np.exp(-RESID_SD)), left=est_total * np.exp(-RESID_SD), height=0.5,
            color="#D6E4E5", label="typical model error")
    ax.barh(0, est_total * 2 * FAIR_BAND, left=est_total * (1 - FAIR_BAND), height=0.5, color="#6FB0B9",
            label="fair band ±15 %")
    ax.plot([est_total] * 2, [-0.36, 0.36], color=LAKE, lw=3, label="estimate")
    ax.plot([asking] * 2, [-0.36, 0.36], color=FLOWER, lw=3, label="asking price")
    ax.set_ylim(-0.45, 0.45); ax.set_yticks([]); ax.spines[["left", "right", "top"]].set_visible(False)
    ax.spines["bottom"].set_color("#9FB6B8"); ax.tick_params(colors=INK, labelsize=9)
    ax.legend(fontsize=9, ncol=4, loc="lower left", bbox_to_anchor=(0, 1.0), frameon=False, borderaxespad=0)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v / 1e6:.1f} M")
    ax.set_xlabel("Total price (TL)", color=INK, fontsize=9)
    fig.tight_layout()
    st.pyplot(fig, width="stretch")
    plt.close(fig)
    st.caption(f"Note: the model's typical error ({np.exp(RESID_SD) - 1:.0%}) is larger than the ±15 % band, "
               "so treat the verdict as a first indication, not a final judgement.")
    footer()


def page_listings():
    header()
    st.subheader("Listings – search and filters")
    df = LISTINGS.copy()
    c1, c2, c3, c4 = st.columns(4)
    imars = c1.multiselect("Zoning", sorted(df.imar_durumu.dropna().unique()))
    mhs = c2.multiselect("Mahalle", sorted(df.mahalle.dropna().unique()))
    lo_p, hi_p = float(df.unit_tl_m2.min()), float(df.unit_tl_m2.max())
    pr = c3.slider("Price (TL/m²)", lo_p, hi_p, (lo_p, hi_p), step=50.0)
    lo_a, hi_a = float(df.m2.min()), float(df.m2.max())
    ar = c4.slider("Area (m²)", lo_a, hi_a, (lo_a, hi_a), step=50.0)
    text = st.text_input("Search (mahalle, zoning, title type …)")
    if imars:
        df = df[df.imar_durumu.isin(imars)]
    if mhs:
        df = df[df.mahalle.isin(mhs)]
    df = df[df.unit_tl_m2.between(*pr) & df.m2.between(*ar)]
    if text.strip():
        t = text.strip().lower()
        df = df[df.astype(str).apply(lambda r: t in " ".join(r).lower(), axis=1)]
    st.caption(f"{len(df)} of {len(LISTINGS)} listings · median {df.unit_tl_m2.median():,.0f} TL/m²"
               if len(df) else "No listings match the filters.")
    if len(df):
        m = base_map()
        cmap = plt.get_cmap("magma_r")
        lv = np.log(df.unit_tl_m2)
        norm = (lv - np.log(LISTINGS.unit_tl_m2).min()) / np.ptp(np.log(LISTINGS.unit_tl_m2))
        for r, t in zip(df.itertuples(), norm):
            folium.CircleMarker([r.latitude, r.longitude], radius=6, color="black", weight=1, fill=True,
                                fill_color=matplotlib.colors.to_hex(cmap(float(t))), fill_opacity=0.9,
                                popup=f"<b>{r.mahalle}</b><br>{r.unit_tl_m2:,.0f} TL/m²<br>{r.fiyat_tl:,.0f} TL · "
                                      f"{r.m2:,.0f} m²<br>{r.imar_durumu} · {r.tapu_durumu}").add_to(m)
        st_folium(m, height=450, use_container_width=True, returned_objects=[], key="listmap")
        cols = [c for c in ["point_id", "mahalle", "imar_durumu", "m2", "fiyat_tl", "unit_tl_m2", "kaks_emsal",
                            "gabari", "tapu_durumu", "kimden", "ilan_tarihi", "latitude", "longitude"] if c in df]
        st.dataframe(df[cols], hide_index=True, width="stretch")
        st.download_button("Download filtered listings (CSV)", df[cols].to_csv(index=False).encode(),
                           "golbasi_listings_filtered.csv", "text/csv")
    footer()


# ---- budget search, best value and "new facility" scenarios
ACCESS_COLS = ["dist_ankara_centre_m", "dist_golbasi_centre_m", "dist_main_road_m", "dist_health_m",
               "dist_school_m", "dist_shop_m"]
# access score 0–100: average rank of the cell among all cells (closer = better)
ACCESS = (1 - GRID[ACCESS_COLS].rank(pct=True)).mean(axis=1).values * 100

FACILITIES = {
    "Hospital / health centre": {"dist": ["dist_health_m"], "service": True},
    "School": {"dist": ["dist_school_m"], "service": True},
    "Shop / market": {"dist": ["dist_shop_m"], "service": True},
    "New main-road access": {"dist": ["dist_main_road_m"], "service": False},
    "Metro station (proxy)": {"dist": ["dist_main_road_m", "dist_shop_m"], "service": True},
}


def choose_location(key):
    """Location picker used on the scenario page: selected map point, mahalle or coordinates."""
    how = st.radio("Location", ["Point selected on the map", "Mahalle", "Coordinates"], horizontal=True,
                   key=f"{key}_how")
    if how == "Mahalle" and len(MAHALLE):
        mh = st.selectbox("Mahalle", list(MAHALLE.index), key=f"{key}_mh")
        return tuple(map(float, MAHALLE.loc[mh, ["latitude", "longitude"]]))
    if how == "Coordinates":
        la = st.number_input("Latitude", 39.0, 40.5, 39.79, 0.001, format="%.5f", key=f"{key}_la")
        lo = st.number_input("Longitude", 32.0, 33.5, 32.80, 0.001, format="%.5f", key=f"{key}_lo")
        return la, lo
    if not st.session_state.point:
        st.info("No point selected yet – click on the Value map page first, or choose Mahalle / Coordinates.")
        return None
    st.caption(f"Selected point: {st.session_state.point[0]:.5f}, {st.session_state.point[1]:.5f}")
    return st.session_state.point


def nearest_mahalle(la, lo):
    if not len(MAHALLE):
        return "–"
    d = np.hypot(MAHALLE.latitude - la, (MAHALLE.longitude - lo) * np.cos(np.radians(la)))
    return d.idxmin()


def spread_top(order, n=10, min_dist=1500):
    """Pick the n best cells, at least min_dist metres apart (so the list is not 10 neighbouring cells)."""
    chosen = []
    xs, ys = GRID.x_utm.values, GRID.y_utm.values
    for i in order:
        if all(np.hypot(xs[i] - xs[j], ys[i] - ys[j]) >= min_dist for j in chosen):
            chosen.append(i)
            if len(chosen) == n:
                break
    return chosen


def tab_budget(zoning, area, parcel, vals, med):
    st.write(f"Find where a **{zoning} parcel of {area:,} m²** (sidebar) fits your budget, and which affordable "
             "places have the best access to the city and services for their price.")
    c1, c2 = st.columns([1, 2])
    with c1:
        budget = st.number_input("Total budget (TL)", 50_000, 2_000_000_000, 1_500_000, step=100_000)
        max_unit = budget / area
        st.metric("Maximum price per m²", f"{max_unit:,.0f} TL/m²")
    with c2:
        st.markdown("**Optional conditions (km, 0 = no limit)**")
        a, b, c, d = st.columns(4)
        lim = {"dist_ankara_centre_m": a.number_input("to Ankara centre", 0.0, 80.0, 0.0, 1.0),
               "dist_main_road_m": b.number_input("to a main road", 0.0, 10.0, 0.0, 0.5),
               "dist_health_m": c.number_input("to health facility", 0.0, 60.0, 0.0, 1.0),
               "dist_school_m": d.number_input("to a school", 0.0, 30.0, 0.0, 1.0)}
    ok = np.isfinite(vals) & (vals <= max_unit)
    for col, km in lim.items():
        if km > 0:
            ok &= GRID[col].values <= km * 1000
    n_ok = int(ok.sum())
    st.caption(f"**{n_ok:,}** of {len(vals):,} cells fit the budget and conditions "
               f"(about {n_ok * RES * RES / 1e6:,.0f} km², {n_ok / len(vals):.0%} of the district).")
    if not n_ok:
        st.warning("Nothing fits. Increase the budget, reduce the parcel area in the sidebar or relax the conditions.")
        return
    score = np.where(ok, ACCESS / (vals / med), -np.inf)       # access per unit of price
    top = spread_top(np.argsort(-score)[:20_000])
    best = pd.DataFrame({
        "rank": range(1, len(top) + 1),
        "nearest mahalle": [nearest_mahalle(GRID.lat.values[i], GRID.lon.values[i]) for i in top],
        "lat": GRID.lat.values[top].round(5), "lon": GRID.lon.values[top].round(5),
        "TL/m²": vals[top].round(0), "total price (TL)": (vals[top] * area).round(-3),
        "access score (0–100)": ACCESS[top].round(0),
        "Ankara centre (km)": (GRID.dist_ankara_centre_m.values[top] / 1000).round(1),
        "main road (km)": (GRID.dist_main_road_m.values[top] / 1000).round(1),
        "health (km)": (GRID.dist_health_m.values[top] / 1000).round(1)})

    breaks, cols, labels = classes("value", vals)
    url, bounds = overlay_png(to_image(np.where(ok, vals, np.nan)), breaks, cols)
    m = base_map()
    folium.raster_layers.ImageOverlay(url, bounds=bounds, name="Affordable cells", opacity=0.85).add_to(m)
    for r in best.itertuples():
        folium.Marker([r.lat, r.lon], tooltip=f"#{r.rank} {r._2}: {r._5:,.0f} TL/m²",
                      icon=folium.DivIcon(html=f"<div style='background:#0E3B43;color:white;border-radius:50%;"
                                               f"width:22px;height:22px;text-align:center;font-weight:bold;"
                                               f"line-height:22px;border:2px solid white'>{r.rank}</div>")).add_to(m)
    st_folium(m, height=520, use_container_width=True, returned_objects=[], key="budgetmap")
    st.markdown("#### Best-value places within the budget")
    st.caption("Best value = highest access score for the price (access score ÷ price index). The access score "
               "ranks every cell by its distance to Ankara and Gölbaşı centres, main roads, health facilities, "
               "schools and shops. The 10 places are at least 1.5 km apart.")
    st.dataframe(best, hide_index=True, width="stretch")
    c1, c2, c3 = st.columns([1, 1, 1.4])
    pick = c1.selectbox("Use place", best["rank"], format_func=lambda r: f"#{r}")
    if c2.button("Select it (map & fair-price check)"):
        r = best[best["rank"] == pick].iloc[0]
        st.session_state.point = (float(r.lat), float(r.lon))
        st.success("Selected. Open the Value map or Fair-price check page to see it.")
    g = GRID.loc[ok, ["lon", "lat"]].assign(value_tl_m2=vals[ok].round(0), access_score=ACCESS[ok].round(0))
    c3.download_button("Affordable cells (CSV)", g.to_csv(index=False).encode(),
                       f"golbasi_affordable_{int(budget)}TL_{area}m2.csv", "text/csv")


def tab_scenario(zoning, area, parcel, vals, med):
    st.write("What happens to land values if something new is built? Pick a facility and a location; the app "
             "recalculates the distance features of every cell and predicts the map again with the same model.")
    c1, c2 = st.columns([1, 1.4])
    with c1:
        kind = st.selectbox("New facility", list(FACILITIES) + ["Park"])
    with c2:
        loc = choose_location("scen")
    if kind == "Park":
        st.info("Our model has no park variable (we did not use distance to parks, see the report), so a park "
                "cannot change the prediction. Choose another facility.")
        return
    if loc is None:
        return
    la, lo = loc
    if cell_at(la, lo) is None:
        st.warning("This location is outside the Gölbaşı district.")
        return
    spec = FACILITIES[kind]
    x, y = TO_UTM.transform(lo, la)
    d = np.hypot(GRID.x_utm.values - x, GRID.y_utm.values - y)
    new = GRID.copy()
    for col in spec["dist"]:
        new[col] = np.minimum(new[col].values, d)
    if spec["service"] and "n_services_2km" in new:
        new["n_services_2km"] = new["n_services_2km"].values + (d <= 2000)
    after = predict(new, parcel)
    chg = (after / vals - 1) * 100
    moved = np.abs(chg) >= 1
    i0 = int(np.argmin(d))
    a, b, c, e = st.columns(4)
    a.metric("Value at the site", f"{after[i0]:,.0f} TL/m²", f"{chg[i0]:+.1f} %")
    b.metric("Cells that change ≥ 1 %", f"{moved.sum():,}", f"{moved.sum() * RES * RES / 1e6:,.1f} km²",
             delta_color="off")
    c.metric("Median change there", f"{np.median(chg[moved]):+.1f} %" if moved.any() else "0 %")
    e.metric("New district median", f"{np.nanmedian(after):,.0f} TL/m²", f"{np.nanmedian(after) - med:+,.0f}",
             delta_color="off")
    if kind.startswith("Metro"):
        st.caption("Metro station (proxy): our features have no rail variable, so a station is treated as a new "
                   "main-road access point plus a shopping/service hub (shops open around stations).")
    breaks = [-1e9, -10, -2, 2, 10, 25, 50, 1e9]
    cols = ["#2166ac", "#92c5de", "#f7f7f7", "#fddbc7", "#f4a582", "#d6604d", "#b2182b"]
    labels = ["< −10 %", "−10 to −2 %", "±2 %", "+2 to +10 %", "+10 to +25 %", "+25 to +50 %", "> +50 %"]
    url, bounds = overlay_png(to_image(np.where(moved, chg, np.nan)), breaks, cols)
    m = base_map([la, lo], 11)
    folium.raster_layers.ImageOverlay(url, bounds=bounds, name="Change in value", opacity=0.85).add_to(m)
    folium.Marker([la, lo], tooltip=kind, icon=folium.Icon(color="green", icon="plus")).add_to(m)
    legend("Change in value (%)", cols, labels)
    st_folium(m, height=520, use_container_width=True, returned_objects=[], key="scenmap")
    st.caption("Tree models change in steps, so the effect is not perfectly smooth, and a facility far from "
               "everything can have almost no effect. These are model scenarios, not forecasts.")
    g = GRID[["lon", "lat"]].assign(before_tl_m2=vals.round(0), after_tl_m2=after.round(0), change_pct=chg.round(1))
    st.download_button("Scenario result (CSV)", g[moved].to_csv(index=False).encode(),
                       "golbasi_facility_scenario.csv", "text/csv")


def page_search(zoning, area, parcel):
    header()
    st.subheader("Budget search, best value and scenarios")
    vals = scenario_values(parcel)
    med = float(np.nanmedian(vals))
    t1, t2 = st.tabs(["Budget & best-value search", "New facility scenario"])
    with t1:
        tab_budget(zoning, area, parcel, vals, med)
    with t2:
        tab_scenario(zoning, area, parcel, vals, med)
    footer()


# ---- vector downloads (no extra packages: the shapefile is written by hand)
def shapefile_zip(df, name):
    """Point shapefile (.shp/.shx/.dbf/.prj/.cpg, WGS 84) of a table with latitude/longitude, as zip bytes."""
    import struct
    import zipfile
    df = df.reset_index(drop=True)
    n = len(df)
    xs, ys = df.longitude.astype(float).values, df.latitude.astype(float).values
    bbox = (xs.min(), ys.min(), xs.max(), ys.max())

    def _hdr(length_words):
        return (struct.pack(">7i", 9994, 0, 0, 0, 0, 0, length_words) +
                struct.pack("<2i4d4d", 1000, 1, *bbox, 0, 0, 0, 0))
    shp = io.BytesIO(); shx = io.BytesIO()
    shp.write(_hdr(50 + n * 14)); shx.write(_hdr(50 + n * 4))
    for i, (x, y) in enumerate(zip(xs, ys)):
        shx.write(struct.pack(">2i", 50 + i * 14, 10))
        shp.write(struct.pack(">2i", i + 1, 10) + struct.pack("<i2d", 1, x, y))
    fields = []
    for c in df.columns:
        fname = c[:10].encode("ascii", "ignore")
        if pd.api.types.is_numeric_dtype(df[c]):
            fields.append((c, fname, "N", 18, 4))
        else:
            w = max(1, min(254, int(df[c].astype(str).str.encode("utf-8").str.len().max())))
            fields.append((c, fname, "C", w, 0))
    dbf = io.BytesIO()
    rec_len = 1 + sum(f[3] for f in fields)
    dbf.write(struct.pack("<4BIHH20x", 3, 126, 12, 20, n, 33 + 32 * len(fields), rec_len))
    for _, fname, typ, w, dec in fields:
        dbf.write(struct.pack("<11sc4xBB14x", fname, typ.encode(), w, dec))
    dbf.write(b"\r")
    for r in df.itertuples(index=False):
        dbf.write(b" ")
        for v, (_, _, typ, w, dec) in zip(r, fields):
            if typ == "N":
                s = "" if pd.isna(v) else f"{float(v):.{dec}f}"
                dbf.write(s.rjust(w)[:w].encode("ascii"))
            else:
                b = ("" if pd.isna(v) else str(v)).encode("utf-8")[:w]
                dbf.write(b.ljust(w))
    dbf.write(b"\x1a")
    prj = ('GEOGCS["GCS_WGS_1984",DATUM["D_WGS_1984",SPHEROID["WGS_1984",6378137.0,298.257223563]],'
           'PRIMEM["Greenwich",0.0],UNIT["Degree",0.0174532925199433]]')
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr(f"{name}.shp", shp.getvalue()); z.writestr(f"{name}.shx", shx.getvalue())
        z.writestr(f"{name}.dbf", dbf.getvalue()); z.writestr(f"{name}.prj", prj)
        z.writestr(f"{name}.cpg", "UTF-8")
    return out.getvalue()


def geojson_bytes(df):
    feats = [{"type": "Feature", "geometry": {"type": "Point", "coordinates": [float(r.longitude), float(r.latitude)]},
              "properties": {k: (None if pd.isna(v) else (v.item() if hasattr(v, "item") else v))
                             for k, v in r._asdict().items()}} for r in df.itertuples(index=False)]
    return json.dumps({"type": "FeatureCollection", "features": feats}, ensure_ascii=False).encode("utf-8")


def read_geojson(up):
    """GeoJSON upload -> table with latitude/longitude (polygon centroid, and m² from the polygon if missing)."""
    from shapely.ops import transform
    gj = json.load(up)
    feats = gj.get("features") if gj.get("type") == "FeatureCollection" else [gj]
    rows = []
    for f in feats or []:
        p = dict(f.get("properties") or {})
        if f.get("geometry"):
            g = shape(f["geometry"])
            if not g.is_empty:
                c = g if g.geom_type == "Point" else g.representative_point()
                if p.get("latitude") in (None, ""):
                    p["latitude"], p["longitude"] = c.y, c.x
                if g.geom_type in ("Polygon", "MultiPolygon") and p.get("m2") in (None, ""):
                    p["m2"] = round(transform(TO_UTM.transform, g).area, 1)
        rows.append(p)
    return pd.DataFrame(rows)


# ---- upload / validate / retrain
REQUIRED = ["latitude", "longitude", "fiyat_tl", "m2", "imar_durumu"]
OPTIONAL = ["kaks_emsal", "gabari", "tapu_durumu", "kimden", "ilan_tarihi", "mahalle"]


def validate(df):
    df = df.copy()
    df.columns = [c.strip().lower() for c in df.columns]
    missing = [c for c in REQUIRED if c not in df]
    if missing:
        return None, f"Missing required columns: {', '.join(missing)}"
    for c in OPTIONAL:
        if c not in df:
            df[c] = np.nan
    for c in ["latitude", "longitude", "fiyat_tl", "m2"]:
        df[c] = pd.to_numeric(df[c].astype(str).str.replace(r"[^\d.\-]", "", regex=True), errors="coerce")
    problems = []
    for r in df.itertuples():
        p = []
        if not all(np.isfinite([r.latitude, r.longitude, r.fiyat_tl, r.m2])):
            p.append("missing / non-numeric value")
        else:
            if r.fiyat_tl <= 0 or r.m2 <= 0:
                p.append("price and m² must be > 0")
            elif not 50 <= r.fiyat_tl / r.m2 <= 100_000:
                p.append("price per m² outside 50–100,000 TL")
            if not BOUNDARY_P.contains(Point(r.longitude, r.latitude)):
                p.append("location outside Gölbaşı")
        problems.append("; ".join(p))
    df["problem"] = problems
    dup = df.duplicated(["latitude", "longitude", "fiyat_tl", "m2"], keep="first")
    df.loc[dup & (df.problem == ""), "problem"] = "duplicate row"
    df["valid"] = df.problem == ""
    return df, None


def listing_features(df):
    """Same listing features as 04_dataset_moran.py."""
    imar = df.imar_durumu.fillna("").astype(str).str.strip().str.lower()
    out = pd.DataFrame(index=df.index)
    out["log_m2"] = np.log(df.m2.astype(float))
    out["imar_villa"] = (imar == "villa").astype(int)
    out["imar_konut"] = (imar == "konut").astype(int)
    out["imar_other"] = (~imar.isin(["tarla", "villa", "konut"])).astype(int)
    out["from_owner"] = df.kimden.astype(str).str.lower().str.contains("sahib").astype(int)
    out["is_hisseli"] = df.tapu_durumu.astype(str).str.lower().str.contains("hisse").astype(int)
    out["is_hobi"] = 0
    g = df.gabari.astype(str).str.lower()
    out["gabari_serbest"] = g.str.contains("serbest").astype(int)
    group = np.select([out.imar_villa == 1, out.imar_konut == 1, out.imar_other == 1], ["Villa", "Konut", "Other"], "Tarla")
    for col, raw in [("kaks_emsal", df.kaks_emsal), ("gabari", df.gabari)]:
        v = pd.to_numeric(raw.astype(str).str.replace(",", "."), errors="coerce")
        out[f"{col}_missing"] = v.isna().astype(int)
        out[col] = [x if np.isfinite(x) else PROFILES[gr].get(col, 0) for x, gr in zip(v, group)]
    return out


def features_for(df):
    x, y = TO_UTM.transform(df.longitude.values, df.latitude.values)
    _, idx = TREE.query(np.c_[x, y])
    sp = GRID.iloc[idx][SPATIAL].reset_index(drop=True)
    lf = listing_features(df.reset_index(drop=True))
    X = pd.concat([sp, lf], axis=1)
    return X[FEATURES], np.asarray(x), np.asarray(y)


def make_model():
    name = INFO["best_model"]
    params = dict(INFO["best_params"][name])
    if name == "LightGBM":
        from lightgbm import LGBMRegressor
        return LGBMRegressor(random_state=42, verbose=-1, **params)
    if name == "XGBoost":
        from xgboost import XGBRegressor
        return XGBRegressor(random_state=42, objective="reg:squarederror", verbosity=0, **params)
    from sklearn.ensemble import RandomForestRegressor
    return RandomForestRegressor(random_state=42, n_jobs=-1, **params)


def spatial_cv(X, y, xs, ys):
    from sklearn.model_selection import GroupKFold, cross_val_predict
    from sklearn.metrics import r2_score, mean_squared_error
    groups = pd.factorize((xs // 5000).astype(int).astype(str) + "_" + (ys // 5000).astype(int).astype(str))[0]
    pred = cross_val_predict(make_model(), X, y, cv=GroupKFold(5), groups=groups)
    return r2_score(y, pred), mean_squared_error(np.exp(y), np.exp(pred)) ** 0.5


def page_upload():
    header()
    st.subheader("Upload listings, get predictions and retrain")
    st.write("Upload a CSV or GeoJSON with your own listings. Required columns: "
             f"`{'`, `'.join(REQUIRED)}`; optional: `{'`, `'.join(OPTIONAL)}`. "
             "Zoning values: Tarla, Villa, Konut, Ticari, Bağ & Bahçe. Do **not** include seller names or phone numbers.")
    tmpl = pd.DataFrame([{"latitude": 39.79, "longitude": 32.80, "fiyat_tl": 3_000_000, "m2": 1000,
                          "imar_durumu": "Tarla", "kaks_emsal": 0.05, "gabari": 6.5, "tapu_durumu": "Müstakil Tapu",
                          "kimden": "Emlak Ofisinden", "ilan_tarihi": "2026-12-14", "mahalle": "Örnek"}])
    t1, t2 = st.columns(2)
    t1.download_button("Download a template CSV", tmpl.to_csv(index=False).encode(), "upload_template.csv", "text/csv")
    t2.download_button("Download a template GeoJSON", geojson_bytes(tmpl), "upload_template.geojson",
                       "application/geo+json")
    st.caption("GeoJSON: points or parcel polygons with the same properties. For a polygon the centroid is used as "
               "the location, and m² is calculated from the polygon if it is not given.")
    up = st.file_uploader("Upload CSV or GeoJSON", type=["csv", "geojson", "json"])
    if not up:
        footer()
        return
    try:
        if up.name.lower().endswith((".geojson", ".json")):
            raw = read_geojson(up)
        else:
            raw = pd.read_csv(up, sep=None, engine="python")
    except Exception as e:
        st.error(f"Could not read the file: {e}")
        footer()
        return
    df, err = validate(raw)
    if err:
        st.error(err)
        footer()
        return
    ok = df[df.valid].reset_index(drop=True)
    st.markdown(f"**Validation:** {len(ok)} valid rows, {len(df) - len(ok)} rejected.")
    st.dataframe(df[REQUIRED + ["problem", "valid"]], hide_index=True, width="stretch")
    if not len(ok):
        footer()
        return

    X_new, xs_new, ys_new = features_for(ok)
    ok["predicted_tl_m2"] = np.round(np.exp(st.session_state.model.predict(X_new)), 0)
    ok["asking_tl_m2"] = np.round(ok.fiyat_tl / ok.m2, 0)
    ok["difference_%"] = np.round((ok.asking_tl_m2 / ok.predicted_tl_m2 - 1) * 100, 1)
    ok["verdict"] = np.where(ok["difference_%"].abs() <= FAIR_BAND * 100, "fair",
                             np.where(ok["difference_%"] > 0, "above estimate", "below estimate"))
    st.markdown("#### Predictions for the uploaded listings")
    st.dataframe(ok[REQUIRED + ["asking_tl_m2", "predicted_tl_m2", "difference_%", "verdict"]],
                 hide_index=True, width="stretch")
    st.download_button("Download predictions (CSV)", ok.to_csv(index=False).encode(), "uploaded_predictions.csv",
                       "text/csv")

    st.markdown("#### Retrain the model with these listings")
    st.caption(f"The {INFO['best_model']} model is trained again on the original {INFO['n_listings']} listings + "
               f"{len(ok)} new ones, with the same settings, and tested with 5 km spatial block cross-validation.")
    if st.button("Retrain now", type="primary"):
        base = REG[REG.model_use == 1]
        X_old, y_old = base[FEATURES], base.log_unit_tl_m2.values
        X_all = pd.concat([X_old, X_new], ignore_index=True)
        y_all = np.r_[y_old, np.log(ok.fiyat_tl / ok.m2).values]
        xs_all, ys_all = np.r_[base.x_utm.values, xs_new], np.r_[base.y_utm.values, ys_new]
        with st.spinner("Training …"):
            r2_old, rmse_old = spatial_cv(X_old, y_old, base.x_utm.values, base.y_utm.values)
            r2_new, rmse_new = spatial_cv(X_all, y_all, xs_all, ys_all)
            new_model = make_model().fit(X_all, y_all)
        st.session_state.retrained = new_model
        st.session_state.retrain_report = pd.DataFrame(
            {"model": ["original data", "original + uploaded"], "listings": [len(y_old), len(y_all)],
             "spatial CV R²": [round(r2_old, 3), round(r2_new, 3)],
             "RMSE (TL/m²)": [round(rmse_old), round(rmse_new)]})
        st.session_state.combined = pd.concat([X_all, pd.DataFrame({"log_unit_tl_m2": y_all})], axis=1)
    if "retrained" in st.session_state:
        st.dataframe(st.session_state.retrain_report, hide_index=True, width="stretch")
        c1, c2, c3 = st.columns(3)
        if c1.button("Use the retrained model in this session"):
            st.session_state.model, st.session_state.model_name = st.session_state.retrained, "retrained (session)"
            st.rerun()
        buf = io.BytesIO(); joblib.dump(st.session_state.retrained, buf)
        c2.download_button("Retrained model (.joblib)", buf.getvalue(), "retrained_model.joblib")
        c3.download_button("Combined training data (CSV)", st.session_state.combined.to_csv(index=False).encode(),
                           "combined_training_data.csv", "text/csv")
    if st.session_state.model is not model0 and st.button("Go back to the original model"):
        st.session_state.model, st.session_state.model_name = model0, f"{INFO['best_model']} (original)"
        st.rerun()
    footer()


def page_about():
    header()
    st.subheader("Method, results and downloads")
    st.markdown(f"""
**Study area:** Gölbaşı district, Ankara (FAO GAUL boundary), UTM 36N (EPSG:32636).
**Data:** {INFO['n_listings']} land listings (asking prices) collected manually from public online ads, Nov–Dec 2026.
**Features ({len(FEATURES)}):** parcel attributes from the ads (area, zoning, KAKS, gabari, title type, seller type);
distances from OpenStreetMap (motorway, main road, lakes, schools, hospitals, shops, industry, Gölbaşı and Ankara centres,
services within 2 km); satellite values from Google Earth Engine (SRTM elevation and slope, Sentinel-2 NDVI and NDBI
Jun–Nov 2026, ESA WorldCover built-up and cropland share within 500 m, VIIRS night lights).
**Models:** Random Forest, XGBoost and LightGBM, tuned with random search; evaluated with **spatial block
cross-validation** ({INFO['cv']}). Best model: **{INFO['best_model']}**.
**Map:** values predicted on a 30 m grid (the app uses a 90 m version) for a typical parcel; the sidebar changes the parcel (scenarios).
**Decision support:** value-class filter, budget and best-value search, and "new facility" scenarios (hospital, school, shop, road, metro proxy).
""")
    st.markdown("#### Model performance (spatial block CV)")
    st.dataframe(pd.DataFrame(INFO["metrics_spatial_cv"]).round(3), hide_index=True, width="stretch")
    if INFO.get("moran_residuals"):
        st.caption(f"Moran's I of the best model's residuals: I = {INFO['moran_residuals']['I']}, "
                   f"p = {INFO['moran_residuals']['p']}")
    figs = [("fig_value_map.png", "30 m value map"), ("fig_price_index_map.png", "Price index map"),
            ("fig_lisa_map.png", "LISA clusters"), ("fig_moran_scatter.png", "Moran scatter plot"),
            ("fig_shap_summary.png", "SHAP summary"), ("fig_observed_predicted.png", "Observed vs predicted"),
            ("fig_cv_blocks.png", "Spatial CV blocks")]
    figs = [(f, t) for f, t in figs if (ROOT / "outputs" / f).exists()]
    for i in range(0, len(figs), 2):
        cols = st.columns(2)
        for col, (f, t) in zip(cols, figs[i:i + 2]):
            col.image(str(ROOT / "outputs" / f), caption=t, width="stretch")
    dd = ROOT / "outputs/data_dictionary.md"
    if dd.exists():
        with st.expander("Data dictionary"):
            st.markdown(dd.read_text(encoding="utf-8"))
    st.markdown("#### Downloads")
    c1, c2, c3 = st.columns(3)
    c1.download_button("Regression dataset (CSV)", (ROOT / "outputs/regression_dataset.csv").read_bytes(),
                       "regression_dataset.csv", "text/csv")
    c2.download_button("Listings (CSV)", (ROOT / "outputs/value_points.csv").read_bytes(), "value_points.csv", "text/csv")
    tif = ROOT / "outputs/value_map_30m.tif"
    if tif.exists():
        c3.download_button("30 m value map (GeoTIFF)", tif.read_bytes(), "value_map_30m.tif", "image/tiff")
    pts = LISTINGS[[c for c in ["point_id", "mahalle", "imar_durumu", "m2", "fiyat_tl", "unit_tl_m2", "kaks_emsal",
                                "gabari", "tapu_durumu", "kimden", "ilan_tarihi", "latitude", "longitude"]
                    if c in LISTINGS]]
    c4, c5, c6 = st.columns(3)
    c4.download_button("Listings – value_points.shp (zipped shapefile)", shapefile_zip(pts, "value_points"),
                       "value_points_shp.zip", "application/zip")
    c5.download_button("Listings (GeoJSON)", geojson_bytes(pts), "value_points.geojson", "application/geo+json")
    c6.download_button("District boundary (GeoJSON)", (ROOT / "outputs/golbasi_boundary.geojson").read_bytes(),
                       "golbasi_boundary.geojson", "application/geo+json")
    footer()


# ----------------------------------------------------------------- navigation
st.sidebar.markdown("<p class='brand'>Gölbaşı<br>Land Value</p>", unsafe_allow_html=True)
PAGES = {
    "Value map": (":material/map:", lambda: page_map(zoning, area, parcel)),
    "Fair-price check": (":material/balance:", lambda: page_fair(zoning, area, parcel)),
    "Budget search & scenarios": (":material/search:", lambda: page_search(zoning, area, parcel)),
    "Listings": (":material/location_on:", page_listings),
    "Upload & retrain": (":material/upload_file:", page_upload),
    "About & downloads": (":material/info:", page_about),
}
page = st.sidebar.radio("Page", list(PAGES), key="nav", label_visibility="collapsed",
                        format_func=lambda p: f"{PAGES[p][0]} {p}")
zoning, area, parcel = parcel_settings()
PAGES[page][1]()
