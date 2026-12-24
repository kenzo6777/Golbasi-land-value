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
import re
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import joblib
import streamlit as st
import folium
from folium.plugins import Fullscreen
from branca.element import MacroElement
from jinja2 import Template
from streamlit_folium import st_folium
from scipy.spatial import cKDTree
from pyproj import Transformer
from shapely.geometry import shape, Point
from shapely.prepared import prep
from PIL import Image

from translations import ABOUT, TR

# ----------------------------------------------------------------- settings
AUTHORS = ["Souleymane NDOYE (2110205667)", "El Moustapha OVA (2110213629)"]
COURSE = "CME434 Geographic Information Systems · Karabük University · Supervisor: Dr. Öğr. Üyesi Sohaib K. M. Abujayyab"
TITLE = "A GIS and ML-Based Land Parcel Valuation System for Decision Support – Gölbaşı (Ankara)"
FAIR_BAND = 0.15                       # ±15 % = fair price
ZONINGS = ["Tarla", "Villa", "Konut", "Other"]
ZONING_HELP = "Other = Ticari, Bağ & Bahçe or not specified"
UTM = "EPSG:32636"
MODEL_VERSION, MODEL_DATE = "1.0", "2026-12-19"        # the published model (GitHub release v1.0)
ROOT = Path(__file__).resolve().parent
DISCLAIMER = (
    "This is a student project for education only. The values are estimates of a machine-learning "
    "model trained on a small number of asking prices from publicly visible online listings (Gölbaşı, Nov–Dec 2026). "
    "Asking prices are not sale prices, and the model has a typical error of tens of percent. The results are <b>guidance "
    "only, not an official appraisal by a licensed valuation expert</b>, and must not be the only basis for buying, selling, lending or tax decisions. "
    "No personal data (seller names, phone numbers, ad URLs) is stored or shown."
)

# ----------------------------------------------------------------- language (Turkish texts: translations.py)
if "lang" not in st.session_state:
    st.session_state.lang = "tr" if st.query_params.get("lang") == "tr" else "en"      # a link can end in ?lang=tr


def T(text, **values):
    """The text in the chosen language, with {placeholders} filled in."""
    if st.session_state.lang == "tr":
        text = TR.get(text, text)
    return text.format(**values) if values else text


def num(v, decimals=0, sign=""):
    """1,234.5 in English, 1.234,5 in Turkish."""
    text = f"{v:{sign},.{decimals}f}"
    return text.translate(str.maketrans(",.", ".,")) if st.session_state.lang == "tr" else text


def pct(v, decimals=0, sign=""):
    """39% in English, %39 in Turkish."""
    text = num(v * 100, decimals, sign)
    if st.session_state.lang != "tr":
        return text + "%"
    return text[0] + "%" + text[1:] if text[0] in "+-" else "%" + text


st.set_page_config(page_title=T("Gölbaşı Land Value"), page_icon="🗺️", layout="wide", initial_sidebar_state="collapsed")

# ----------------------------------------------------------------- look (colours and fonts: .streamlit/config.toml)
LAKE, WATER, FLOWER, INK = "#0E3B43", "#1F6F7B", "#B4235A", "#14292E"   # Lake Mogan + the yanardöner flower
PETALS = ["#F9E3E9", "#F2C1D0", "#E796B3", "#D66594", "#B4235A", "#7F1449", "#470A33"]       # low -> high value
LAKE_TO_FLOWER = ["#0F5561", "#4C94A0", "#A9CDD2", "#EEEDEB", "#EDB9CB", "#D2608F", "#8A1450"]  # below -> above
st.markdown("""<style>
/* page frame and top menu */
[data-testid="stAppViewContainer"]{overflow-x:clip}
[data-testid="stMainBlockContainer"]{padding:3.75rem clamp(1rem,3vw,3rem) 0;max-width:1560px}
[data-testid="stHeader"],[data-testid="stHeader"]>div{background:#0E3B43}
[data-testid="stHeader"] :is(a,button,span,p,svg){color:#fff}
[data-testid="stHeaderLogo"],[data-testid="stSidebarLogo"]{height:2.1rem}
[data-testid="stTopNavLink"]{border-radius:4px}
[data-testid="stTopNavLink"]:hover{background:#17505A}
[data-testid="stTopNavLink"][aria-current="page"]{background:#B4235A}
[data-testid="stTopNavLink"][aria-current="page"] :is(span,p){font-weight:700}
[data-testid="stMain"] [data-testid="stElementContainer"]:has(style){position:absolute}   /* no gap for style tags */
/* language switch: in the top bar, just left of Streamlit's own buttons (Share, GitHub, menu) */
[data-testid="stToolbar"] div:has(>[data-testid="stToolbarActions"]){margin-left:6.5rem}      /* keeps the menu clear of it */
.st-key-lang{position:fixed;top:.9rem;left:auto;right:13.3rem;z-index:1000000;width:auto!important}
body:has([data-testid="stToolbarActions"]:empty) .st-key-lang{right:3.7rem}      /* no Share or GitHub button shown */
[data-testid="stToolbarActionButtonIcon"]{filter:brightness(0) invert(1)}
.st-key-lang button{min-height:1.9rem;height:1.9rem;padding:0 .7rem;background:#0E3B43;border-color:#4C828C}
.st-key-lang button p{color:#fff;font-weight:600}
.st-key-lang button:hover{background:#17505A}
.st-key-lang button:is([aria-checked="true"],[aria-pressed="true"],[data-selected="true"]){background:#fff!important}
.st-key-lang button:is([aria-checked="true"],[aria-pressed="true"],[data-selected="true"]) p{color:#0E3B43}
/* page headers: .hero opens the map page, .top the others; the ridges are the real value surface */
.hero,.top{position:relative;overflow:hidden;color:#fff;margin:0 calc(50% - 50vw);background:#0E3B43;
  padding:0 max(clamp(1rem,3vw,3rem),calc(50vw - 780px + 3rem))}
.hero{background:linear-gradient(180deg,#0E3B43 0%,#0B3038 55%,#082329 100%);padding-top:2.6rem;padding-bottom:6.2rem;
  min-height:27rem;display:flex;flex-direction:column;justify-content:space-between;gap:2rem}
.top{background:linear-gradient(180deg,#0E3B43,#0A2B32);padding-top:2rem;padding-bottom:5.6rem}
.hero .txt,.top .txt{position:relative;max-width:40rem}
.stMarkdown .hero .q,.stMarkdown .top .q{font-family:"Sofia Sans Condensed",sans-serif;font-weight:800;margin:0;
  letter-spacing:-.018em;text-wrap:balance;text-shadow:0 2px 18px rgba(8,35,41,.55)}
.stMarkdown .hero .q{font-size:clamp(3rem,6.6vw,5.9rem);line-height:.9}
.stMarkdown .top .q{font-size:clamp(2.4rem,4.4vw,3.7rem);line-height:.95}
.stMarkdown .hero .s,.stMarkdown .top .s{font-size:1.15rem;line-height:1.45;color:#D5E7E9;margin:.9rem 0 0;
  max-width:33em}
.hero .who{position:relative;font-size:.88rem;line-height:1.5;color:#B9D5D8;max-width:36em}
.stMarkdown .who p{margin:0;font-size:inherit}.hero .who b{color:#fff;font-weight:600}
.ridge{position:absolute;pointer-events:none}
.hero .ridge{right:max(0rem,calc(50vw - 780px));top:.2rem;height:calc(100% - 1rem);width:auto;max-width:none}
.top .ridge{right:max(0rem,calc(50vw - 780px));top:-1.5rem;height:21rem;width:auto;max-width:none;opacity:.75}
/* estimate card */
.est{background:linear-gradient(165deg,#12505B,#0A2B32);color:#fff;border-radius:14px;padding:1.3rem 1.4rem 1.4rem}
.stMarkdown .est p{margin:0}
.stMarkdown .est .place{font-size:1.1rem;font-weight:700}
.stMarkdown .est .xy{font-size:.85rem;color:#B9D5D8;margin-bottom:1.1rem}
.stMarkdown .est .big{font-family:"Sofia Sans Condensed",sans-serif;font-weight:800;font-size:4.6rem;line-height:.86;
  color:#FFB3CC;letter-spacing:-.02em}
.est .big span{font-size:1.5rem;font-weight:700;letter-spacing:0}
.stMarkdown .est .tot{font-size:1.2rem;margin-top:.7rem}
.stMarkdown .est .note{font-size:.93rem;line-height:1.45;color:#D5E7E9;margin-top:.5rem}
.rank{position:relative;height:12px;border-radius:6px;margin:1.3rem 0 .55rem;
  background:linear-gradient(90deg,#F9E3E9,#F2C1D0,#E796B3,#D66594,#B4235A,#7F1449)}
.rank i{position:absolute;top:-5px;width:6px;height:22px;margin-left:-3px;border-radius:3px;background:#fff;
  box-shadow:0 0 0 2px #0A2B32}
.facts{width:100%;border-collapse:collapse;font-size:.94rem;margin-top:.2rem;font-variant-numeric:tabular-nums}
.facts td,.facts th{border:0;border-top:1px solid #D7E2E3;padding:.36rem .5rem .36rem 0;text-align:left;font-weight:400}
.facts tr:first-child :is(td,th){border-top:0}
.facts td:nth-child(2){font-weight:700;white-space:nowrap}
.facts td:last-child{padding-right:0}.facts td:nth-child(3){color:#4A6267}
.empty{background:#EDF3F3;border-radius:14px;padding:1.3rem 1.4rem;margin-bottom:.8rem}
.stMarkdown .empty p{margin:0 0 .5rem;line-height:1.5}.stMarkdown .empty p:last-child{margin:0}
.stMarkdown .empty .h{font-family:"Sofia Sans Condensed",sans-serif;font-weight:800;font-size:2rem;line-height:1.05;
  color:#0E3B43}
/* price verdict: the curve is the model error around the estimate, with the asking price marked on it */
.verd{background:linear-gradient(165deg,#12505B,#082329);color:#fff;border-radius:14px;padding:1.6rem 1.8rem 1.5rem}
.stMarkdown .verd p{margin:0}
.stMarkdown .verd .h{font-family:"Sofia Sans Condensed",sans-serif;font-weight:800;letter-spacing:-.018em;
  font-size:clamp(2.6rem,5vw,4.4rem);line-height:.92;text-wrap:balance}
.verd .h svg{width:.8em;height:.8em;margin-right:.22em;vertical-align:-.06em}
.stMarkdown .verd .by{font-size:1.45rem;line-height:1.25;font-weight:700;margin-top:.8rem}
.stMarkdown .verd .why{font-size:1.1rem;line-height:1.45;color:#D5E7E9;margin-top:.7rem;max-width:36em}
.curve{position:relative;height:270px;margin:1.3rem 0 .7rem;font-variant-numeric:tabular-nums}
.curve svg{position:absolute;left:0;top:52px;width:100%;height:160px;overflow:visible}
.curve .pin{position:absolute;width:4px;margin-left:-2px;border-radius:2px}
.curve .lab{position:absolute;white-space:nowrap;line-height:1.2;font-size:.95rem}
.curve .lab b{font-size:1.15rem;font-weight:700}
.keys{display:flex;flex-wrap:wrap;gap:.3rem 1.4rem;font-size:.92rem;color:#D5E7E9}
.keys i{display:inline-block;width:1.1rem;height:.7rem;border-radius:2px;margin-right:.45rem}
.stMarkdown .verd .fine{font-size:.9rem;line-height:1.5;color:#B9D5D8;margin-top:.8rem;max-width:52em}
.st-key-ask{background:#EDF3F3;border-radius:14px;padding:1.3rem 1.4rem 2rem}
.st-key-asking :is([data-testid="stNumberInputContainer"],[data-testid="stNumberInputContainer"] :is(input,button)){
  background-color:#fff}
.st-key-asking input{font-family:"Sofia Sans Condensed",sans-serif;font-weight:700;font-size:1.7rem}
.st-key-asking [data-testid="stNumberInputContainer"]{height:3.6rem}
.stMarkdown .asked{font-size:1.05rem;line-height:1.45;margin:0}
.st-key-result [data-testid="stPageLink"]{margin-top:.6rem}
.st-key-result [data-testid="stPageLink"] a{background:#B4235A;justify-content:center;padding:.6rem 1rem;border-radius:8px}
.st-key-result [data-testid="stPageLink"] a:hover{background:#8A1450}
.st-key-result [data-testid="stPageLink"] a :is(p,span){color:#fff;font-weight:700}
/* "Why this price?": from the average listing to the estimate, one row per reason */
.reasons{margin:1.2rem 0 .9rem;font-variant-numeric:tabular-nums}
.stMarkdown .reasons p{margin:0}
.stMarkdown .reasons .h{font-family:"Sofia Sans Condensed",sans-serif;font-weight:800;font-size:1.9rem;line-height:1.1;
  color:#0E3B43}
.stMarkdown .reasons .lead{font-size:.95rem;line-height:1.45;margin:.25rem 0 .7rem;max-width:44em}
.reasons .sum,.reasons .why1,.reasons summary{display:grid;grid-template-columns:minmax(0,1fr) auto;column-gap:1rem;
  align-items:baseline}
.reasons .sum{border-top:2px solid #0E3B43;padding:.45rem 0;font-weight:700}
.reasons .sum:last-of-type{border-bottom:2px solid #0E3B43}
.reasons .why1{border-top:1px solid #D7E2E3;padding:.45rem 0 .5rem}
.reasons .why1:hover{background:#EDF3F3}
.reasons .n{font-weight:600}.reasons .v{font-weight:700;white-space:nowrap}
.reasons .d{grid-column:1/-1;font-size:.88rem;line-height:1.35;color:#4A6267}
.reasons .b{grid-column:1/-1;position:relative;height:10px;margin-top:.35rem;
  background:linear-gradient(#8FA9AD,#8FA9AD) 50% 0/1px 100% no-repeat}
.reasons .b i{position:absolute;top:0;height:10px}
.reasons .b .up{left:50%;background:#B4235A;border-radius:0 4px 4px 0}
.reasons .b .down{right:50%;background:#1F6F7B;border-radius:4px 0 0 4px}
.reasons details{border-top:1px solid #D7E2E3}
.reasons summary{padding:.5rem 0;cursor:pointer;list-style:none}
.reasons summary::-webkit-details-marker{display:none}
.reasons summary .n::after{content:"";display:inline-block;width:.45em;height:.45em;margin:0 0 .15em .55em;
  border:solid #1F6F7B;border-width:0 2px 2px 0;transform:rotate(45deg)}
.reasons details[open] summary .n::after{transform:rotate(-135deg);margin-bottom:-.05em}
.stMarkdown .reasons .note{font-size:.88rem;line-height:1.45;color:#4A6267;margin-top:.6rem;max-width:52em}
/* guide page */
.guide{max-width:60rem}
.stMarkdown .guide h2{font-size:2rem;line-height:1.1;color:#0E3B43;margin:1.6rem 0 .5rem;padding:0}
.stMarkdown .guide p,.stMarkdown .guide li{font-size:1.05rem;line-height:1.5}
.guide ol{padding-left:1.4rem}
.guide table{width:100%;border-collapse:collapse;margin:.3rem 0 1rem}
.guide :is(td,th){border:0;border-bottom:1px solid #D7E2E3;padding:.55rem 1rem .55rem 0;text-align:left;vertical-align:top;
  line-height:1.45}
.guide thead th{color:#4A6267;font-size:.92rem}
.guide tbody th{font-weight:700;width:14rem}
.stMarkdown .guide .key{background:#EDF3F3;border-radius:14px;padding:1rem 1.3rem;margin:1rem 0}
.st-key-pages [data-testid="stPageLink"] p{font-size:1.05rem;font-weight:700;color:#1F6F7B}
.gmaps{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:1.6rem 2.4rem;max-width:80rem;margin:.6rem 0 1rem}
.gmaps figure{margin:0}
.gmaps .m{display:grid;grid-template-columns:minmax(0,1fr) auto;gap:.9rem;align-items:center;margin-top:.5rem}
.gmaps img{width:100%;display:block}
.gmaps .k{font-size:.84rem;font-variant-numeric:tabular-nums;white-space:nowrap}
.gmaps .k div{display:flex;align-items:center;gap:.45rem;height:1.6rem}
.gmaps .k i{width:.8rem;height:1.45rem}
.gmaps figcaption{line-height:1.4}.gmaps figcaption b{display:block;font-size:1.1rem}
/* mahalle price bars */
.bars{font-size:.93rem;font-variant-numeric:tabular-nums}
.bars .r{display:grid;grid-template-columns:8.6rem 1fr;gap:.7rem;align-items:center;height:25px}
.bars .r:hover{background:#EDF3F3}
.bars .n{white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.bars .t{display:flex;align-items:center;gap:.45rem}
.bars .t i{height:16px;border-radius:0 5px 5px 0;flex:none}
/* value classes: legend and filter in one control */
[class*="st-key-classes"] [data-testid="stButtonGroup"]>div{gap:3px;flex-wrap:nowrap;width:100%}
[class*="st-key-classes"] [data-testid="stButtonGroup"] button{flex:1 1 0;min-width:0;border-radius:0 0 4px 4px;
  border-width:12px 0 0;padding:.25rem .2rem;background:transparent;min-height:2.6rem}
[class*="st-key-classes"] [data-testid="stButtonGroup"] button p{font-size:.86rem;font-variant-numeric:tabular-nums;
  white-space:nowrap}
[class*="st-key-classes"] [data-testid="stButtonGroup"] button:hover{background:#EDF3F3}
[class*="st-key-classes"] [data-testid="stButtonGroup"] button[aria-pressed="true"]{background:#0E3B43}
[class*="st-key-classes"] [data-testid="stButtonGroup"] button[aria-pressed="true"] p{color:#fff;font-weight:700}
.leg{display:flex;gap:3px;margin:.1rem 0 .7rem}
.leg div{flex:1;min-width:0;font-size:.84rem;line-height:1.3;text-align:center;font-variant-numeric:tabular-nums}
.leg i{display:block;height:12px;margin-bottom:.25rem}
.legt{font-size:.95rem;font-weight:600;margin:0 0 .3rem}
/* Streamlit parts */
.st-key-parcel{position:relative;background:#fff;border-radius:14px;padding:1.1rem 1.4rem 1.3rem;margin:-4.6rem 0 .6rem;
  box-shadow:0 14px 34px rgba(8,35,41,.2)}
.top.plain{padding-bottom:2.4rem;margin-bottom:.8rem}
[data-testid="stMain"] iframe{border-radius:14px}
[data-testid="stMetricValue"]{font-family:"Sofia Sans Condensed",sans-serif;font-weight:700;font-size:2rem;
  font-variant-numeric:tabular-nums}
.foot{background:#0E3B43;color:#C6DEE0;margin:3.5rem calc(50% - 50vw) 0;font-size:.92rem;line-height:1.55;
  padding:2rem max(clamp(1rem,3vw,3rem),calc(50vw - 780px + 3rem)) 2.6rem;display:grid;
  grid-template-columns:minmax(0,1fr) minmax(0,1.5fr);gap:1.4rem 4rem}
.foot p{margin:0 0 .4rem}.foot b{color:#fff}.foot .n{font-size:1.1rem;font-weight:700;color:#fff;line-height:1.3}
@media (max-width:760px){
  .foot{grid-template-columns:1fr}.hero .who{display:none}   /* the same lines are in the footer */
  [data-testid="stToolbar"] div:has(>[data-testid="stToolbarActions"]){margin-left:0}
  .st-key-lang{position:absolute;top:4.6rem;right:1rem!important;z-index:5}   /* no room in the top bar of a phone */
  .hero{min-height:31.5rem;padding-top:3.4rem}.top{padding-top:3.4rem}.hero .ridge{height:13rem;top:auto;bottom:3.6rem;right:-1rem}
  .top .ridge{display:none}.stMarkdown .hero .s{font-size:1.05rem}
  .verd{padding:1.3rem 1.1rem}
  .st-key-parcel>[data-testid="stLayoutWrapper"]>[data-testid="stHorizontalBlock"]{display:grid;
    grid-template-columns:1fr 1fr;gap:.7rem}
  .st-key-parcel [data-testid="stColumn"]{min-width:0;width:auto}
  .st-key-parcel [data-testid="stColumn"]:last-child{grid-column:1/-1;grid-row:2}
  .st-key-parcel [data-testid="stColumn"]:nth-child(3){grid-column:1/-1;grid-row:3}
  [class*="st-key-classes"] [data-testid="stButtonGroup"]>div{flex-wrap:wrap}
  [class*="st-key-classes"] [data-testid="stButtonGroup"] button{flex:1 1 22%}
  [class*="st-key-classes"] [data-testid="stButtonGroup"] button p{font-size:.74rem;letter-spacing:-.02em}
  .leg div{font-size:.7rem}
  .bars .r{grid-template-columns:7rem 1fr}
  .gmaps{grid-template-columns:1fr}.guide tbody th{width:8rem}
}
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
    st.session_state.model, st.session_state.model_version = model0, (MODEL_VERSION, MODEL_DATE)
if "point" not in st.session_state:
    st.session_state.point = None             # (lat, lon) chosen on the map or by search


# ----------------------------------------------------------------- shared helpers
@st.cache_data
def district_logo(name):
    """District outline for the top menu, drawn from the real boundary."""
    from shapely.ops import transform
    g = transform(TO_UTM.transform, BOUNDARY).simplify(400)
    x0, y0, x1, y1 = g.bounds
    k = 60 / (y1 - y0)
    path = "".join("M" + "L".join(f"{(x - x0) * k:.1f},{(y1 - y) * k:.1f}" for x, y in p.exterior.coords) + "Z"
                   for p in getattr(g, "geoms", [g]))
    w = (x1 - x0) * k
    return (f"<svg xmlns='http://www.w3.org/2000/svg' width='{w + 172:.0f}' height='64' viewBox='-2 -2 {w + 172:.0f} 64'>"
            f"<path d='{path}' fill='#F07BA5'/><g fill='#fff' font-family='Sofia Sans,Segoe UI,Roboto,Arial,sans-serif' "
            f"font-size='25' font-weight='700'><text x='{w + 12:.0f}' y='26'>Gölbaşı</text>"
            f"<text x='{w + 12:.0f}' y='53'>{name}</text></g></svg>")


def html(s):
    st.markdown(s, unsafe_allow_html=True)


@st.cache_data(show_spinner=False)
def value_ridges():
    """The value map as a landscape: one line per strip of land from north to south, higher and pinker = dearer."""
    from scipy.ndimage import gaussian_filter
    prof = {k: v for k, v in PROFILES["Tarla"].items() if k in FEATURES} | {"log_m2": float(np.log(1000))}
    img = to_image(np.log(base_values(tuple(sorted(prof.items())))))
    inside = np.isfinite(img)
    lo, hi = np.nanpercentile(img, [1, 99.7])
    level = np.where(inside, np.clip((img - lo) / (hi - lo), 0, 1), 0)
    weight = gaussian_filter(inside.astype(float), 3.5)
    level = gaussian_filter(level, 3.5) / np.maximum(weight, 1e-6)
    n, step, width, peak, gap = 54, 4, 640, 92, 7.2
    kx = width / W
    stops = "".join(f"<stop offset='{i / 6:.2f}' stop-color='{c}'/>"
                    for i, c in enumerate(["#2F7F8C", "#6FA9B2", "#C9A9BC", "#EE9DBB", "#F47BA6", "#FF8DB5", "#FFD0DF"]))
    out = []
    for j, r in enumerate(np.linspace(2, H - 3, n).astype(int)):
        base = peak + 14 + j * gap
        cols = np.where(inside[r])[0]
        runs = np.split(cols, np.where(np.diff(cols) > 1)[0] + 1) if len(cols) else []
        d = area = ""
        for run in runs:
            if len(run) < 6:
                continue
            c = np.unique(np.r_[run[::step], run[-1]])
            fade = np.minimum(1, np.minimum(c - c[0], c[-1] - c) / 10)      # ridges start and end on the ground
            pts = "L".join(f"{x * kx:.1f},{base - z * peak:.1f}" for x, z in zip(c, level[r, c] ** 1.25 * fade))
            d += "M" + pts
            area += "M" + pts + "Z"
        if d:
            out.append(f"<g style='transform-origin:0 {base:.1f}px;animation-delay:{(n - j) * 14}ms'>"
                       f"<path d='{area}' fill='#0B3038'/><path d='{d}' fill='none' stroke='url(#h{j})' "
                       f"stroke-width='1.5' stroke-linejoin='round'/></g>"
                       f"<linearGradient id='h{j}' gradientUnits='userSpaceOnUse' x1='0' x2='0' y1='{base:.1f}' "
                       f"y2='{base - peak:.1f}'>{stops}</linearGradient>")
    svg = (f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 {width} {peak + 24 + n * gap:.0f}'><style>"
           "@keyframes up{from{transform:scaleY(0)}}@media (prefers-reduced-motion:no-preference){"
           "g{animation:up 1.1s cubic-bezier(.2,.8,.2,1) both}}</style>" + "".join(out) + "</svg>")
    return "data:image/svg+xml;base64," + base64.b64encode(svg.encode()).decode()


def credits():
    """Project title, authors, course and supervisor in the chosen language."""
    return T(TITLE), T(" and ").join(AUTHORS), *T(COURSE).split(" · ")


def hero():
    title, authors, course, uni, sup = credits()
    alt = T("Gölbaşı land values drawn as a landscape: the north, near Ankara, is highest")
    text = T("Click the map for an estimated price per m². The estimates come from {n} land listings, OpenStreetMap "
             "distances and satellite data.", n=INFO["n_listings"])
    html(f"<div class='hero'><img class='ridge' src='{value_ridges()}' alt='{alt}'><div class='txt'>"
         f"<p class='q' role='heading' aria-level='1'>{T('What is land worth in Gölbaşı?')}</p><p class='s'>{text}</p></div>"
         f"<div class='who'><p><b>{title}</b></p><p>{authors}</p><p>{course}, {uni}</p><p>{sup}</p></div></div>")


def page_top(title, text, plain=False):
    """Header of the other pages. plain = no parcel form follows it."""
    html(f"<div class='top{' plain' if plain else ''}'><img class='ridge' src='{value_ridges()}' alt=''>"
         f"<div class='txt'><p class='q' role='heading' aria-level='1'>{title}</p><p class='s'>{text}</p></div></div>")


def legend(title, cols, labels):
    cells = "".join(f"<div><i style='background:{c}'></i>{l}</div>" for c, l in zip(cols, labels))
    html(f"<p class='legt'>{title}</p><div class='leg'>{cells}</div>")


def class_filter(cols, labels, key, text=None):
    """The map legend, where each class is also a button that filters the map."""
    html("<style>" + "".join(f".st-key-{key} [data-testid='stButtonGroup'] button:nth-of-type({i + 1})"
                             f"{{border-color:{c}!important}}" for i, c in enumerate(cols)) + "</style>")
    return st.pills(text or T("Click a class to show only those areas"), labels, selection_mode="multi", key=key, width="stretch")


def footer():
    title, authors, course, uni, sup = credits()
    html(f"<div class='foot'><div><p class='n'>{title}</p><p>{authors}</p><p>{course}, {uni}</p><p>{sup}</p></div>"
         f"<div><p><b>{T('Disclaimer')}</b></p><p>{T(DISCLAIMER)}</p></div></div>")


ZONING_NAMES = {"Tarla": "Tarla (field)", "Villa": "Villa", "Konut": "Konut (housing)", "Other": "Other"}


def zoning_name(zoning):
    return T(ZONING_NAMES[zoning])


def model_label():
    """The model in use, for example "XGBoost, version 1.0 (2026-12-19)"."""
    version, date = st.session_state.model_version
    return T("{name}, version {version} ({date})", name=INFO["best_model"], version=version, date=date)


PARCEL_KEYS = ["zoning", "area", "manual", "kaks", "gabari", "hisseli", "owner"]


def forget_listing():
    """The parcel or place was changed by hand, so it is no longer the chosen listing."""
    st.session_state.listing = st.session_state.map_listing = None


def profile_defaults():
    """Typical KAKS, gabari, title and seller of the chosen zoning (also runs when the zoning changes)."""
    forget_listing()
    prof = PROFILES[st.session_state.zoning]
    st.session_state.kaks = float(round(prof.get("kaks_emsal", 0.3), 2))
    st.session_state.gabari = float(round(prof.get("gabari", 6.5), 1))
    st.session_state.hisseli = bool(prof.get("is_hisseli", 0))
    st.session_state.owner = bool(prof.get("from_owner", 0))


def keep_choices():
    """Streamlit forgets a widget's value when its page is left; writing it back keeps the parcel and place."""
    ss = st.session_state
    if "zoning" not in ss:
        ss.zoning, ss.area, ss.manual, ss.place, ss.view = ZONINGS[0], 1000, False, None, None
        profile_defaults()
    for k in PARCEL_KEYS + ["place", "listing"]:
        ss[k] = ss[k]


def choose_place():
    """Search box -> selected point. Accepts a mahalle from the list or typed coordinates."""
    ss = st.session_state
    ss.place_error = False
    if not ss.place:
        return
    forget_listing()
    if ss.place in MAHALLE.index:
        ss.point = tuple(map(float, MAHALLE.loc[ss.place, ["latitude", "longitude"]]))
        ss.view = (ss.point, 13)
        return
    try:
        la, lo = [float(v) for v in ss.place.replace(";", ",").split(",")]
        if not (-90 <= la <= 90 and -180 <= lo <= 180):
            raise ValueError
        ss.point, ss.view = (la, lo), ((la, lo), 14)
    except ValueError:
        ss.place_error = True


def choose_suggestion():
    st.session_state.place = st.session_state.suggest
    choose_place()


def click_map():
    """Map click -> selected point, or the listing whose dot was clicked. It replaces an earlier search."""
    ss = st.session_state
    c = (ss.get("valuemap") or {}).get("last_clicked")
    if c:
        ss.point, ss.place, ss.view, ss.place_error = (c["lat"], c["lng"]), None, None, False
        forget_listing()
        if ss.get("show_listings", True):       # a click on a dot reports the exact coordinates of the listing
            off = np.hypot(LISTINGS.latitude - c["lat"], LISTINGS.longitude - c["lng"])
            if off.min() < 1e-6:
                ss.map_listing = int(LISTINGS.point_id[off.idxmin()])


def use_listing(point_id):
    """Fill the parcel form, the place and the asking price with those of a listing."""
    ss = st.session_state
    r, x = LISTINGS.set_index("point_id").loc[point_id], LISTING_X.loc[point_id]
    ss.zoning = r.imar_durumu if r.imar_durumu in ZONINGS else "Other"
    ss.area, ss.asking = max(50, round(r.m2)), int(r.fiyat_tl)
    ss.manual = bool(x.kaks_emsal_missing == 0 or x.gabari_missing == 0)
    ss.kaks, ss.gabari = float(x.kaks_emsal), float(x.gabari)
    ss.hisseli, ss.owner = bool(x.is_hisseli), bool(x.from_owner)
    ss.point, ss.place, ss.view, ss.place_error = (float(r.latitude), float(r.longitude)), None, None, False
    ss.listing = ss.map_listing = point_id


def choose_listing():
    if st.session_state.listing is not None:
        use_listing(st.session_state.listing)
    else:
        forget_listing()


def parcel_bar():
    """The parcel and the place. The same choices are used on every page."""
    ss = st.session_state
    with st.container(key="parcel"):
        c1, c2, c3, c4 = st.columns([1.25, 1, 1.05, 1.7], vertical_alignment="bottom")
        zoning = c1.selectbox(T("Zoning (imar)"), ZONINGS, key="zoning", format_func=zoning_name, help=T(ZONING_HELP),
                              on_change=profile_defaults)
        area = c2.number_input(T("Parcel area (m²)"), 50, 200_000, step=50, key="area", on_change=forget_listing)
        with c3.popover(T("More details"), icon=":material/tune:", width="stretch"):
            manual = st.checkbox(T("Set KAKS and gabari myself"), key="manual", on_change=forget_listing,
                                 help=T("Off: the most common values of this zoning in the listings are used"))
            kaks = st.number_input("KAKS / emsal", 0.0, 5.0, step=0.05, key="kaks", disabled=not manual,
                                   on_change=forget_listing)
            gabari = st.number_input(T("Gabari (m)"), 0.0, 60.0, step=0.5, key="gabari", disabled=not manual,
                                     on_change=forget_listing)
            hisseli = st.checkbox(T("Shared title (hisseli tapu)"), key="hisseli", on_change=forget_listing)
            owner = st.checkbox(T("Sold by owner (sahibinden)"), key="owner", on_change=forget_listing)
            st.caption(T("Model in use: {model}", model=model_label()))
        c4.selectbox(T("Place"), list(MAHALLE.index), key="place", accept_new_options=True, on_change=choose_place,
                     placeholder=T("Choose a mahalle or type 39.79, 32.80"))
        if ss.get("place_error"):
            st.warning(T("That place was not found. Choose a mahalle from the list, or type latitude and longitude "
                         "like this: 39.79, 32.80"))
    if ss.listing is not None:                      # exactly the values that the advert gives
        return zoning, area, LISTING_X.loc[ss.listing].to_dict()
    p = dict(PROFILES[zoning])
    p["log_m2"] = float(np.log(area))
    p["is_hisseli"], p["from_owner"] = float(hisseli), float(owner)
    if manual:
        p.update(kaks_emsal=kaks, gabari=gabari, kaks_emsal_missing=0.0, gabari_missing=0.0)
    return zoning, area, {k: v for k, v in p.items() if k in FEATURES}


def selected_place():
    """(lat, lon, grid cell) of the selected point; explains what to do and returns None if it cannot be used."""
    if not st.session_state.point:
        text = T("Pick a mahalle or type coordinates in the Place box above, or start with one of these. A point you "
                 "click on the value map also works here.")
        html(f"<div class='empty'><p class='h'>{T('Where is the parcel?')}</p><p>{text}</p></div>")
        common = LISTINGS.mahalle.value_counts().index[:8]
        st.pills(T("Mahalles with the most listings"), common, key="suggest", on_change=choose_suggestion)
        return None
    la, lo = st.session_state.point
    cell = cell_at(la, lo)
    if cell is None:
        st.warning(T("This point is outside Gölbaşı district, or on a lake. Choose a place inside the boundary."))
        return None
    return la, lo, cell


def predict(spatial_df, parcel, model=None):
    model = model or st.session_state.model
    X = pd.DataFrame({c: (spatial_df[c].values if c in spatial_df else np.full(len(spatial_df), parcel[c]))
                      for c in FEATURES})
    return np.exp(model.predict(X))


@st.cache_data(max_entries=16, show_spinner=False)
def base_values(parcel_items):
    return predict(GRID, dict(parcel_items), model0)


def scenario_values(parcel):
    if st.session_state.model is model0:
        with st.spinner(T("Computing the value map …")):
            return base_values(tuple(sorted(parcel.items())))
    return predict(GRID, parcel)


def to_image(values):
    img = np.full((H, W), np.nan, np.float32)
    img[ROW, COL] = values
    return img


def classes(kind, values):
    if kind == "index":
        return ([0, 50, 75, 90, 110, 150, 200, 1e9], LAKE_TO_FLOWER,
                ["< 50", "50–75", "75–90", "90–110", "110–150", "150–200", "> 200"])
    q = np.nanpercentile(values, [0, 10, 25, 50, 75, 90, 97, 100])
    breaks = list(np.unique(np.round(q, -1)))
    n = len(breaks) - 1
    cols = [PETALS[round(i * (len(PETALS) - 1) / max(n - 1, 1))] for i in range(n)]
    return breaks, cols, [f"{num(breaks[i])}–{num(breaks[i + 1])}" for i in range(n)]


@st.cache_data(max_entries=24, show_spinner=False)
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


class MapBehaviour(MacroElement):
    """Turns the street map grey, so that the only strong colours are the land values. It also stops the page from
    scrolling when a half-visible map is clicked: Leaflet focuses the map on mouse-down, and the click then landed on
    another place."""
    _template = Template("""{% macro script(this, kwargs) %}{% set map = this._parent.get_name() %}
        {{ map }}.getPane('tilePane').style.filter = 'grayscale(1) contrast(.9) brightness(1.06)';
        {{ map }}.getContainer().focus = function () {
            HTMLElement.prototype.focus.call(this, {preventScroll: true});
        };{% endmacro %}""")


def base_map(center=None, zoom=10):
    x0, y0, x1, y1 = BOUNDARY.bounds
    c = center or [(y0 + y1) / 2, (x0 + x1) / 2]
    m = folium.Map(location=c, zoom_start=zoom, tiles=None, control_scale=True)
    # an optional background: the maps are complete without it, and the box in the corner switches it off
    folium.TileLayer("OpenStreetMap", name=T("Street map"), opacity=0.75, overlay=True).add_to(m)
    MapBehaviour().add_to(m)
    folium.GeoJson(BOUNDARY_GJ, name="Gölbaşı boundary", control=False,
                   style_function=lambda _: {"color": LAKE, "weight": 2.5, "fill": False}).add_to(m)
    Fullscreen().add_to(m)
    folium.LayerControl(collapsed=False).add_to(m)
    return m


# the listings with the model's own features, and the map cell each one lies in
LISTING_X = REG.set_index("point_id")[[c for c in FEATURES if c not in SPATIAL]].astype(float)
LISTING_CELL = TREE.query(np.c_[TO_UTM.transform(LISTINGS.longitude.values, LISTINGS.latitude.values)])[1]


def listing_estimates():
    """LISTINGS with the estimate (TL/m²) of the model in use, the difference from the asking price and the verdict."""
    X = pd.concat([GRID.iloc[LISTING_CELL][SPATIAL].reset_index(drop=True),
                   LISTING_X.loc[LISTINGS.point_id].reset_index(drop=True)], axis=1)[FEATURES]
    est = np.exp(st.session_state.model.predict(X)).astype(float)
    diff = LISTINGS.unit_tl_m2 / est - 1
    return LISTINGS.assign(estimate=est, diff=diff, verdict=diff.map(verdict))


def verdict(diff):
    """Fair, Overpriced or Underpriced, for a price that is diff (0.2 = 20 %) above the estimate."""
    return "Fair" if abs(diff) <= FAIR_BAND else "Overpriced" if diff > 0 else "Underpriced"


def compare_text(diff):
    return T("{p} above the estimate" if diff > 0 else "{p} below the estimate", p=pct(abs(diff)))


def listing_name(point_id):
    r = LISTINGS[LISTINGS.point_id == point_id].iloc[0]
    return f"{point_id}. {r.mahalle}, {r.imar_durumu}, {num(r.m2)} m², {tl(r.fiyat_tl)}"


def listing_facts(r):
    """The details in the advert, as a table. Ad numbers and links are not published."""
    given = lambda v, text: T("not given") if pd.isna(v) else text
    rows = [("Asking price", f"{num(r.fiyat_tl)} TL"), ("Price per m²", f"{num(r.unit_tl_m2)} TL/m²"),
            ("Area", f"{num(r.m2)} m²"), ("Zoning", r.imar_durumu),
            ("KAKS / emsal", given(r.kaks_emsal, num(r.kaks_emsal, 2))),
            ("Gabari", T("no limit") if r.gabari_serbest else given(r.gabari, f"{num(r.gabari, 1)} m")),
            ("Title", r.tapu_durumu), ("Seller type", r.kimden), ("Advert date", r.ilan_tarihi)]
    return "<table class='facts'>" + "".join(f"<tr><th scope='row'>{T(k)}</th><td>{v}</td></tr>"
                                             for k, v in rows) + "</table>"


def tl(v):
    """Total price, rounded to what the model can support."""
    return f"{num(v / 1e6, 2)} {T('million TL')}" if v >= 1e6 else f"{num(round(v, -3))} TL"


MAHALLE = (LISTINGS.groupby("mahalle")[["latitude", "longitude"]].median().sort_index()
           if "mahalle" in LISTINGS else pd.DataFrame())


def nearest_mahalle(la, lo):
    if not len(MAHALLE):
        return "–"
    d = np.hypot(MAHALLE.latitude - la, (MAHALLE.longitude - lo) * np.cos(np.radians(la)))
    return d.idxmin()


def image_layer(values, breaks, cols):
    url, bounds = overlay_png(to_image(values), breaks, cols)
    fg = folium.FeatureGroup("Values")
    folium.raster_layers.ImageOverlay(url, bounds=bounds, opacity=0.9).add_to(fg)
    return fg


FACTS = {"dist_ankara_centre_m": "Ankara centre", "dist_golbasi_centre_m": "Gölbaşı centre",
         "dist_main_road_m": "Main road", "dist_health_m": "Health facility", "dist_school_m": "School",
         "dist_shop_m": "Shop", "dist_lake_m": "Lake"}


def km(m):
    return f"{num(m)} m" if m < 1000 else f"{num(m / 1000, 1)} km"


# "Why this price?": the model's features, grouped into reasons a reader can follow
REASONS = {
    "Zoning and building rights": ["imar_villa", "imar_konut", "imar_other", "kaks_emsal", "kaks_emsal_missing", "gabari",
                                   "gabari_missing", "gabari_serbest"],
    "Parcel size": ["log_m2"],
    "Title and seller": ["is_hisseli", "is_hobi", "from_owner"],
    "Distance to Ankara centre": ["dist_ankara_centre_m"],
    "Distance to Gölbaşı centre": ["dist_golbasi_centre_m"],
    "Distance to a health facility": ["dist_health_m"],
    "Distance to a shop": ["dist_shop_m"],
    "Distance to a school": ["dist_school_m"],
    "Services within 2 km": ["n_services_2km"],
    "Distance to a main road": ["dist_main_road_m"],
    "Distance to a motorway": ["dist_motorway_m"],
    "Distance to a lake": ["dist_lake_m"],
    "Distance to industry": ["dist_industry_m"],
    "Buildings, fields and night lights": ["built_share_500m", "crop_share_500m", "night_light", "ndvi", "ndbi"],
    "Height and slope": ["elevation_m", "slope_deg"],
}


def price_reasons(cell, parcel):
    """Exact SHAP values of one estimate, as (average listing, estimate, {reason: (TL/m², factor)}).

    The model predicts log price, so a SHAP value multiplies the price by exp(value). To show TL/m² that add up, the
    gap between the average listing and the estimate is shared out in proportion to the SHAP values.
    """
    model = st.session_state.model
    if not hasattr(model, "get_booster"):           # only XGBoost calculates its own SHAP values
        return None
    from xgboost import DMatrix
    X = pd.DataFrame({c: [float(cell[c].iloc[0] if c in cell else parcel[c])] for c in FEATURES})
    *shap, start = model.get_booster().predict(DMatrix(X), pred_contribs=True)[0].astype(float)
    shap = dict(zip(FEATURES, shap))
    gap = sum(shap.values())
    base, est = np.exp(start), np.exp(start + gap)
    tl_per_log = (est - base) / gap if abs(gap) > 1e-6 else base
    logs = {name: sum(shap[c] for c in cols) for name, cols in REASONS.items()}
    return base, est, {name: (v * tl_per_log, np.exp(v)) for name, v in logs.items()}


def reason_detail(name, zoning, cell, parcel):
    """This parcel's own value for a reason, next to the median listing where that helps."""
    typical = INFO["feature_medians"]
    first = REASONS[name][0]
    if name == "Zoning and building rights":
        kaks = T("KAKS not given") if parcel["kaks_emsal_missing"] else f"KAKS {num(parcel['kaks_emsal'], 2)}"
        return f"{zoning_name(zoning)}, {kaks}"
    if name == "Title and seller":
        return ", ".join([T("Shared title") if parcel["is_hisseli"] else T("Single title"),
                          T("sold by owner") if parcel["from_owner"] else T("sold by an agency")])
    if name == "Buildings, fields and night lights":
        return T("Within 500 m: {built} built-up, {crop} cropland", built=pct(cell.built_share_500m.iloc[0]),
                 crop=pct(cell.crop_share_500m.iloc[0]))
    if name == "Height and slope":
        return T("{h} m above sea level, slope {s}°", h=num(cell.elevation_m.iloc[0]), s=num(cell.slope_deg.iloc[0]))
    if name == "Parcel size":
        here, usual = (f"{num(np.exp(v))} m²" for v in (parcel[first], typical[first]))
    elif name == "Services within 2 km":
        here, usual = num(cell[first].iloc[0]), num(typical[first])
    else:
        here, usual = km(cell[first].iloc[0]), km(typical[first])
    return T("{here} (typical listing: {usual})", here=here, usual=usual)


def show_reasons(zoning, cell, parcel, top=6):
    """What pushes the estimate up or down, largest first. The rows add up exactly to the estimate."""
    result = price_reasons(cell, parcel)
    if result is None:
        return
    base, est, reasons = result
    order = sorted(reasons, key=lambda n: -abs(reasons[n][0]))
    widest = max(abs(reasons[order[0]][0]), 1e-9)

    def row(name):
        v, factor = reasons[name]
        tip = T("Multiplies the price by {x}", x=num(factor, 2))
        return (f"<div class='why1' title='{tip}'><span class='n'>{T(name)}</span><span class='v'>{num(v, 0, '+')}</span>"
                f"<span class='d'>{reason_detail(name, zoning, cell, parcel)}</span><span class='b'>"
                f"<i class='{'up' if v > 0 else 'down'}' style='width:{abs(v) / widest * 50:.1f}%'></i></span></div>")
    rest = round(est) - round(base) - sum(round(reasons[n][0]) for n in order[:top])     # so the rounded rows add up too
    html(f"<div class='reasons'><p class='h' role='heading' aria-level='2'>{T('Why this price?')}</p><p class='lead'>"
         f"{T('Start from the average listing. Each reason then adds or takes away TL per m².')}</p>"
         f"<div class='sum'><span>{T('Average listing')}</span><span>{num(base)} TL/m²</span></div>"
         + "".join(map(row, order[:top])) +
         f"<details><summary><span class='n'>{T('{n} smaller reasons', n=len(order) - top)}</span>"
         f"<span class='v'>{num(rest, 0, '+')}</span></summary>{''.join(map(row, order[top:]))}</details>"
         f"<div class='sum'><span>{T('This estimate')}</span><span>{num(est)} TL/m²</span></div>"
         f"<p class='note'>{T(REASONS_NOTE)}</p></div>")


REASONS_NOTE = ("The reasons show how the model reached its estimate (SHAP values). They are patterns in the listings, not "
                "proof that one thing causes a price.")


def show_listing(point_id):
    """The advert behind a dot on the map: its details next to the estimate for exactly that parcel."""
    all_rows = listing_estimates()
    i = int(np.flatnonzero(all_rows.point_id == point_id)[0])
    r = all_rows.iloc[i]
    parcel = LISTING_X.loc[point_id].to_dict()
    asked = T("Asking price: <b>{total}</b>, {unit} TL/m²", total=tl(r.fiyat_tl), unit=num(r.unit_tl_m2))
    html(f"<div class='est'><p class='place'>{T('Listing {n}, {place}', n=point_id, place=r.mahalle)}</p>"
         f"<p class='xy'>{r.latitude:.5f}, {r.longitude:.5f}</p><p class='big'>{num(r.estimate)} <span>TL/m²</span></p>"
         f"<p class='tot'>{T('<b>{total}</b> for {area} m²', total=tl(r.estimate * r.m2), area=num(r.m2))}</p>"
         f"<p class='note'>{asked}</p><p class='tot'><b>{T(r.verdict)}</b>, {compare_text(r['diff'])}</p>"
         f"<p class='note'>{T(LISTING_NOTE if r.model_use else OUTLIER_NOTE)}</p></div>")
    if st.button(T("Open this listing in Price check"), type="primary", icon=":material/balance:", width="stretch",
                 on_click=use_listing, args=(point_id,)):
        st.switch_page(PAGE_FAIR)
    t1, t2 = st.tabs([T("Listing details"), T("Why this price?")])
    t1.markdown(listing_facts(r), unsafe_allow_html=True)
    with t2:
        zoning = r.imar_durumu if r.imar_durumu in ZONINGS else "Other"
        show_reasons(zoning, GRID.iloc[[LISTING_CELL[i]]].reset_index(drop=True), parcel)


LISTING_NOTE = ("The model learned from this listing too, so the estimate can lie closer to the asking price than for a "
                "new advert. Guidance only, not an official appraisal.")
OUTLIER_NOTE = ("The price of this listing is so far from its neighbours that it was left out of the model. Guidance only, "
                "not an official appraisal.")


def show_estimate(zoning, area, parcel, vals, med):
    if st.session_state.get("map_listing") is not None:
        show_listing(st.session_state.map_listing)
        return
    if not st.session_state.point:
        text = T("You will see the estimated price for a {zoning} parcel of {area} m² at that point, its typical range, "
                 "and the listings closest to it.", zoning=zoning_name(zoning), area=num(area))
        html(f"<div class='empty'><p class='h'>{T('Click the map')}</p><p>{text}</p>"
             f"<p>{T('Click a dot to see that listing, or pick a mahalle in the Place box.')}</p></div>")
        st.page_link(PAGE_GUIDE, label=T("New here? Read the guide"), icon=":material/help:")
        return
    place = selected_place()
    if place is None:
        return
    la, lo, cell = place
    v = float(predict(cell, parcel)[0])
    low, high = v * np.exp(-RESID_SD), v * np.exp(RESID_SD)
    ratio = v / med
    compare = (T("about the same as the district median") if abs(ratio - 1) < 0.05 else
               T("{x} times the district median", x=num(ratio, 1)) if ratio >= 1.5 else
               T("{p} above the district median" if ratio > 1 else "{p} below the district median", p=pct(abs(ratio - 1))))
    below = float((vals < v).mean())
    near_text = T("Near {place}", place=nearest_mahalle(la, lo))
    total = T("<b>{total}</b> for {area} m²", total=tl(v * area), area=num(area))
    rank = T("Dearer than {p} of the district.", p=pct(below))
    spread = T("Typical range {low} to {high} TL/m². Price index {index}, {compare}.", low=num(low), high=num(high),
               index=num(ratio * 100), compare=compare)
    html(f"<div class='est'><p class='place'>{near_text}</p><p class='xy'>{la:.5f}, {lo:.5f}</p>"
         f"<p class='big'>{num(v)} <span>TL/m²</span></p><p class='tot'>{total}</p>"
         f"<div class='rank'><i style='left:{min(max(below, .01), .99):.1%}'></i></div>"
         f"<p class='note'>{rank}</p><p class='note'>{spread}</p>"
         f"<p class='note'>{T('Guidance only, not an official appraisal.')}</p></div>")
    st.page_link(PAGE_FAIR, label=T("Check an asking price here"), icon=":material/balance:")
    show_reasons(zoning, cell, parcel)
    t1, t2, t3 = st.tabs([T("Distances"), T("Nearest listings"), T("All data")])
    rows = "".join(f"<tr><th scope='row'>{T(name)}</th><td>{km(cell[c].iloc[0])}</td>"
                   f"<td>{T('closer than {p} of the district', p=pct((GRID[c] > cell[c].iloc[0]).mean()))}</td></tr>"
                   for c, name in FACTS.items() if c in cell)
    t1.markdown(f"<table class='facts'>{rows}</table>", unsafe_allow_html=True)
    d = np.hypot(LISTINGS.latitude - la, (LISTINGS.longitude - lo) * np.cos(np.radians(la))) * 111.0
    near = LISTINGS.assign(km=d).nsmallest(5, "km")
    rows = "".join(f"<tr><th scope='row'>{r.mahalle}, {r.imar_durumu}</th><td>{num(r.unit_tl_m2)} TL/m²</td>"
                   f"<td>{num(r.m2)} m², {T('{km} km away', km=num(r.km, 1))}</td></tr>" for r in near.itertuples())
    t2.markdown(f"<table class='facts'>{rows}</table>", unsafe_allow_html=True)
    t3.dataframe(cell[SPATIAL].T.rename(columns={0: T("value")}).style.format("{:,.2f}"), width="stretch", height=260)


# ----------------------------------------------------------------- pages
def page_map():
    hero()
    zoning, area, parcel = parcel_bar()
    vals = scenario_values(parcel)
    med = float(np.nanmedian(vals))

    left, right = st.columns([2.35, 1], gap="medium")
    with left:
        with st.container(horizontal=True, vertical_alignment="center", gap="medium"):
            kind = st.segmented_control(T("Show"), ["Price per m²", "Price index"], default="Price per m²", required=True,
                                        format_func=T, label_visibility="collapsed", key="kind")
            show_pts = st.toggle(T("Listings"), True, key="show_listings")
            st.markdown(T("District median: **{v} TL/m²**", v=num(med)) if kind == "Price per m²"
                        else T("District median = **100**"), width="content")
        is_index = kind == "Price index"
        plot = vals / med * 100 if is_index else vals
        breaks, cols, labels = classes("index" if is_index else "value", plot)
        spot = st.container()                       # the map goes above its legend
        picked = class_filter(cols, labels, "classes_index" if is_index else "classes_value")
        shown = plot
        if picked:
            k = np.clip(np.digitize(plot, breaks[1:-1]), 0, len(cols) - 1)
            keep = np.isin(k, [labels.index(s) for s in picked])
            shown = np.where(keep, plot, np.nan)
            st.caption(T("These classes cover {p} of the district, about {km2} km².", p=pct(keep.mean()),
                         km2=num(keep.sum() * RES * RES / 1e6)))
        layers = [image_layer(shown, breaks, cols)]
        if show_pts:
            fg = folium.FeatureGroup("Listings")
            for r in LISTINGS.itertuples():
                folium.CircleMarker([r.latitude, r.longitude], radius=4, color="white", weight=1, fill=True,
                                    fill_color=LAKE, fill_opacity=0.9,
                                    tooltip=f"{r.mahalle}: {num(r.unit_tl_m2)} TL/m², {r.imar_durumu}, "
                                            f"{num(r.m2)} m²").add_to(fg)
            layers.append(fg)
        if st.session_state.point:
            fg = folium.FeatureGroup("Selected point")
            pin(st.session_state.point).add_to(fg)
            layers.append(fg)
        # values, listings and pin are added to a fixed base map, so a click or a new parcel keeps the zoom
        center, zoom = st.session_state.view or (None, None)
        with spot:
            st_folium(base_map(), height=660, use_container_width=True, returned_objects=["last_clicked"],
                      key="valuemap", feature_group_to_add=layers, center=center, zoom=zoom, on_change=click_map)
        st.caption(T("Model in use: {model}", model=model_label()))
    with right, st.container(key="result"):
        show_estimate(zoning, area, parcel, vals, med)

    st.markdown("#### " + T("Download this map"))

    def grid_csv():
        return GRID[["lon", "lat", "x_utm", "y_utm"]].assign(
            value_tl_m2=np.round(vals, 0), price_index=np.round(vals / med * 100, 1)).to_csv(index=False).encode()
    with st.container(horizontal=True):
        st.download_button(T("Grid values (CSV, 90 m)"), grid_csv, f"golbasi_value_{zoning}_{area}m2.csv", "text/csv",
                           on_click="ignore")
        st.download_button(T("Map (GeoTIFF, 90 m, EPSG:32636)"), lambda: geotiff_bytes(to_image(vals)),
                           f"golbasi_value_{zoning}_{area}m2.tif", "image/tiff", on_click="ignore")
    footer()


def pin(point):
    return folium.Marker(list(point), icon=folium.DivIcon(icon_size=(26, 34), icon_anchor=(13, 33), html=(
        "<svg width='26' height='34' viewBox='0 0 26 34'><path d='M13 33C13 33 25 19.5 25 12.5A12 12 0 0 0 1 12.5"
        "C1 19.5 13 33 13 33Z' fill='#0E3B43' stroke='#fff' stroke-width='2'/>"
        "<circle cx='13' cy='12.5' r='4.5' fill='#fff'/></svg>")))


def geotiff_bytes(img):
    import rasterio
    from rasterio.transform import from_origin
    prof = dict(driver="GTiff", height=H, width=W, count=1, dtype="float32", crs=UTM, nodata=np.nan,
                transform=from_origin(XMIN - RES / 2, YMAX + RES / 2, RES, RES), compress="deflate")
    with rasterio.MemoryFile() as mf:
        with mf.open(**prof) as dst:
            dst.write(img.astype(np.float32), 1)
        return mf.read()


def price_curve(est, asking):
    """The model error around the estimate as a curve (log scale), with the ±15 % band and the asking price."""
    sd = RESID_SD
    z_ask = float(np.clip(np.log(max(asking, 1) / est) / sd, -4.5, 4.5))
    x0, x1 = min(-2.7, z_ask - .25), max(2.7, z_ask + .25)

    def pos(z):
        return (z - x0) / (x1 - x0) * 100

    def area(a, b):
        z = np.linspace(a, b, 80)
        pts = " ".join(f"{pos(t):.2f},{100 - 100 * np.exp(-t * t / 2):.2f}" for t in z)
        return f"{pos(a):.2f},100 {pts} {pos(b):.2f},100"

    def label(z, text, top):
        p = pos(z)
        shift = "0" if p < 18 else "-100%" if p > 82 else "-50%"
        return f"<div class='lab' style='left:{p:.2f}%;top:{top}px;transform:translateX({shift})'>{text}</div>"
    fair = np.log(1 - FAIR_BAND) / sd, np.log(1 + FAIR_BAND) / sd
    return ("<div class='curve'><svg viewBox='0 0 100 100' preserveAspectRatio='none' aria-hidden='true'>"
            f"<polygon points='{area(x0, x1)}' fill='#23616D'/><polygon points='{area(-1, 1)}' fill='#3A8492'/>"
            f"<polygon points='{area(*fair)}' fill='#A5DDE3'/>"
            "<line x1='0' x2='100' y1='100' y2='100' stroke='#8FC3CA' stroke-width='1' "
            "vector-effect='non-scaling-stroke'/></svg>"
            f"<div class='pin' style='left:{pos(0):.2f}%;top:46px;height:166px;background:#fff'></div>"
            f"<div class='pin' style='left:{pos(z_ask):.2f}%;top:70px;height:150px;background:#FF8DB5'></div>" +
            label(0, f"{T('Estimate')}<br><b>{tl(est)}</b>", 0) + label(z_ask, f"{T('Asking price')}<br><b>{tl(asking)}</b>", 224) +
            "</div><div class='keys'>"
            f"<span><i style='background:#A5DDE3'></i>{T('Fair, within ±{p}', p=pct(FAIR_BAND))}</span>"
            f"<span><i style='background:#3A8492'></i>"
            f"{T('Typical model error, {a} to {b}', a=tl(est * np.exp(-sd)), b=tl(est * np.exp(sd)))}</span></div>")


def page_fair():
    page_top(T("Is the asking price fair?"), T("Enter the parcel, its place and the price in the advert, or choose one of "
                                               "our listings. A price within ±{p} of the model estimate is called fair.",
                                               p=pct(FAIR_BAND)))
    zoning, area, parcel = parcel_bar()
    if "asking" not in st.session_state:
        st.session_state.asking = 2_500_000
    st.session_state.asking = st.session_state.asking          # keep it when the page is left
    left, right = st.columns([1, 2.35], gap="medium")
    with left, st.container(key="ask"):
        st.selectbox(T("Choose a listing (optional)"), LISTINGS.point_id.tolist(), key="listing", format_func=listing_name,
                     placeholder=T("Mahalle, zoning or number"), on_change=choose_listing)
        asking = st.number_input(T("Asking price (total TL)"), 0, 2_000_000_000, step=50_000, key="asking")
        total = T("<b>{total} TL</b> in total<br><b>{unit} TL</b> per m²", total=num(asking), unit=num(asking / area))
        html(f"<p class='asked'>{total}</p>")
        if st.session_state.listing is not None:
            html(listing_facts(LISTINGS[LISTINGS.point_id == st.session_state.listing].iloc[0]))
    with right:
        place = selected_place()
        if place is not None:
            la, lo, cell = place
            est = float(predict(cell, parcel)[0])
            diff = asking / (est * area) - 1
            head = verdict(diff)
            fair = head == "Fair"
            if fair:
                by = T("The asking price is within ±{p} of the estimate.", p=pct(FAIR_BAND))
                text = ""
            elif diff > 0:
                by = (T("The price is too high: {p} above the estimate.", p=pct(diff)) if diff < 2 else
                      T("The price is far too high: {x} times the estimate.", x=num(diff + 1)))
                text = T("Check what justifies the price: view, road frontage, permits or "
                         "infrastructure.")
            else:
                by = (T("The price is too low: {p} below the estimate.", p=pct(-diff)) if diff > -.99 else
                      T("The price is far too low: more than {p} below the estimate.", p=pct(.99)))
                text = T("Possibly a bargain, or there is a reason: a shared title, no road access or legal issues. "
                         "Check carefully.")
            if not fair and asking and abs(np.log(asking / (est * area))) <= RESID_SD:
                text += " " + T("The difference is still within the model's typical error, so the price may be fine.")
            sign = {"Fair": "M6.5 12.5l3.8 3.8 7.2-8", "Overpriced": "M12 18.5V6M6.5 11.5L12 6l5.5 5.5",
                    "Underpriced": "M12 5.5V18M6.5 12.5L12 18l5.5-5.5"}[head]              # tick, arrow up, arrow down
            mark = (f"<circle cx='12' cy='12' r='12' fill='{'#A5DDE3' if fair else '#FF8DB5'}'/><path d='{sign}' "
                    "stroke='#0A2B32' stroke-width='3' fill='none'/>")
            fine = T("Place: near {place} ({xy}). Estimate: {est} TL/m². The model's typical error ({err}) is larger than "
                     "the ±{p} band, so treat this as guidance only, not an official appraisal. The curve assumes evenly "
                     "spread (normal) errors on a log price scale.", place=nearest_mahalle(la, lo),
                     xy=f"{la:.5f}, {lo:.5f}", est=num(est), err=pct(np.exp(RESID_SD) - 1), p=pct(FAIR_BAND))
            html(f"<div class='verd'><p class='h'><svg viewBox='0 0 24 24' aria-hidden='true'>{mark}</svg>{T(head)}</p>"
                 f"<p class='by'>{by}</p><p class='why'>{text}</p>{price_curve(est * area, asking)}"
                 f"<p class='fine'>{fine}</p></div>")
            show_reasons(zoning, cell, parcel)
    footer()


LISTING_BREAKS = [0, 1000, 2000, 4000, 7000, 12000, 20000, 1e9]      # TL/m², same colours on the map and the bars


def mahalle_bars(df, min_n=5, top=16):
    """Median asking price per mahalle, for mahalles with enough listings."""
    g = df.groupby("mahalle").unit_tl_m2.agg(["median", "size"])
    g = g[g["size"] >= min_n].sort_values("median", ascending=False)
    st.markdown("#### " + T("Median asking price by mahalle"))
    if g.empty:
        st.caption(T("No mahalle has {n} or more listings with these filters.", n=min_n))
        return
    mx = g["median"].max()
    tip = T("{place}: median {v} TL/m² from {n} listings")
    html("<div class='bars'>" + "".join(
        f"<div class='r' title='{tip.format(place=n, v=num(r['median']), n=num(r['size']))}'>"
        f"<span class='n'>{n}</span><span class='t'><i style='width:{r['median'] / mx * 68:.1f}%;"
        f"background:{PETALS[np.digitize(r['median'], LISTING_BREAKS[1:-1])]}'></i>"
        f"{num(r['median'])}</span></div>" for n, r in g.head(top).iterrows()) + "</div>")
    more = " " + T("Showing the {top} highest of {n}.", top=top, n=len(g)) if len(g) > top else ""
    st.caption(T("TL/m², mahalles with at least {n} listings.{more} Zoning differs between mahalles, so filter by "
                 "zoning for a fairer comparison.", n=min_n, more=more))


def best_listings(df, n=10):
    """The underpriced listings furthest below their estimate, without the outlier that the model left out."""
    return df[(df.verdict == "Underpriced") & (df.model_use == 1)].nsmallest(n, "diff")


def show_best(best):
    st.markdown("#### " + T("Best-value listings"))
    if best.empty:
        st.caption(T("None of these listings is asked more than {p} below its estimate.", p=pct(FAIR_BAND)))
        return
    rows = "".join(f"<tr><th scope='row'><b>{k}.</b> {r.mahalle}, {r.imar_durumu}, {num(r.m2)} m²</th><td>{tl(r.fiyat_tl)}</td>"
                   f"<td>{compare_text(r.diff)}</td></tr>" for k, r in enumerate(best.itertuples(), 1))
    html(f"<table class='facts'>{rows}</table>")
    st.caption(T("Best value = asking price furthest below the model estimate. There can be a reason for a low price, so "
                 "check the title, the road access and the zoning. The model learned from these listings too."))
    names = {int(i): k for k, i in enumerate(best.point_id, 1)}
    pick = st.selectbox(T("Look closer at"), list(names), key="best_pick",
                        format_func=lambda i: f"{names[i]}. {best[best.point_id == i].mahalle.iloc[0]}")
    if st.button(T("Open this listing in Price check"), type="primary", on_click=use_listing, args=(pick,)):
        st.switch_page(PAGE_FAIR)


def page_listings():
    page_top(T("Land listings"), T("Search {n} real land adverts by budget, area and zoning, and see which ones are good "
                                   "value. The prices are asking prices, collected in December 2026.", n=len(LISTINGS)),
             plain=True)
    df = listing_estimates()
    c1, c2, c3 = st.columns(3, gap="medium")
    budget = c1.number_input(T("Budget: total price up to (TL)"), 0, 2_000_000_000, None, step=500_000, key="f_budget",
                             placeholder=T("No limit"))
    imars = c2.multiselect(T("Zoning"), sorted(df.imar_durumu.dropna().unique()), placeholder=T("All"), key="f_zoning")
    lo_a, hi_a = float(np.floor(df.m2.min())), float(np.ceil(df.m2.max()))
    with c3:
        a1, a2 = st.columns(2)
        min_a = a1.number_input(T("Area from (m²)"), lo_a, hi_a, lo_a, step=100.0, format="%.0f", key="f_area_min")
        max_a = a2.number_input(T("Area to (m²)"), lo_a, hi_a, hi_a, step=100.0, format="%.0f", key="f_area_max")
    c4, c5, c6 = st.columns(3, gap="medium")
    mhs = c4.multiselect("Mahalle", sorted(df.mahalle.dropna().unique()), placeholder=T("All"), key="f_mahalle")
    verdicts = c5.multiselect(T("Verdict"), ["Underpriced", "Fair", "Overpriced"], format_func=T, placeholder=T("All"),
                              key="f_verdict")
    text = c6.text_input(T("Search"), placeholder=T("Mahalle, zoning, title type"), key="f_text")
    if budget:
        df = df[df.fiyat_tl <= budget]
    if imars:
        df = df[df.imar_durumu.isin(imars)]
    if mhs:
        df = df[df.mahalle.isin(mhs)]
    if verdicts:
        df = df[df.verdict.isin(verdicts)]
    df = df[df.m2.between(min_a, max_a)]
    if text.strip():
        t = text.strip().lower()
        df = df[df[["point_id", "mahalle", "imar_durumu", "tapu_durumu", "kimden", "ilan_tarihi"]].astype(str).apply(
            lambda r: t in " ".join(r).lower(), axis=1)]

    count = st.container()
    left, right = st.columns([1.7, 1], gap="large")
    with left:
        edges = [num(b) for b in LISTING_BREAKS[1:-1]]
        labels = [f"< {edges[0]}", *(f"{a}–{b}" for a, b in zip(edges, edges[1:])), f"> {edges[-1]}"]
        spot = st.container()                       # the map goes above its legend
        html(f"<p class='legt'>{T('Asking price (TL/m²)')}</p>")
        picked = class_filter(PETALS, labels, "classes_listings", T("Click a class to show only those listings"))
    if picked:
        k = np.digitize(df.unit_tl_m2, LISTING_BREAKS[1:-1])
        df = df[np.isin(k, [labels.index(p) for p in picked])]
    if not len(df):
        count.info(T("No listings match. Remove a filter, or raise the budget or the area."))
        footer()
        return
    count.markdown(T("**{n} of {total} listings**, median {v} TL/m²", n=len(df), total=len(LISTINGS),
                     v=num(df.unit_tl_m2.median())))
    best = best_listings(df)
    with spot:
        fg = folium.FeatureGroup("Listings")
        for r, k in zip(df.itertuples(), np.digitize(df.unit_tl_m2, LISTING_BREAKS[1:-1])):
            folium.CircleMarker([r.latitude, r.longitude], radius=6, color=INK, weight=1, fill=True,
                                fill_color=PETALS[k], fill_opacity=0.95,
                                tooltip=f"{r.mahalle}: {num(r.unit_tl_m2)} TL/m²", popup=listing_popup(r)).add_to(fg)
        for k, r in enumerate(best.itertuples(), 1):
            number_pin(k, (r.latitude, r.longitude), f"{k}. {r.mahalle}: {compare_text(r.diff)}",
                       listing_popup(r)).add_to(fg)
        st_folium(base_map(), height=620, use_container_width=True, returned_objects=[], key="listmap",
                  feature_group_to_add=fg)
    with right:
        show_best(best)
    mahalle_bars(df)
    cols = [c for c in ["point_id", "mahalle", "imar_durumu", "m2", "fiyat_tl", "unit_tl_m2", "estimate", "diff", "verdict",
                        "kaks_emsal", "gabari", "tapu_durumu", "kimden", "ilan_tarihi", "latitude", "longitude"] if c in df]
    number = st.column_config.NumberColumn
    st.dataframe(df[cols].assign(verdict=df.verdict.map(T), diff=(df["diff"] * 100).round(1)), hide_index=True,
                 width="stretch", column_config={
        "point_id": T("No."), "mahalle": "Mahalle", "imar_durumu": T("Zoning"), "m2": number("m²", format="localized"),
        "fiyat_tl": number(T("Price (TL)"), format="localized"), "unit_tl_m2": number("TL/m²", format="%.0f"),
        "estimate": number(T("Estimate (TL/m²)"), format="%.0f"), "diff": number(T("Difference (%)"), format="%.1f"),
        "verdict": T("Verdict"),
        "kaks_emsal": "KAKS", "gabari": "Gabari", "tapu_durumu": T("Title"), "kimden": T("Seller type"),
        "ilan_tarihi": T("Date"), "latitude": T("Lat"), "longitude": T("Lon")})
    out = df[cols].assign(estimate=df.estimate.round(0), diff=(df["diff"] * 100).round(1)).rename(
        columns={"estimate": "predicted_tl_m2", "diff": "difference_%"})
    st.download_button(T("Download these listings (CSV)"), out.to_csv(index=False).encode(),
                       "golbasi_listings_filtered.csv", "text/csv")
    footer()


def listing_popup(r):
    return (f"<b>{r.point_id}. {r.mahalle}</b><br>{num(r.unit_tl_m2)} TL/m²<br>{num(r.fiyat_tl)} TL, {num(r.m2)} m²<br>"
            f"{r.imar_durumu}, {r.tapu_durumu}<br>{T('Estimate')}: {num(r.estimate)} TL/m²<br><b>{T(r.verdict)}</b>, "
            f"{compare_text(r.diff)}")


def number_pin(k, point, tooltip, popup=None):
    return folium.Marker(list(point), tooltip=tooltip, popup=popup, icon=folium.DivIcon(
        icon_size=(22, 22), html=f"<div style='background:#0E3B43;color:white;border-radius:50%;width:22px;height:22px;"
                                 f"text-align:center;font-weight:bold;line-height:18px;border:2px solid white'>{k}</div>"))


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


def budget_search(zoning, area, parcel, vals, med):
    c1, c2 = st.columns([1, 2])
    with c1:
        budget = st.number_input(T("Total budget (TL)"), 50_000, 2_000_000_000, 1_500_000, step=100_000, key="budget")
        max_unit = budget / area
        st.metric(T("Maximum price per m²"), f"{num(max_unit)} TL/m²")
    with c2:
        st.markdown("**" + T("Optional conditions (km, 0 = no limit)") + "**")
        a, b, c, d = st.columns(4)
        lim = {"dist_ankara_centre_m": a.number_input(T("to Ankara centre"), 0.0, 80.0, 0.0, 1.0, key="max_ankara"),
               "dist_main_road_m": b.number_input(T("to a main road"), 0.0, 10.0, 0.0, 0.5, key="max_road"),
               "dist_health_m": c.number_input(T("to health facility"), 0.0, 60.0, 0.0, 1.0, key="max_health"),
               "dist_school_m": d.number_input(T("to a school"), 0.0, 30.0, 0.0, 1.0, key="max_school")}
    ok = np.isfinite(vals) & (vals <= max_unit)
    for col, km in lim.items():
        if km > 0:
            ok &= GRID[col].values <= km * 1000
    n_ok = int(ok.sum())
    st.caption(T("**{n}** of {total} cells fit the budget and conditions (about {km2} km², {p} of the district).",
                 n=num(n_ok), total=num(len(vals)), km2=num(n_ok * RES * RES / 1e6), p=pct(n_ok / len(vals))))
    if not n_ok:
        st.warning(T("Nothing fits. Increase the budget, reduce the parcel area or relax the conditions."))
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
    places = folium.FeatureGroup("Best-value places")
    for r in best.itertuples():
        number_pin(r.rank, (r.lat, r.lon), f"#{r.rank} {r._2}: {num(r._5)} TL/m²").add_to(places)
    st_folium(base_map(), height=640, use_container_width=True, returned_objects=[], key="budgetmap",
              feature_group_to_add=[image_layer(np.where(ok, vals, np.nan), breaks, cols), places])
    legend(T("Estimated price of the areas that fit (TL/m²)"), cols, labels)
    st.markdown("#### " + T("Best-value places within the budget"))
    st.caption(T("Best value = highest access score for the price (access score ÷ price index). The access score "
                 "ranks every cell by its distance to Ankara and Gölbaşı centres, main roads, health facilities, "
                 "schools and shops. The 10 places are at least 1.5 km apart."))
    st.dataframe(best, hide_index=True, width="stretch", column_config={c: T(c) for c in best})
    c1, c2, c3 = st.columns([1.2, 1, 1.4], vertical_alignment="bottom")
    pick = c1.selectbox(T("Look closer at"), best["rank"],
                        format_func=lambda r: f"{r}. {best['nearest mahalle'].iloc[r - 1]}")
    if c2.button(T("Show it on the value map"), type="primary"):
        r = best[best["rank"] == pick].iloc[0]
        st.session_state.point = (float(r.lat), float(r.lon))
        st.session_state.view, st.session_state.clear_place = (st.session_state.point, 13), True
        st.switch_page(PAGE_MAP)
    g = GRID.loc[ok, ["lon", "lat"]].assign(value_tl_m2=vals[ok].round(0), access_score=ACCESS[ok].round(0))
    c3.download_button(T("Affordable cells (CSV)"), lambda: g.to_csv(index=False).encode(),
                       f"golbasi_affordable_{int(budget)}TL_{area}m2.csv", "text/csv")


def emsal_scenario(parcel):
    """The same map with two KAKS values. Both count as given in the advert, so only the number itself changes."""
    c1, c2, _ = st.columns([1, 1, 2])
    now = c1.number_input(T("KAKS / emsal now"), 0.0, 5.0, float(round(parcel["kaks_emsal"], 2)), 0.05, key="kaks_now")
    new = c2.number_input(T("KAKS / emsal after the change"), 0.0, 5.0, float(round(parcel["kaks_emsal"], 2)) + 0.5, 0.05,
                          key="kaks_new")
    before, after = (predict(GRID, parcel | {"kaks_emsal": k, "kaks_emsal_missing": 0.0}) for k in (now, new))
    show_change(before, after, st.session_state.point if st.session_state.point and cell_at(*st.session_state.point)
                is not None else None)


def facility_scenario(zoning, area, parcel, vals, med):
    kind = st.pills(T("What changes?"), ["Emsal (KAKS)", *FACILITIES, "Park"], default="Hospital / health centre",
                    required=True, format_func=T, key="facility")
    if kind == "Emsal (KAKS)":
        emsal_scenario(parcel)
        return
    if kind == "Park":
        st.info(T("Our model has no park variable (we did not use distance to parks, see the report), so a park "
                  "cannot change the prediction. Choose another facility."))
        return
    place = selected_place()
    if place is None:
        return
    la, lo, _ = place
    spec = FACILITIES[kind]
    x, y = TO_UTM.transform(lo, la)
    d = np.hypot(GRID.x_utm.values - x, GRID.y_utm.values - y)
    new = GRID.copy()
    for col in spec["dist"]:
        new[col] = np.minimum(new[col].values, d)
    if spec["service"] and "n_services_2km" in new:
        new["n_services_2km"] = new["n_services_2km"].values + (d <= 2000)
    if kind.startswith("Metro"):
        st.caption(T("Metro station (proxy): our features have no rail variable, so a station is treated as a new "
                     "main-road access point plus a shopping/service hub (shops open around stations)."))
    show_change(vals, predict(new, parcel), (la, lo))


def show_change(before, after, point):
    """Numbers, map and download of a scenario. point = (lat, lon) of the chosen place, or None."""
    chg = (after / before - 1) * 100
    moved = np.abs(chg) >= 1
    med, new_med = float(np.nanmedian(before)), float(np.nanmedian(after))
    b, c, e, a = st.columns(4)
    if point:
        x, y = TO_UTM.transform(point[1], point[0])
        i0 = int(TREE.query([x, y])[1])
        a.metric(T("Value at the chosen place"), f"{num(after[i0])} TL/m²", pct(chg[i0] / 100, 1, "+"))
    b.metric(T("Cells that change ≥ 1%"), f"{num(moved.sum())}", f"{num(moved.sum() * RES * RES / 1e6, 1)} km²",
             delta_color="off")
    c.metric(T("Median change there"), pct(np.median(chg[moved]) / 100, 1, "+") if moved.any() else pct(0))
    e.metric(T("New district median"), f"{num(new_med)} TL/m²", num(new_med - med, 0, "+"), delta_color="off")
    breaks = [-1e9, -10, -2, 2, 10, 25, 50, 1e9]
    cols = ["#0F5561", "#8CBCC3", "#EEEDEB", "#F2C1D0", "#E08AAC", "#B4235A", "#6A0F42"]
    labels = [T(t) for t in ["< −10%", "−10 to −2%", "±2%", "+2 to +10%", "+10 to +25%", "+25 to +50%", "> +50%"]]
    layers = [image_layer(np.where(moved, chg, np.nan), breaks, cols)]
    if point:
        site = folium.FeatureGroup("Chosen place")
        pin(point).add_to(site)
        layers.append(site)
    st_folium(base_map(), height=520, use_container_width=True, returned_objects=[], key="scenmap",
              feature_group_to_add=layers, center=point, zoom=11 if point else None)
    legend(T("Change in value"), cols, labels)
    st.caption(T("Tree models change in steps, so the effect is not perfectly smooth, and a facility far from "
                 "everything can have almost no effect. These are model scenarios, not forecasts."))
    g = GRID[["lon", "lat"]].assign(before_tl_m2=before.round(0), after_tl_m2=after.round(0), change_pct=chg.round(1))
    st.download_button(T("Scenario result (CSV)"), lambda: g[moved].to_csv(index=False).encode(),
                       "golbasi_scenario.csv", "text/csv")


def page_budget():
    page_top(T("What can your budget buy?"), T("See where your parcel fits the budget, and which affordable places have the "
                                               "best access to the city and services for their price."))
    zoning, area, parcel = parcel_bar()
    vals = scenario_values(parcel)
    st.page_link(PAGE_LISTINGS, label=T("To search the real adverts by budget, open Listings"),
                 icon=":material/location_on:")
    budget_search(zoning, area, parcel, vals, float(np.nanmedian(vals)))
    footer()


def page_whatif():
    page_top(T("What if something changes?"), T("Raise the emsal, or build a hospital, school, shop, road or metro station, and see "
                                                "how the estimated land values change."))
    zoning, area, parcel = parcel_bar()
    vals = scenario_values(parcel)
    facility_scenario(zoning, area, parcel, vals, float(np.nanmedian(vals)))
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
def read_number(v):
    """A price or an area. Text may use Turkish or English separators: 3.000.000, 3,000,000, 1.250,5 or 950.000."""
    if isinstance(v, (int, float, np.number)):
        return float(v)
    t = re.sub(r"[^\d.,\-]", "", str(v))
    if "," in t and "." in t:                                       # the last separator is the decimal one
        t = t.replace(".", "").replace(",", ".") if t.rfind(",") > t.rfind(".") else t.replace(",", "")
    elif re.fullmatch(r"-?\d{1,3}([.,]\d{3})+", t):                 # groups of three digits: thousands
        t = re.sub("[.,]", "", t)
    try:
        return float(t.replace(",", "."))
    except ValueError:
        return np.nan


def read_degrees(v):
    """A coordinate, with a decimal point or a decimal comma."""
    try:
        return float(str(v).strip().replace(",", "."))
    except ValueError:
        return np.nan


REQUIRED = ["latitude", "longitude", "fiyat_tl", "m2", "imar_durumu"]
OPTIONAL = ["kaks_emsal", "gabari", "tapu_durumu", "kimden", "ilan_tarihi", "mahalle"]


def validate(df):
    df = df.copy()
    df.columns = [c.strip().lower() for c in df.columns]
    missing = [c for c in REQUIRED if c not in df]
    if missing:
        return None, T("Missing required columns: {cols}", cols=", ".join(missing))
    for c in OPTIONAL:
        if c not in df:
            df[c] = np.nan
    for c, read in [("latitude", read_degrees), ("longitude", read_degrees), ("fiyat_tl", read_number), ("m2", read_number)]:
        df[c] = df[c].map(read).astype(float)
    problems = []
    for r in df.itertuples():
        p = []
        if not all(np.isfinite([r.latitude, r.longitude, r.fiyat_tl, r.m2])):
            p.append(T("missing / non-numeric value"))
        else:
            if r.fiyat_tl <= 0 or r.m2 <= 0:
                p.append(T("price and m² must be > 0"))
            elif not 50 <= r.fiyat_tl / r.m2 <= 100_000:
                p.append(T("price per m² outside 50–100,000 TL"))
            if not BOUNDARY_P.contains(Point(r.longitude, r.latitude)):
                p.append(T("location outside Gölbaşı"))
        problems.append("; ".join(p))
    df["problem"] = problems
    dup = df.duplicated(["latitude", "longitude", "fiyat_tl", "m2"], keep="first")
    df.loc[dup & (df.problem == ""), "problem"] = T("duplicate row")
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
    page_top(T("Use your own listings"), T("Upload a CSV or GeoJSON file to get an estimate for every row, and retrain the "
                                           "model with your data if you like."), plain=True)
    if st.session_state.model is not model0:
        st.success(T("All pages now use the retrained model: {model}.", model=model_label()))
        with st.container(horizontal=True, vertical_alignment="center"):
            st.page_link(PAGE_MAP, label=T("See the updated value map"), icon=":material/map:")
            if st.button(T("Go back to the original model")):
                st.session_state.model, st.session_state.model_version = model0, (MODEL_VERSION, MODEL_DATE)
                st.rerun()
    st.write(T("Required columns: {required}; optional: {optional}. Zoning values: Tarla, Villa, Konut, Ticari, Bağ & "
               "Bahçe. Do **not** include seller names or phone numbers.", required=f"`{'`, `'.join(REQUIRED)}`",
               optional=f"`{'`, `'.join(OPTIONAL)}`"))
    tmpl = pd.DataFrame([{"latitude": 39.79, "longitude": 32.80, "fiyat_tl": 3_000_000, "m2": 1000,
                          "imar_durumu": "Tarla", "kaks_emsal": 0.05, "gabari": 6.5, "tapu_durumu": "Müstakil Tapu",
                          "kimden": "Emlak Ofisinden", "ilan_tarihi": "2026-12-14", "mahalle": "Örnek"}])
    t1, t2 = st.columns(2)
    t1.download_button(T("Download a template CSV"), tmpl.to_csv(index=False).encode(), "upload_template.csv", "text/csv")
    t2.download_button(T("Download a template GeoJSON"), geojson_bytes(tmpl), "upload_template.geojson",
                       "application/geo+json")
    st.caption(T("GeoJSON: points or parcel polygons with the same properties. For a polygon the centroid is used as "
                 "the location, and m² is calculated from the polygon if it is not given."))
    st.caption(T("Prices and areas can be written as 3000000, 3.000.000 or 3,000,000. The table below shows how each "
                 "number was read."))
    up = st.file_uploader(T("Upload CSV or GeoJSON"), type=["csv", "geojson", "json"], key="upload")
    if not up:
        footer()
        return
    try:
        if up.name.lower().endswith((".geojson", ".json")):
            raw = read_geojson(up)
        else:
            raw = pd.read_csv(up, sep=None, engine="python", dtype=str)     # text, so that 950.000 is not read as 950
    except Exception as e:
        st.error(T("Could not read the file: {error}", error=e))
        footer()
        return
    df, err = validate(raw)
    if err:
        st.error(err)
        footer()
        return
    ok = df[df.valid].reset_index(drop=True)
    st.markdown(T("**Validation:** {ok} valid rows, {bad} rejected.", ok=len(ok), bad=len(df) - len(ok)))
    st.dataframe(df[REQUIRED + ["problem", "valid"]], hide_index=True, width="stretch",
                 column_config={"problem": T("problem"), "valid": T("valid")})
    if not len(ok):
        footer()
        return

    X_new, xs_new, ys_new = features_for(ok)
    ok["predicted_tl_m2"] = np.round(np.exp(st.session_state.model.predict(X_new)), 0)
    ok["asking_tl_m2"] = np.round(ok.fiyat_tl / ok.m2, 0)
    ok["difference_%"] = np.round((ok.asking_tl_m2 / ok.predicted_tl_m2 - 1) * 100, 1)
    ok["verdict"] = (ok["difference_%"] / 100).map(verdict)
    st.markdown("#### " + T("Predictions for the uploaded listings"))
    shown = ok[REQUIRED + ["asking_tl_m2", "predicted_tl_m2", "difference_%", "verdict"]]
    st.dataframe(shown.assign(verdict=shown.verdict.map(T)), hide_index=True, width="stretch", column_config={
        "asking_tl_m2": T("Asked (TL/m²)"), "predicted_tl_m2": T("Estimate (TL/m²)"),
        "difference_%": T("Difference (%)"), "verdict": T("Verdict")})
    st.download_button(T("Download predictions (CSV)"), ok.to_csv(index=False).encode(), "uploaded_predictions.csv",
                       "text/csv")

    st.markdown("#### " + T("Retrain the model with these listings"))
    st.caption(T("The {model} model is trained again on the original {old} listings + {new} new ones, with the same "
                 "settings, and tested with 5 km spatial block cross-validation.", model=INFO["best_model"],
                 old=INFO["n_listings"], new=len(ok)))
    if st.button(T("Retrain now"), type="primary"):
        base = REG[REG.model_use == 1]
        X_old, y_old = base[FEATURES], base.log_unit_tl_m2.values
        X_all = pd.concat([X_old, X_new], ignore_index=True)
        y_all = np.r_[y_old, np.log(ok.fiyat_tl / ok.m2).values]
        xs_all, ys_all = np.r_[base.x_utm.values, xs_new], np.r_[base.y_utm.values, ys_new]
        with st.spinner(T("Training …")):
            r2_old, rmse_old = spatial_cv(X_old, y_old, base.x_utm.values, base.y_utm.values)
            r2_new, rmse_new = spatial_cv(X_all, y_all, xs_all, ys_all)
            new_model = make_model().fit(X_all, y_all)
            typical = {k: v for k, v in PROFILES["Tarla"].items() if k in FEATURES} | {"log_m2": float(np.log(1000))}
            med_old, med_new = (float(np.median(predict(GRID, typical, m))) for m in (model0, new_model))
        st.session_state.retrained = new_model
        st.session_state.retrain_count = st.session_state.get("retrain_count", 0) + 1
        version = (f"{MODEL_VERSION}.{st.session_state.retrain_count}",
                   datetime.now(ZoneInfo("Europe/Istanbul")).strftime("%Y-%m-%d %H:%M"))
        st.session_state.retrained_version = version
        st.session_state.retrain_report = pd.DataFrame(
            {"model": ["Before: original data", "After: original + uploaded"],
             "version": [MODEL_VERSION, version[0]], "date": [MODEL_DATE, version[1]], "listings": [len(y_old), len(y_all)],
             "spatial CV R²": [round(r2_old, 3), round(r2_new, 3)],
             "RMSE (TL/m²)": [round(rmse_old), round(rmse_new)],
             "district median (TL/m²)": [round(med_old), round(med_new)]})
        st.session_state.combined = pd.concat([X_all, pd.DataFrame({"log_unit_tl_m2": y_all})], axis=1)
    if "retrained" in st.session_state:
        report = st.session_state.retrain_report
        st.dataframe(report.assign(model=report.model.map(T)), hide_index=True, width="stretch",
                     column_config={c: T(c) for c in report})
        st.caption(T("The district median is for a typical Tarla parcel of 1,000 m² and is the 100 of the price index. The "
                     "price map and the index change on every page when you use the retrained model."))
        c1, c2, c3 = st.columns(3)
        if c1.button(T("Use the retrained model in this session")):
            st.session_state.model = st.session_state.retrained
            st.session_state.model_version = st.session_state.retrained_version
            st.rerun()
        buf = io.BytesIO(); joblib.dump(st.session_state.retrained, buf)
        c2.download_button(T("Retrained model (.joblib)"), buf.getvalue(),
                           f"golbasi_model_v{st.session_state.retrained_version[0]}.joblib")
        c3.download_button(T("Combined training data (CSV)"), st.session_state.combined.to_csv(index=False).encode(),
                           "combined_training_data.csv", "text/csv")
    footer()


def page_about():
    page_top(T("How it works"), T("The data, the models and how well they perform, with every file to download."), plain=True)
    st.markdown(T(ABOUT, n=INFO["n_listings"], k=len(FEATURES), cv=T(INFO["cv"]), best=INFO["best_model"]))
    st.markdown("#### " + T("Model performance (spatial block CV)"))
    number = st.column_config.NumberColumn
    metrics = pd.DataFrame(INFO["metrics_spatial_cv"]).round(3)
    st.dataframe(metrics.assign(cv=metrics.cv.map(T)), hide_index=True, width="stretch", column_config={
        "model": "Model", "cv": T("Cross-validation"), "R2_log": T("R² (log price)"), "RMSE_log": T("RMSE (log price)"),
        "R2_TL": "R² (TL/m²)", "RMSE_TL_m2": number("RMSE (TL/m²)", format="%.0f"),
        "MAE_TL_m2": number("MAE (TL/m²)", format="%.0f"), "MAPE_%": number("MAPE (%)", format="%.1f")})
    if INFO.get("moran_residuals"):
        st.caption(T("Moran's I of the best model's residuals: I = {i}, p = {p}", i=num(INFO["moran_residuals"]["I"], 4),
                     p=num(INFO["moran_residuals"]["p"], 3)))
    figs = [("fig_value_map.png", "30 m value map"), ("fig_price_index_map.png", "Price index map"),
            ("fig_lisa_map.png", "LISA clusters"), ("fig_moran_scatter.png", "Moran scatter plot"),
            ("fig_shap_summary.png", "SHAP summary"), ("fig_observed_predicted.png", "Observed vs predicted"),
            ("fig_cv_blocks.png", "Spatial CV blocks")]
    figs = [(f, t) for f, t in figs if (ROOT / "outputs" / f).exists()]
    for i in range(0, len(figs), 2):
        cols = st.columns(2)
        for col, (f, t) in zip(cols, figs[i:i + 2]):
            col.image(str(ROOT / "outputs" / f), caption=T(t), width="stretch")
    dd = ROOT / "outputs/data_dictionary.md"
    if dd.exists():
        with st.expander(T("Data dictionary")):
            st.markdown(dd.read_text(encoding="utf-8"))
    st.markdown("#### " + T("Downloads"))
    c1, c2, c3 = st.columns(3)
    c1.download_button(T("Regression dataset (CSV)"), (ROOT / "outputs/regression_dataset.csv").read_bytes(),
                       "regression_dataset.csv", "text/csv")
    c2.download_button(T("Listings (CSV)"), (ROOT / "outputs/value_points.csv").read_bytes(), "value_points.csv", "text/csv")
    tif = ROOT / "outputs/value_map_30m.tif"
    if tif.exists():
        c3.download_button(T("30 m value map (GeoTIFF)"), tif.read_bytes(), "value_map_30m.tif", "image/tiff")
    pts = LISTINGS[[c for c in ["point_id", "mahalle", "imar_durumu", "m2", "fiyat_tl", "unit_tl_m2", "kaks_emsal",
                                "gabari", "tapu_durumu", "kimden", "ilan_tarihi", "latitude", "longitude"]
                    if c in LISTINGS]]
    c4, c5, c6 = st.columns(3)
    c4.download_button(T("Listings – value_points.shp (zipped shapefile)"), shapefile_zip(pts, "value_points"),
                       "value_points_shp.zip", "application/zip")
    c5.download_button(T("Listings (GeoJSON)"), geojson_bytes(pts), "value_points.geojson", "application/geo+json")
    st.download_button(T("Listings with all features – value_points.gpkg (GeoPackage)"),
                       (ROOT / "outputs/value_points.gpkg").read_bytes(), "value_points.gpkg",
                       "application/geopackage+sqlite3")
    c6.download_button(T("District boundary (GeoJSON)"), (ROOT / "outputs/golbasi_boundary.geojson").read_bytes(),
                       "golbasi_boundary.geojson", "application/geo+json")
    footer()


def guide_map(title, text, values, kind):
    """A small value map with its legend beside it, highest class first."""
    breaks, cols, labels = classes(kind, values)
    url, _ = overlay_png(to_image(values), breaks, cols)
    key = "".join(f"<div><i style='background:{c}'></i>{T(l)}</div>" for c, l in list(zip(cols, labels))[::-1])
    return (f"<figure><figcaption><b>{title}</b>{text}</figcaption>"
            f"<div class='m'><img src='{url}' alt='{title}'><div class='k'>{key}</div></div></figure>")


def guide_table(head, rows):
    """A table with translated texts; rows are (name, text, ...)."""
    cells = "".join(f"<tr><th scope='row'>{T(name)}</th>" + "".join(f"<td>{T(t)}</td>" for t in texts) + "</tr>"
                    for name, *texts in rows)
    return "<table><thead><tr>" + "".join(f"<th>{T(t)}</th>" for t in head) + f"</tr></thead><tbody>{cells}</tbody></table>"


GUIDE_STEPS = [
    "<b>Describe the parcel.</b> On the Value map page, choose its zoning and write its area in the white box.",
    "<b>Choose the place.</b> Click the map, or pick a mahalle in the Place box. Each dot is a real "
    "advert: click it to see its details.",
    "<b>Read the estimate.</b> You see the price per m², the total price and the reasons for it.",
    "<b>Check an advert.</b> Open Price check and write the asking price, or choose one of our listings. The answer is "
    "Fair, Overpriced or Underpriced."]
GUIDE_CHANGES = [
    ("Zoning, area or More details", "Every price is estimated again. The numbers under the colours and the district median "
     "change.", "Yes"),
    ("A place or a click on the map", "The pin moves there, and the estimate beside the map is for that place.", "No"),
    ("A click on a dot", "You see that advert's details and asking price, beside the model's estimate.", "No"),
    ("Price index", "The map compares each place with the district median, which is 100. A place with 200 costs twice as "
     "much.", "No"),
    ("A colour under the map", "Only the places in that price class stay visible. Click it again to undo.", "No"),
    ("The Listings switch", "The dots show or hide. Each dot is a real land advert.", "No"),
    ("The Street map box", "The streets behind the colours show or hide.", "No"),
    ("EN / TR", "Only the language changes.", "No")]
GUIDE_WORDS = [
    ("TL/m²", "The price of one square metre in Turkish lira."),
    ("Mahalle", "A neighbourhood or village."),
    ("Zoning (imar)", "What the land may officially be used for. Tarla is a field. Villa and Konut are for houses."),
    ("KAKS / emsal", "How much floor area may be built. KAKS 0.20 on 1,000 m² allows 200 m²."),
    ("Gabari", "The maximum building height in metres."),
    ("Hisseli tapu", "A shared title: several people own the land together."),
    ("Median", "The middle value: half of the district is cheaper, half is dearer.")]


def page_guide():
    page_top(T("How to use this website"), T("A short guide for your first visit: what each page does, and what the colours "
                                             "on the map mean."), plain=True)
    steps = "".join(f"<li>{T(t)}</li>" for t in GUIDE_STEPS)
    intro = T("This website estimates the price of land anywhere in Gölbaşı. A computer model learned from {n} land adverts "
              "how the price depends on the place, the zoning, the size and what is nearby.", n=INFO["n_listings"])
    html(f"<div class='guide'><p>{intro}</p><h2>{T('Start here')}</h2><ol>{steps}</ol></div>")

    def typical(zoning):
        prof = {k: v for k, v in PROFILES[zoning].items() if k in FEATURES} | {"log_m2": float(np.log(1000))}
        return base_values(tuple(sorted(prof.items())))
    with st.spinner(T("Computing the value map …")):
        field, villa = typical("Tarla"), typical("Villa")
    med_f, med_v = float(np.nanmedian(field)), float(np.nanmedian(villa))
    median = "District median: {v} TL/m²"
    html(f"<div class='guide'><h2>{T('What the colours mean')}</h2></div><div class='gmaps'>" +
         guide_map(T("A field (Tarla) of 1,000 m²"), T(median, v=num(med_f)), field, "value") +
         guide_map(T("Villa land of 1,000 m²"), T(median, v=num(med_v)), villa, "value") +
         guide_map(T("The same field as a price index"), T("District median: 100"), field / med_f * 100, "index") + "</div>")
    colours = T("<b>Colours show the order, numbers show the price.</b> On the price map the palest colour is always about "
                "the cheapest 10% of the district, and the darkest about the dearest 3%. So the field map and the villa map "
                "look alike, but the villa prices are much higher. Always read the numbers.")
    index = T("On the price index map, blue-green is cheaper than the district median and pink is dearer.")
    html(f"<div class='guide'><p class='key'>{colours}</p><p>{index}</p><h2>{T('What happens when you change something')}</h2>"
         + guide_table(["You change", "What you see", "Do prices change?"], GUIDE_CHANGES)
         + f"<h2>{T('What each page does')}</h2></div>")
    with st.container(key="pages"):
        for page, text in [
                (PAGE_MAP, "Shows the estimated price everywhere in the district, and explains the price of the place you choose."),
                (PAGE_FAIR, "Compares an asking price with the estimate. Fair is within 15%, Overpriced is more than 15% above, "
                            "and Underpriced is more than 15% below. That may be a bargain, or there may be a problem."),
                (PAGE_BUDGET, "Shows which places fit your budget, and the 10 with the best access to the city and services for "
                              "their price."),
                (PAGE_WHATIF, "Tests what a higher emsal, or a new hospital, school, shop or road, would do to the estimates. "
                              "Here the colours show the change, not the price."),
                (PAGE_LISTINGS, "Searches the real adverts by total budget, area and zoning. The numbers on the map mark the "
                                "best-value ones: those furthest below their estimate."),
                (PAGE_DATA, "Gives an estimate for every advert in your own file, and can train the model again with them."),
                (PAGE_ABOUT, "Explains the data, the method and the accuracy, and has all the files to download.")]:
            c1, c2, _ = st.columns([1, 3.2, 1.2], vertical_alignment="center")
            c1.page_link(page)
            c2.markdown(T(text))
    limits = T("<b>Remember:</b> the model learned from asking prices, not final sale prices, and it cannot see everything "
               "about a parcel. The result is guidance only, not an official appraisal.")
    html(f"<div class='guide'><h2>{T('Words to know')}</h2>" + guide_table(["Word", "Meaning"], GUIDE_WORDS)
         + f"<p class='key'>{limits}</p></div>")
    footer()


# ----------------------------------------------------------------- navigation
st.logo(district_logo(T("Land Value")), size="large")
if st.session_state.pop("clear_place", False):      # a place chosen on the budget page replaces an earlier search
    st.session_state.place = st.session_state.listing = st.session_state.map_listing = None
keep_choices()
st.segmented_control(T("Language"), ["en", "tr"], format_func=str.upper, required=True, key="lang",
                     label_visibility="collapsed")
PAGE_MAP = st.Page(page_map, title=T("Value map"), icon=":material/map:", default=True)
PAGE_FAIR = st.Page(page_fair, title=T("Price check"), icon=":material/balance:", url_path="price-check")
PAGE_BUDGET = st.Page(page_budget, title=T("Budget search"), icon=":material/search:", url_path="budget")
PAGE_WHATIF = st.Page(page_whatif, title=T("What if"), icon=":material/add_location_alt:", url_path="what-if")
PAGE_LISTINGS = st.Page(page_listings, title=T("Listings"), icon=":material/location_on:", url_path="listings")
PAGE_DATA = st.Page(page_upload, title=T("Your data"), icon=":material/upload_file:", url_path="your-data")
PAGE_GUIDE = st.Page(page_guide, title=T("Guide"), icon=":material/help:", url_path="guide")
PAGE_ABOUT = st.Page(page_about, title=T("About"), icon=":material/info:", url_path="about")
# Guide comes second, because a narrow window hides the last items under "more"
st.navigation([PAGE_MAP, PAGE_GUIDE, PAGE_FAIR, PAGE_BUDGET, PAGE_WHATIF, PAGE_LISTINGS, PAGE_DATA, PAGE_ABOUT],
              position="top").run()
