# Gölbaşı Land Value – GIS & ML Decision Support

**A GIS and machine-learning based land parcel valuation system for decision support** for Gölbaşı district (Ankara, Türkiye).
CME434 Final Project · Karabük University · Instructor: Dr. Öğr. Üyesi Sohaib K. M. Abujayyab

**Authors:** Souleymane NDOYE (2110205667) · El Moustapha OVA (2110213629)

🌐 **Web app:** https://golbasi-land-value.streamlit.app
📦 **Zenodo DOI:** *will be added*

---

## What it does
The project predicts the land price per m² (TL/m²) anywhere in Gölbaşı from listing data, OpenStreetMap distances and
Google Earth Engine satellite layers, and publishes the result as an interactive Streamlit app (click-for-value,
fair-price check ±15 %, search, filters, scenarios, price-index map, upload/validate, retrain, downloads).

## Pipeline
| Step | Script | Output |
|---|---|---|
| 1 | GEE Code Editor (`step1_golbasi_sentinel2`) | Sentinel-2 RGB of the study area (image date 2026-09-12) |
| 2 | `notebooks/01_clean_listings.py` | `value_points.gpkg / .geojson / .csv` (cleaned listings, outlier check) |
| 3a | `notebooks/02_osm_features.py` | distances to motorways, main roads, lakes, schools, hospitals, shops, industry, centres |
| 3b | `notebooks/03_gee_features.py` | elevation, slope, NDVI, NDBI, built-up & cropland share (500 m), night lights |
| 4 | `notebooks/04_dataset_moran.py` | `regression_dataset.csv`, `data_dictionary.md`, global Moran's I, LISA |
| 5 | `notebooks/05_models.py` | Random Forest, XGBoost, LightGBM – tuning, spatial block CV (5 km), SHAP |
| 6 | `notebooks/06_value_map.py` | 30 m value map and price-index map (district median = 100) |
| 7 | `app.py` | Streamlit web app (standalone – no GEE/Google calls at runtime) |

## Main results (100 listings, Dec 2026)
- Global Moran's I of log price/m² = **0.65** (p = 0.001) – strong spatial clustering
- Best model **LightGBM**: spatial block CV **R² = 0.81**, RMSE ≈ 4,750 TL/m²; no spatial autocorrelation left in the residuals
- Most important features (SHAP): distance to shops and hospitals, gabari, parcel size, distance to Ankara centre

## Run it yourself
```bash
pip install -r requirements.txt
streamlit run app.py
```
To rebuild everything from the raw listings, run the scripts in `notebooks/` in order (01 → 06).
Steps 02/03/06 need internet (Overpass API, Google Earth Engine account).

## Data and privacy
Listings were collected manually from publicly visible ads (no scraping). Only the variables the model needs are
published (coordinates, price, m², zoning, date and derived features). Seller names, phone numbers, ad URLs and
ad numbers are **not** in this repository.

## Disclaimer
Educational project. Values are model estimates based on asking prices, not official or licensed valuations.
