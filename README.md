# A GIS and ML-Based Land Parcel Valuation System for Decision Support

**Gölbaşı Land Value** (Gölbaşı district, Ankara, Türkiye)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25430172.svg)](https://doi.org/10.5281/zenodo.25430172)

Course: CME434 Geographic Information Systems, Karabük University  
Supervisor: Dr. Öğr. Üyesi Sohaib K. M. Abujayyab

**Authors:** Souleymane NDOYE (2110205667) · El Moustapha OVA (2110213629)

🌐 **Web app:** https://golbasi-land-value.streamlit.app
📦 **Zenodo DOI:** [10.5281/zenodo.25430172](https://doi.org/10.5281/zenodo.25430172)

---

## What it does
The project predicts the land price per m² (TL/m²) anywhere in Gölbaşı from listing data, OpenStreetMap distances and
Google Earth Engine satellite layers, and publishes the result as an interactive Streamlit app in English and Turkish.

| Page | What it does |
|---|---|
| Value map | Click any place, or the dot of a listing, for the estimated price, the listing's details and the reasons for the estimate. Price per m² or price index (district median = 100), with a filter by value class |
| Guide | A short guide for first-time visitors: how to start, what the colours mean and what each page does |
| Price check | Enter a parcel or choose a listing: **underpriced**, **fair** (within ±15 % of the estimate) or **overpriced** |
| Budget search | The places that fit a total budget, and the 10 with the best access for their price |
| What if | Scenarios: a higher emsal, or a new hospital, school, shop, road or metro station |
| Listings | Search the listings by total budget, area, zoning and value class; the best-value ones are numbered on the map |
| Your data | Upload CSV or GeoJSON, check it, predict, retrain, and compare the accuracy before and after with the model version and date |
| About | Method, accuracy, figures and all downloads |

The app runs on its own files only. The street map behind the land values is optional and can be switched off on every map.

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

## Main results (300 listings collected 7–19 Dec 2026, 299 used for the model)
- Global Moran's I of log price/m² = **0.713** (p = 0.001, KNN k = 8) – strong spatial clustering
- Spatial block CV (5 folds, 5 km blocks), R² on log price/m²:
  Random Forest 0.786 · **XGBoost 0.815 (best)** · LightGBM 0.813
- XGBoost: RMSE ≈ 6,720 TL/m², MAE ≈ 2,900 TL/m²; residual Moran's I = 0.145 (p = 0.001), so some spatial pattern is left
- Most important features (SHAP): distance to health facilities, KAKS/emsal, distance to Ankara centre, distance to shops, parcel size
- Value map (typical 1,000 m² Tarla parcel): district median ≈ 1,070 TL/m², 90 % of cells between 660 and 5,440 TL/m²

## Run it yourself
```bash
pip install -r requirements.txt
streamlit run app.py
```
To rebuild the results, install the extra packages of the pipeline and run the scripts in `notebooks/` in order:
```bash
pip install -r requirements-pipeline.txt
```
- `05_models.py` runs with the files in this repository.
- `02` and `03` start from `outputs/value_points.gpkg` and need internet: Overpass API (OpenStreetMap) and a Google Earth
  Engine account. They create the intermediate files in `data/`, which are not published.
- `04` and `06` use those intermediate files, and `06` also needs the Google Earth Engine account.
- `01_clean_listings.py` needs `data/listings_raw.csv`. It holds the ad numbers and URLs, so it is **not published**. Its
  result, without those columns, is `outputs/value_points.*`.

## Data files (`outputs/`)
| File | Content |
|---|---|
| `value_points.csv` / `.geojson` / `.shp` | The 300 listings as points (WGS 84). The shapefile shortens column names to 10 characters |
| `value_points.gpkg` | Layer `value_points` (the same) and layer `value_points_features` (with all model features) |
| `regression_dataset.csv` | One row per listing: coordinates, target and all features |
| `data_dictionary.md` | Name, unit and source of every column |

## Data and privacy
Listings were collected manually from publicly visible ads (no scraping). Only the variables the model needs are
published (coordinates, price, m², zoning, date and derived features). Seller names, phone numbers, ad URLs and
ad numbers are **not** in this repository.

## Disclaimer
Educational project. The values are model estimates based on asking prices. They are guidance only, not an official
appraisal by a licensed valuation expert.

## Contributions
- **Souleymane NDOYE (2110205667):** study area and Sentinel-2 image, listing collection, GIS and satellite features, models, value map, web app
- **El Moustapha OVA (2110213629):** listing collection and coordinate checks, data cleaning, report, documentation
