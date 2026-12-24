# Data dictionary – regression_dataset.csv

Study area: Gölbaşı, Ankara. Listings collected manually from public ads that were published 25 Nov – 18 Dec 2026. Rows: 300 (299 used for modelling). Coordinate system of x_utm/y_utm: EPSG:32636.

Seller names, phone numbers, ad URLs and ad numbers are **not** included (kept privately).

| Column | Group | Unit | Source | Description | Mean | Min | Max |
|---|---|---|---|---|---|---|---|
| `point_id` | id | - | listing | Listing number in this project (No column of the sheet) |  | |  |
| `latitude` | id | degrees | listing | WGS84 latitude of the parcel |  | |  |
| `longitude` | id | degrees | listing | WGS84 longitude of the parcel |  | |  |
| `x_utm` | id | m | computed | Easting, UTM zone 36N (EPSG:32636) |  | |  |
| `y_utm` | id | m | computed | Northing, UTM zone 36N (EPSG:32636) |  | |  |
| `mahalle` | id | - | listing | Neighbourhood / village |  | |  |
| `ilan_tarihi` | id | date | listing | Date the ad was published |  | |  |
| `coord_status` | id | - | computed | exact / approx / check / mahalle_centre – how reliable the location is |  | |  |
| `model_use` | id | 0/1 | computed | 1 = used for modelling, 0 = removed as a local price outlier |  | |  |
| `unit_tl_m2` | target | TL/m² | listing | Asking price per m² = fiyat_tl / m2 | 6.91e+03 | 95.6 | 7.24e+04 |
| `log_unit_tl_m2` | target | ln(TL/m²) | computed | Natural log of unit_tl_m2 – the value the models predict | 8.08 | 4.56 | 11.2 |
| `log_m2` | listing | ln(m²) | listing | Log of parcel area | 7.59 | 4.63 | 11.6 |
| `imar_villa` | listing | 0/1 | listing | Zoning = Villa (reference: Tarla) | 0.337 | 0 | 1 |
| `imar_konut` | listing | 0/1 | listing | Zoning = Konut (housing) | 0.12 | 0 | 1 |
| `imar_other` | listing | 0/1 | listing | Zoning = Ticari, Bağ & Bahçe or not given | 0.1 | 0 | 1 |
| `kaks_emsal` | listing | ratio | listing | Floor-area ratio (KAKS/emsal); missing values filled with the imar-group median | 0.255 | 0.05 | 1.6 |
| `kaks_emsal_missing` | listing | 0/1 | computed | 1 = KAKS was not given in the ad | 0.543 | 0 | 1 |
| `gabari` | listing | m | listing | Maximum building height; missing values filled with the imar-group median | 7.18 | 3.5 | 24.5 |
| `gabari_missing` | listing | 0/1 | computed | 1 = Gabari was not given in the ad | 0.743 | 0 | 1 |
| `gabari_serbest` | listing | 0/1 | listing | 1 = height is 'serbest' (no limit) | 0.04 | 0 | 1 |
| `is_hisseli` | listing | 0/1 | listing | 1 = shared title deed (hisseli tapu) | 0.35 | 0 | 1 |
| `is_hobi` | listing | 0/1 | listing | 1 = hobby garden plot | 0.0467 | 0 | 1 |
| `from_owner` | listing | 0/1 | listing | 1 = sold by the owner (sahibinden), 0 = by an agency | 0.133 | 0 | 1 |
| `dist_motorway_m` | OSM | m | OpenStreetMap | Distance to the nearest motorway / trunk road | 2.21e+03 | 0 | 1.2e+04 |
| `dist_main_road_m` | OSM | m | OpenStreetMap | Distance to the nearest primary / secondary / tertiary road | 483 | 0 | 4.29e+03 |
| `dist_lake_m` | OSM | m | OpenStreetMap | Distance to the nearest big lake (> 1 km²: Mogan, Eymir…) | 7.93e+03 | 0 | 2.09e+04 |
| `dist_school_m` | OSM | m | OpenStreetMap | Distance to the nearest school / kindergarten / university | 4.6e+03 | 10 | 2.31e+04 |
| `dist_health_m` | OSM | m | OpenStreetMap | Distance to the nearest hospital / clinic | 1.41e+04 | 44 | 5.45e+04 |
| `dist_shop_m` | OSM | m | OpenStreetMap | Distance to the nearest supermarket / market / mall | 7.37e+03 | 98 | 3.86e+04 |
| `dist_industry_m` | OSM | m | OpenStreetMap | Distance to the nearest industrial area / quarry | 3.75e+03 | 117 | 1.12e+04 |
| `dist_golbasi_centre_m` | OSM | m | computed | Distance to Gölbaşı Municipality (32.8065 E, 39.7920 N) | 1.57e+04 | 379 | 5.55e+04 |
| `dist_ankara_centre_m` | OSM | m | computed | Distance to Kızılay, Ankara (32.8541 E, 39.9208 N) | 2.87e+04 | 1.22e+04 | 6.89e+04 |
| `n_services_2km` | OSM | count | OpenStreetMap | Schools + shops + health facilities within 2 km | 3.91 | 0 | 78 |
| `elevation_m` | GEE | m | SRTM 30 m (USGS/SRTMGL1_003) | Height above sea level | 1.1e+03 | 974 | 1.38e+03 |
| `slope_deg` | GEE | degrees | SRTM 30 m | Terrain slope | 4.83 | 0 | 18.5 |
| `ndvi` | GEE | -1…1 | Sentinel-2 SR, Jun–Nov 2026 median | Vegetation index (B8−B4)/(B8+B4) | 0.214 | -0.749 | 0.82 |
| `ndbi` | GEE | -1…1 | Sentinel-2 SR, Jun–Nov 2026 median | Built-up index (B11−B8)/(B11+B8) | 0.0329 | -0.461 | 0.327 |
| `built_share_500m` | GEE | 0–1 | ESA WorldCover 2021 (10 m) | Share of built-up land within 500 m | 0.0798 | 0 | 0.75 |
| `crop_share_500m` | GEE | 0–1 | ESA WorldCover 2021 (10 m) | Share of cropland within 500 m | 0.532 | 0 | 0.998 |
| `night_light` | GEE | nW/cm²/sr | VIIRS DNB monthly, 2024–2026 median | Night-time light brightness | 11.4 | 0.51 | 98.5 |