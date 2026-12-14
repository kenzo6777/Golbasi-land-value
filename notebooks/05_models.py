"""
CME434 Final Project – Step 5: machine-learning models, spatial block CV and SHAP
---------------------------------------------------------------------------------
Input : outputs/regression_dataset.csv  (04_dataset_moran.py)
Output: models/best_model.joblib          final model trained on all listings (used by the map + app)
        models/model_<name>.joblib        the three tuned models
        models/model_info.json            features, metrics, settings (read by the app)
        outputs/model_results.csv         R², RMSE, MAE of every model (spatial CV and random CV)
        outputs/oof_predictions.csv       out-of-fold prediction for every listing
        outputs/fig_cv_blocks.png         map of the spatial CV folds
        outputs/fig_observed_predicted.png
        outputs/fig_shap_summary.png      SHAP beeswarm (best model)
        outputs/fig_shap_importance.png   mean |SHAP| bar chart
        outputs/shap_importance.csv

Target: log(price per m²). Metrics are given in log units and in TL/m².
Spatial block CV: the area is cut into 5 km × 5 km blocks; whole blocks are left out together,
so the model is always tested on places it has not seen (honest for a map).

Run from the CME34 folder:
    python NOTEBOOK/05_models.py
"""
from pathlib import Path
import json
import time
import warnings

import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupKFold, KFold, RandomizedSearchCV, cross_val_predict
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
import shap

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
OUT, MODELS = ROOT / "outputs", ROOT / "models"
MODELS.mkdir(exist_ok=True)
SEED = 42
BLOCK_M = 5000          # size of the spatial CV blocks (metres)
N_FOLDS = 5
N_ITER = 25             # random-search settings tried per model

# ----------------------------------------------------------------- data
df = pd.read_csv(OUT / "regression_dataset.csv")
df = df[df.model_use == 1].reset_index(drop=True)
ID = ["point_id", "latitude", "longitude", "x_utm", "y_utm", "mahalle", "ilan_tarihi", "coord_status", "model_use"]
TARGET = "log_unit_tl_m2"
FEATURES = [c for c in df.columns if c not in ID + ["unit_tl_m2", TARGET]]
X, y = df[FEATURES], df[TARGET]
print(f"Listings: {len(df)}   features: {len(FEATURES)}")

# ----------------------------------------------------------------- spatial blocks
bx = (df.x_utm // BLOCK_M).astype(int)
by = (df.y_utm // BLOCK_M).astype(int)
blocks = bx.astype(str) + "_" + by.astype(str)
groups = pd.factorize(blocks)[0]
spatial_cv = GroupKFold(n_splits=N_FOLDS)
fold_of = np.zeros(len(df), int)
for k, (_, te) in enumerate(spatial_cv.split(X, y, groups)):
    fold_of[te] = k + 1
random_cv = KFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
print(f"Spatial blocks: {len(np.unique(groups))} blocks of {BLOCK_M / 1000:.0f} km, {N_FOLDS} folds "
      f"(points per fold: {np.bincount(fold_of)[1:].tolist()})")

# ----------------------------------------------------------------- models + search spaces
MODELS_DEF = {
    "RandomForest": (
        RandomForestRegressor(random_state=SEED, n_jobs=-1),
        {"n_estimators": [300, 500, 800], "max_depth": [None, 4, 6, 8, 12],
         "min_samples_leaf": [1, 2, 3, 5], "max_features": [0.3, 0.5, 0.7, 1.0]}),
    "XGBoost": (
        XGBRegressor(random_state=SEED, n_jobs=-1, objective="reg:squarederror", verbosity=0),
        {"n_estimators": [200, 400, 700], "max_depth": [2, 3, 4, 5], "learning_rate": [0.02, 0.05, 0.1],
         "subsample": [0.7, 0.85, 1.0], "colsample_bytree": [0.5, 0.7, 1.0],
         "min_child_weight": [1, 3, 5], "reg_lambda": [0.5, 1, 5]}),
    "LightGBM": (
        LGBMRegressor(random_state=SEED, n_jobs=-1, verbose=-1),
        {"n_estimators": [200, 400, 700], "num_leaves": [4, 8, 15], "max_depth": [-1, 3, 5],
         "learning_rate": [0.02, 0.05, 0.1], "min_child_samples": [3, 5, 8, 12],
         "subsample": [0.7, 0.85, 1.0], "subsample_freq": [1], "colsample_bytree": [0.5, 0.7, 1.0],
         "reg_lambda": [0, 1, 5]}),
}


def scores(y_true, y_pred):
    tl_true, tl_pred = np.exp(y_true), np.exp(y_pred)
    return {"R2_log": r2_score(y_true, y_pred),
            "RMSE_log": mean_squared_error(y_true, y_pred) ** 0.5,
            "R2_TL": r2_score(tl_true, tl_pred),
            "RMSE_TL_m2": mean_squared_error(tl_true, tl_pred) ** 0.5,
            "MAE_TL_m2": mean_absolute_error(tl_true, tl_pred),
            "MAPE_%": float(np.mean(np.abs(tl_pred - tl_true) / tl_true) * 100)}


rows, oof, fitted, best_params = [], {}, {}, {}
for name, (est, space) in MODELS_DEF.items():
    t0 = time.time()
    # 1) tuning – every setting is judged with the spatial block CV
    search = RandomizedSearchCV(est, space, n_iter=N_ITER, cv=spatial_cv, random_state=SEED,
                                scoring="neg_root_mean_squared_error", n_jobs=1)
    search.fit(X, y, groups=groups)
    best = search.best_estimator_
    best_params[name] = search.best_params_
    # 2) out-of-fold predictions with the chosen settings
    pred_sp = cross_val_predict(best, X, y, cv=spatial_cv, groups=groups)
    pred_rd = cross_val_predict(best, X, y, cv=random_cv)
    oof[name] = pred_sp
    rows.append({"model": name, "cv": "spatial block", **scores(y, pred_sp)})
    rows.append({"model": name, "cv": "random (optimistic)", **scores(y, pred_rd)})
    # 3) final model on all listings
    fitted[name] = best.fit(X, y)
    joblib.dump(fitted[name], MODELS / f"model_{name}.joblib")
    print(f"  {name:12s} spatial R² = {rows[-2]['R2_log']:.3f}   RMSE = {rows[-2]['RMSE_TL_m2']:,.0f} TL/m²"
          f"   ({time.time() - t0:.0f} s)")

res = pd.DataFrame(rows)
res.round(4).to_csv(OUT / "model_results.csv", index=False)
spatial = res[res.cv == "spatial block"].set_index("model")
best_name = spatial["RMSE_log"].idxmin()
best_model = fitted[best_name]
joblib.dump(best_model, MODELS / "best_model.joblib")

# out-of-fold table
o = df[["point_id", "mahalle", "unit_tl_m2", TARGET]].copy()
o["fold"] = fold_of
for name, p in oof.items():
    o[f"pred_{name}_tl_m2"] = np.exp(p).round(0)
o["residual_log_best"] = y - oof[best_name]
o.to_csv(OUT / "oof_predictions.csv", index=False)

# residual spread -> used by the app for the ±15 % "fair price" check and a prediction interval
resid_sd = float(np.std(o["residual_log_best"]))

# spatial autocorrelation left in the residuals
try:
    import geopandas as gpd
    from libpysal.weights import KNN
    from esda.moran import Moran
    g = gpd.GeoDataFrame(o, geometry=gpd.points_from_xy(df.x_utm, df.y_utm), crs=32636)
    w = KNN.from_dataframe(g, k=8); w.transform = "r"
    m_res = Moran(o["residual_log_best"].values, w, permutations=999)
    moran_resid = {"I": round(float(m_res.I), 4), "p": round(float(m_res.p_sim), 4)}
except Exception:
    moran_resid = None

info = {
    "best_model": best_name,
    "target": TARGET,
    "features": FEATURES,
    "n_listings": int(len(df)),
    "cv": f"GroupKFold {N_FOLDS} folds on {BLOCK_M} m spatial blocks",
    "metrics_spatial_cv": spatial.round(4).reset_index().to_dict(orient="records"),
    "best_params": {k: {p: (v if not isinstance(v, np.generic) else v.item()) for p, v in d.items()}
                    for k, d in best_params.items()},
    "residual_sd_log": round(resid_sd, 4),
    "moran_residuals": moran_resid,
    "median_unit_tl_m2": float(df.unit_tl_m2.median()),
    "feature_medians": {c: float(X[c].median()) for c in FEATURES},
}
(MODELS / "model_info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")

# ----------------------------------------------------------------- figures
# CV blocks
fig, ax = plt.subplots(figsize=(6, 7))
sc = ax.scatter(df.x_utm / 1000, df.y_utm / 1000, c=fold_of, cmap="tab10", vmin=1, vmax=10, s=35, edgecolor="k", lw=0.4)
for xv in np.arange((df.x_utm.min() // BLOCK_M) * BLOCK_M, df.x_utm.max() + BLOCK_M, BLOCK_M):
    ax.axvline(xv / 1000, color="grey", lw=0.3)
for yv in np.arange((df.y_utm.min() // BLOCK_M) * BLOCK_M, df.y_utm.max() + BLOCK_M, BLOCK_M):
    ax.axhline(yv / 1000, color="grey", lw=0.3)
for k in range(1, N_FOLDS + 1):
    ax.scatter([], [], color=plt.cm.tab10((k - 1) / 9), label=f"fold {k}")
ax.legend(fontsize=8, loc="lower left")
ax.set_xlabel("Easting (km, UTM 36N)"); ax.set_ylabel("Northing (km)")
ax.set_title(f"Spatial block cross-validation ({BLOCK_M / 1000:.0f} km blocks)")
fig.tight_layout(); fig.savefig(OUT / "fig_cv_blocks.png", dpi=200); plt.close(fig)

# observed vs predicted
fig, axes = plt.subplots(1, 3, figsize=(13, 4.5), sharex=True, sharey=True)
lims = [np.exp(y.min()) * 0.8, np.exp(y.max()) * 1.2]
for ax, name in zip(axes, MODELS_DEF):
    ax.scatter(np.exp(y), np.exp(oof[name]), s=22, edgecolor="k", lw=0.3, alpha=0.8)
    ax.plot(lims, lims, "k--", lw=0.8)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lims); ax.set_ylim(lims)
    r = spatial.loc[name]
    ax.set_title(f"{name}{' (best)' if name == best_name else ''}\nR² = {r.R2_log:.2f}  RMSE = {r.RMSE_TL_m2:,.0f} TL/m²",
                 fontsize=10)
    ax.set_xlabel("observed TL/m²")
axes[0].set_ylabel("predicted TL/m² (spatial CV)")
fig.tight_layout(); fig.savefig(OUT / "fig_observed_predicted.png", dpi=200); plt.close(fig)

# SHAP
explainer = shap.TreeExplainer(best_model)
sv = explainer.shap_values(X)
imp = pd.Series(np.abs(sv).mean(axis=0), index=FEATURES).sort_values(ascending=False)
imp.rename("mean_abs_shap").to_csv(OUT / "shap_importance.csv")
shap.summary_plot(sv, X, show=False, max_display=15)
plt.title(f"SHAP values – {best_name} (effect on log price per m²)", fontsize=10)
plt.tight_layout(); plt.savefig(OUT / "fig_shap_summary.png", dpi=200, bbox_inches="tight"); plt.close()
shap.summary_plot(sv, X, plot_type="bar", show=False, max_display=15)
plt.title(f"Mean |SHAP| – {best_name}", fontsize=10)
plt.tight_layout(); plt.savefig(OUT / "fig_shap_importance.png", dpi=200, bbox_inches="tight"); plt.close()

# ----------------------------------------------------------------- summary
print("\n===== SPATIAL BLOCK CV (honest) =====")
print(spatial[["R2_log", "RMSE_log", "RMSE_TL_m2", "MAE_TL_m2", "MAPE_%"]].round(3).to_string())
print("\n===== RANDOM CV (for comparison – usually too optimistic) =====")
print(res[res.cv != "spatial block"].set_index("model")[["R2_log", "RMSE_TL_m2"]].round(3).to_string())
print(f"\nBest model: {best_name}")
if moran_resid:
    print(f"Moran's I of its residuals: I = {moran_resid['I']}, p = {moran_resid['p']}"
          f"  ({'some spatial pattern left' if moran_resid['p'] < 0.05 else 'no significant spatial pattern left'})")
print("\nMost important features (SHAP):")
print(imp.head(8).round(3).to_string())
print("\nSaved: models/best_model.joblib, models/model_info.json, outputs/model_results.csv, oof_predictions.csv,")
print("       fig_cv_blocks.png, fig_observed_predicted.png, fig_shap_summary.png, fig_shap_importance.png")
