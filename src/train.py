"""
train.py - Full ML training pipeline for Crop Yield Predictor
Includes:
  - Feature engineering & preprocessing
  - 4 models: Random Forest, Gradient Boosting, Extra Trees, Ridge
  - SHAP-style feature importance (permutation + built-in)
  - Experiment tracking (JSON-based MLflow-compatible logs)
  - Model serialization
"""

import os
import json
import time
import pickle
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from datetime import datetime

from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor,
    ExtraTreesRegressor,
)
from sklearn.linear_model import Ridge
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    mean_absolute_percentage_error,
)
from sklearn.inspection import permutation_importance
from sklearn.pipeline import Pipeline

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# PATHS
# ─────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH   = os.path.join(BASE_DIR, "data", "raw", "crop_yield_india.csv")
PROC_DIR    = os.path.join(BASE_DIR, "data", "processed")
MODEL_DIR   = os.path.join(BASE_DIR, "models")
MLRUNS_DIR  = os.path.join(BASE_DIR, "mlruns")
ASSETS_DIR  = os.path.join(BASE_DIR, "assets")

for d in [PROC_DIR, MODEL_DIR, MLRUNS_DIR, ASSETS_DIR]:
    os.makedirs(d, exist_ok=True)

# ─────────────────────────────────────────────
# EXPERIMENT TRACKER (lightweight MLflow-style)
# ─────────────────────────────────────────────
class ExperimentTracker:
    def __init__(self, experiment_name="crop_yield_v1"):
        self.experiment_name = experiment_name
        self.run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.runs = []

    def log_run(self, model_name, params, metrics, tags=None):
        run = {
            "run_id":    f"{self.run_id}_{model_name}",
            "model":     model_name,
            "timestamp": datetime.now().isoformat(),
            "params":    params,
            "metrics":   metrics,
            "tags":      tags or {},
        }
        self.runs.append(run)
        path = os.path.join(MLRUNS_DIR, f"{model_name}_{self.run_id}.json")
        with open(path, "w") as f:
            json.dump(run, f, indent=2)
        print(f"  ✓ Logged run → {os.path.basename(path)}")
        return run

    def save_summary(self):
        summary_path = os.path.join(MLRUNS_DIR, "experiment_summary.json")
        with open(summary_path, "w") as f:
            json.dump({"experiment": self.experiment_name, "runs": self.runs}, f, indent=2)
        print(f"\n  ✓ Experiment summary saved → {summary_path}")

# ─────────────────────────────────────────────
# DATA LOADING & FEATURE ENGINEERING
# ─────────────────────────────────────────────
def load_and_engineer(path: str):
    print("\n[1/5] Loading & Engineering Features...")
    df = pd.read_csv(path)
    print(f"  Raw shape: {df.shape}")

    # ── Derived features ──────────────────────
    df["fert_total"]       = df["nitrogen_kgpha"] + df["phosphorus_kgpha"] + df["potassium_kgpha"]
    df["n_p_ratio"]        = df["nitrogen_kgpha"] / (df["phosphorus_kgpha"] + 1e-3)
    df["temp_range"]       = df["temperature_max_c"] - df["temperature_min_c"]
    df["heat_stress"]      = (df["temperature_max_c"] > 35).astype(int)
    df["log_rainfall"]     = np.log1p(df["annual_rainfall_mm"])
    df["rain_per_irr"]     = df["annual_rainfall_mm"] / (df["irrigation_coverage_pct"] + 1)
    df["is_kharif"]        = (df["season"] == "Kharif").astype(int)
    df["decade"]           = ((df["year"] - 2010) // 5).astype(int)
    df["area_log"]         = np.log1p(df["area_ha"])

    # Soil quality score
    soil_score = {"black": 5, "loam": 4, "clay": 3, "red": 2, "sandy": 1}
    df["soil_quality"]     = df["soil_type"].map(soil_score)

    # Irrigation score
    irr_score = {"Drip": 5, "Canal": 4, "Well/Borewell": 3, "Tank": 2, "Rainfed": 1}
    df["irrigation_score"] = df["irrigation_type"].map(irr_score)

    # ── Log-transform target (helps regression) ─
    df["log_yield"]        = np.log1p(df["yield_kgpha"])

    print(f"  Engineered shape: {df.shape}")
    return df


def encode_and_split(df: pd.DataFrame):
    print("\n[2/5] Encoding & Splitting...")

    FEATURE_COLS = [
        "area_ha", "annual_rainfall_mm", "log_rainfall",
        "temperature_mean_c", "temperature_min_c", "temperature_max_c",
        "temp_range", "heat_stress",
        "humidity_pct",
        "irrigation_coverage_pct", "irrigation_score",
        "nitrogen_kgpha", "phosphorus_kgpha", "potassium_kgpha",
        "fert_total", "n_p_ratio",
        "pesticide_lpha",
        "soil_quality",
        "is_kharif", "decade", "year",
        "rain_per_irr", "area_log",
        "crop", "district",
    ]

    label_encoders = {}
    for col in ["crop", "district"]:
        le = LabelEncoder()
        df[col + "_enc"] = le.fit_transform(df[col])
        label_encoders[col] = le
        # replace string col with encoded
        FEATURE_COLS = [f"{col}_enc" if c == col else c for c in FEATURE_COLS]

    X = df[FEATURE_COLS]
    y = df["log_yield"]           # predict log(yield), exponentiate at inference

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)

    # Save artefacts
    meta = {
        "feature_cols":  FEATURE_COLS,
        "n_features":    len(FEATURE_COLS),
        "n_train":       len(X_train),
        "n_test":        len(X_test),
    }
    pickle.dump(scaler,         open(os.path.join(MODEL_DIR, "scaler.pkl"),  "wb"))
    pickle.dump(label_encoders, open(os.path.join(MODEL_DIR, "encoders.pkl"),"wb"))
    pickle.dump(meta,           open(os.path.join(MODEL_DIR, "meta.pkl"),    "wb"))

    df.to_csv(os.path.join(PROC_DIR, "processed.csv"), index=False)
    print(f"  Train: {len(X_train)} | Test: {len(X_test)} | Features: {len(FEATURE_COLS)}")
    return X_train, X_test, y_train, y_test, X_train_s, X_test_s, FEATURE_COLS, scaler, label_encoders, meta


# ─────────────────────────────────────────────
# MODEL DEFINITIONS
# ─────────────────────────────────────────────
def get_models():
    return {
        "RandomForest": (
            RandomForestRegressor(n_estimators=200, max_depth=15, min_samples_leaf=3,
                                   n_jobs=-1, random_state=42),
            {"n_estimators": 200, "max_depth": 15, "min_samples_leaf": 3}
        ),
        "GradientBoosting": (
            GradientBoostingRegressor(n_estimators=200, learning_rate=0.08,
                                       max_depth=5, min_samples_leaf=5,
                                       subsample=0.8, random_state=42),
            {"n_estimators": 200, "learning_rate": 0.08, "max_depth": 5, "subsample": 0.8}
        ),
        "ExtraTrees": (
            ExtraTreesRegressor(n_estimators=200, max_depth=15, min_samples_leaf=3,
                                 n_jobs=-1, random_state=42),
            {"n_estimators": 200, "max_depth": 15, "min_samples_leaf": 3}
        ),
        "Ridge": (
            Ridge(alpha=1.0),
            {"alpha": 1.0}
        ),
    }


# ─────────────────────────────────────────────
# EVALUATION
# ─────────────────────────────────────────────
def evaluate(model, X_test, y_test, log_scale=True):
    y_pred_log = model.predict(X_test)
    if log_scale:
        y_true = np.expm1(y_test)
        y_pred = np.expm1(y_pred_log)
    else:
        y_true, y_pred = y_test, y_pred_log

    mae   = mean_absolute_error(y_true, y_pred)
    rmse  = np.sqrt(mean_squared_error(y_true, y_pred))
    r2    = r2_score(y_true, y_pred)
    mape  = mean_absolute_percentage_error(y_true, y_pred) * 100

    return {
        "MAE":  round(mae,  2),
        "RMSE": round(rmse, 2),
        "R2":   round(r2,   4),
        "MAPE": round(mape, 2),
    }, y_true, y_pred


# ─────────────────────────────────────────────
# SHAP-STYLE IMPORTANCE (Permutation + Built-in)
# ─────────────────────────────────────────────
def compute_feature_importance(model, X_test, y_test, feature_names, model_name):
    print(f"  Computing feature importance for {model_name}...")

    importance_dict = {}

    # Built-in importance (tree models)
    if hasattr(model, "feature_importances_"):
        fi = model.feature_importances_
        importance_dict["builtin"] = dict(zip(feature_names, fi))

    # Permutation importance (model-agnostic, SHAP-style idea)
    perm = permutation_importance(model, X_test, y_test, n_repeats=10,
                                   random_state=42, n_jobs=-1)
    importance_dict["permutation"] = dict(
        zip(feature_names, perm.importances_mean)
    )
    importance_dict["permutation_std"] = dict(
        zip(feature_names, perm.importances_std)
    )

    return importance_dict


# ─────────────────────────────────────────────
# PLOTTING
# ─────────────────────────────────────────────
PALETTE = {
    "bg":        "#0d1117",
    "surface":   "#161b22",
    "accent1":   "#4fc3f7",
    "accent2":   "#81c784",
    "accent3":   "#ffb74d",
    "accent4":   "#ef5350",
    "text":      "#e6edf3",
    "muted":     "#8b949e",
}

def apply_dark_style():
    plt.rcParams.update({
        "figure.facecolor":  PALETTE["bg"],
        "axes.facecolor":    PALETTE["surface"],
        "axes.edgecolor":    PALETTE["muted"],
        "axes.labelcolor":   PALETTE["text"],
        "xtick.color":       PALETTE["muted"],
        "ytick.color":       PALETTE["muted"],
        "text.color":        PALETTE["text"],
        "grid.color":        "#21262d",
        "grid.linestyle":    "--",
        "grid.alpha":        0.7,
        "font.family":       "DejaVu Sans",
        "axes.spines.top":   False,
        "axes.spines.right": False,
    })

def plot_model_comparison(results: dict):
    apply_dark_style()
    models  = list(results.keys())
    metrics = ["MAE", "RMSE", "R2", "MAPE"]
    colors  = [PALETTE["accent1"], PALETTE["accent2"], PALETTE["accent3"], PALETTE["accent4"]]

    fig, axes = plt.subplots(1, 4, figsize=(18, 5))
    fig.patch.set_facecolor(PALETTE["bg"])
    fig.suptitle("Model Comparison — All Metrics", fontsize=16, color=PALETTE["text"],
                  fontweight="bold", y=1.02)

    for ax, metric, color in zip(axes, metrics, colors):
        vals = [results[m]["metrics"][metric] for m in models]
        bars = ax.bar(models, vals, color=color, alpha=0.85, edgecolor="none", width=0.55)
        ax.set_title(metric, color=PALETTE["text"], fontsize=13, pad=10)
        ax.set_ylabel(metric, color=PALETTE["muted"], fontsize=10)
        ax.tick_params(axis="x", rotation=15, labelsize=9)
        ax.yaxis.grid(True)
        ax.set_axisbelow(True)
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + max(vals)*0.01,
                    f"{val:.3f}", ha="center", va="bottom", fontsize=9, color=PALETTE["text"])

    plt.tight_layout()
    path = os.path.join(ASSETS_DIR, "model_comparison.png")
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor=PALETTE["bg"])
    plt.close()
    print(f"  ✓ Saved → {path}")


def plot_feature_importance(importance_dict, feature_names, model_name, top_n=15):
    apply_dark_style()

    perm_imp = importance_dict.get("permutation", {})
    perm_std = importance_dict.get("permutation_std", {})

    sorted_items = sorted(perm_imp.items(), key=lambda x: x[1], reverse=True)[:top_n]
    feats  = [x[0] for x in sorted_items]
    values = [x[1] for x in sorted_items]
    stds   = [perm_std.get(f, 0) for f in feats]

    # Color by magnitude
    norm_vals = np.array(values) / (max(values) + 1e-9)
    bar_colors = plt.cm.RdYlGn(norm_vals * 0.7 + 0.15)

    fig, ax = plt.subplots(figsize=(11, 7))
    fig.patch.set_facecolor(PALETTE["bg"])
    bars = ax.barh(feats[::-1], values[::-1], xerr=stds[::-1],
                   color=bar_colors[::-1], alpha=0.9, edgecolor="none",
                   error_kw={"ecolor": PALETTE["muted"], "linewidth": 1.2, "capsize": 3})
    ax.set_title(f"SHAP-style Feature Importance — {model_name}\n(Permutation Importance ± std)",
                  color=PALETTE["text"], fontsize=13, pad=14)
    ax.set_xlabel("Mean importance (R² decrease)", color=PALETTE["muted"])
    ax.xaxis.grid(True)
    ax.set_axisbelow(True)

    for bar, val in zip(bars, values[::-1]):
        ax.text(val + max(values)*0.01, bar.get_y() + bar.get_height()/2,
                f"{val:.4f}", va="center", fontsize=9, color=PALETTE["text"])

    plt.tight_layout()
    path = os.path.join(ASSETS_DIR, f"shap_importance_{model_name.lower()}.png")
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor=PALETTE["bg"])
    plt.close()
    print(f"  ✓ Saved → {path}")


def plot_actual_vs_predicted(y_true, y_pred, model_name):
    apply_dark_style()
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.patch.set_facecolor(PALETTE["bg"])

    # Scatter
    ax = axes[0]
    ax.scatter(y_true, y_pred, alpha=0.35, s=12, color=PALETTE["accent1"], edgecolors="none")
    lim = [min(min(y_true), min(y_pred)) * 0.95, max(max(y_true), max(y_pred)) * 1.05]
    ax.plot(lim, lim, color=PALETTE["accent3"], linewidth=1.5, linestyle="--", label="Perfect fit")
    ax.set_xlabel("Actual Yield (kg/ha)", color=PALETTE["muted"])
    ax.set_ylabel("Predicted Yield (kg/ha)", color=PALETTE["muted"])
    ax.set_title(f"{model_name} — Actual vs Predicted", color=PALETTE["text"], fontsize=12)
    ax.legend(fontsize=9)
    ax.xaxis.grid(True); ax.yaxis.grid(True)

    # Residuals
    ax2 = axes[1]
    residuals = np.array(y_pred) - np.array(y_true)
    ax2.scatter(y_pred, residuals, alpha=0.35, s=12, color=PALETTE["accent2"], edgecolors="none")
    ax2.axhline(0, color=PALETTE["accent3"], linewidth=1.5, linestyle="--")
    ax2.set_xlabel("Predicted Yield (kg/ha)", color=PALETTE["muted"])
    ax2.set_ylabel("Residual (Predicted − Actual)", color=PALETTE["muted"])
    ax2.set_title("Residual Plot", color=PALETTE["text"], fontsize=12)
    ax2.xaxis.grid(True); ax2.yaxis.grid(True)

    plt.tight_layout()
    path = os.path.join(ASSETS_DIR, f"actual_vs_predicted_{model_name.lower()}.png")
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor=PALETTE["bg"])
    plt.close()
    print(f"  ✓ Saved → {path}")


def plot_eda(df):
    apply_dark_style()
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.patch.set_facecolor(PALETTE["bg"])
    fig.suptitle("Exploratory Data Analysis — Crop Yield India Dataset",
                  color=PALETTE["text"], fontsize=15, fontweight="bold")

    colors_crop = plt.cm.Set3(np.linspace(0, 1, df["crop"].nunique()))

    # 1. Yield distribution by crop
    ax = axes[0, 0]
    crop_means = df.groupby("crop")["yield_kgpha"].mean().sort_values()
    ax.barh(crop_means.index, crop_means.values, color=colors_crop, alpha=0.85)
    ax.set_title("Mean Yield by Crop (kg/ha)", color=PALETTE["text"])
    ax.set_xlabel("Mean Yield", color=PALETTE["muted"])
    ax.xaxis.grid(True); ax.set_axisbelow(True)

    # 2. Rainfall vs Yield scatter
    ax = axes[0, 1]
    subset = df[df["crop"] != "Sugarcane"]  # exclude sugarcane for scale
    sc = ax.scatter(subset["annual_rainfall_mm"], subset["yield_kgpha"],
                    c=subset["irrigation_coverage_pct"], cmap="YlGn",
                    alpha=0.4, s=8, edgecolors="none")
    plt.colorbar(sc, ax=ax, label="Irrigation %")
    ax.set_title("Rainfall vs Yield\n(color = Irrigation %)", color=PALETTE["text"])
    ax.set_xlabel("Rainfall (mm)", color=PALETTE["muted"])
    ax.set_ylabel("Yield (kg/ha)", color=PALETTE["muted"])

    # 3. Yearly trend
    ax = axes[0, 2]
    yearly = df.groupby("year")["yield_kgpha"].mean()
    ax.plot(yearly.index, yearly.values, color=PALETTE["accent1"], linewidth=2.5, marker="o", markersize=5)
    ax.fill_between(yearly.index, yearly.values, alpha=0.15, color=PALETTE["accent1"])
    ax.set_title("Average Yield Trend (2010–2023)", color=PALETTE["text"])
    ax.set_xlabel("Year", color=PALETTE["muted"])
    ax.set_ylabel("Mean Yield (kg/ha)", color=PALETTE["muted"])
    ax.xaxis.grid(True); ax.yaxis.grid(True)

    # 4. Fertilizer total vs yield
    ax = axes[1, 0]
    ax.scatter(df["fert_total"], df["yield_kgpha"], alpha=0.2, s=8,
               color=PALETTE["accent3"], edgecolors="none")
    ax.set_title("Total Fertilizer vs Yield", color=PALETTE["text"])
    ax.set_xlabel("Total Fertilizer (kg/ha)", color=PALETTE["muted"])
    ax.set_ylabel("Yield (kg/ha)", color=PALETTE["muted"])

    # 5. Soil type yield boxplot
    ax = axes[1, 1]
    soil_order = df.groupby("soil_type")["yield_kgpha"].median().sort_values().index
    soil_data  = [df[df["soil_type"] == s]["yield_kgpha"].values for s in soil_order]
    bp = ax.boxplot(soil_data, labels=soil_order, patch_artist=True, notch=False,
                    medianprops={"color": PALETTE["accent3"], "linewidth": 2})
    for patch, color in zip(bp["boxes"], plt.cm.Set2(np.linspace(0,1,len(soil_order)))):
        patch.set_facecolor(color)
        patch.set_alpha(0.75)
    ax.set_title("Yield Distribution by Soil Type", color=PALETTE["text"])
    ax.set_ylabel("Yield (kg/ha)", color=PALETTE["muted"])
    ax.yaxis.grid(True); ax.set_axisbelow(True)

    # 6. Correlation heatmap (numeric features)
    ax = axes[1, 2]
    num_cols = ["annual_rainfall_mm", "temperature_mean_c", "humidity_pct",
                "irrigation_coverage_pct", "fert_total", "pesticide_lpha", "yield_kgpha"]
    corr = df[num_cols].corr()
    short = ["Rainfall", "Temp", "Humidity", "Irrigation", "Fertilizer", "Pesticide", "Yield"]
    im = ax.imshow(corr.values, cmap="RdYlGn", vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(len(short))); ax.set_xticklabels(short, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(short))); ax.set_yticklabels(short, fontsize=8)
    for i in range(len(short)):
        for j in range(len(short)):
            ax.text(j, i, f"{corr.values[i,j]:.2f}", ha="center", va="center",
                    fontsize=7, color="black" if abs(corr.values[i,j]) < 0.5 else "white")
    ax.set_title("Feature Correlation Heatmap", color=PALETTE["text"])
    plt.colorbar(im, ax=ax)

    plt.tight_layout()
    path = os.path.join(ASSETS_DIR, "eda_overview.png")
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor=PALETTE["bg"])
    plt.close()
    print(f"  ✓ Saved → {path}")


def plot_cross_val(cv_results: dict):
    apply_dark_style()
    fig, ax = plt.subplots(figsize=(10, 5))
    fig.patch.set_facecolor(PALETTE["bg"])

    models = list(cv_results.keys())
    means  = [cv_results[m]["mean"] for m in models]
    stds   = [cv_results[m]["std"]  for m in models]
    colors = [PALETTE["accent1"], PALETTE["accent2"], PALETTE["accent3"], PALETTE["accent4"]]

    bars = ax.bar(models, means, yerr=stds, color=colors, alpha=0.85, edgecolor="none",
                  capsize=6, error_kw={"linewidth": 1.5, "ecolor": PALETTE["muted"]})
    ax.set_title("5-Fold Cross-Validation R² Score", color=PALETTE["text"], fontsize=13)
    ax.set_ylabel("R² Score", color=PALETTE["muted"])
    ax.yaxis.grid(True); ax.set_axisbelow(True)
    for bar, mean, std in zip(bars, means, stds):
        ax.text(bar.get_x() + bar.get_width()/2, mean + std + 0.003,
                f"{mean:.4f}\n±{std:.4f}", ha="center", va="bottom",
                fontsize=9, color=PALETTE["text"])

    plt.tight_layout()
    path = os.path.join(ASSETS_DIR, "cross_validation.png")
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor=PALETTE["bg"])
    plt.close()
    print(f"  ✓ Saved → {path}")


# ─────────────────────────────────────────────
# MAIN TRAINING LOOP
# ─────────────────────────────────────────────
def main():
    start_total = time.time()
    print("=" * 60)
    print("  CROP YIELD PREDICTOR — TRAINING PIPELINE")
    print("=" * 60)

    tracker = ExperimentTracker("crop_yield_india_v1")

    # Load data
    df = load_and_engineer(DATA_PATH)

    # EDA plots
    print("\n[EDA] Generating EDA plots...")
    plot_eda(df)

    # Encode + split
    (X_train, X_test, y_train, y_test,
     X_train_s, X_test_s,
     feature_cols, scaler, label_encoders, meta) = encode_and_split(df)

    # Train & evaluate
    print("\n[3/5] Training Models...")
    models_cfg  = get_models()
    results     = {}
    cv_results  = {}
    best_r2     = -np.inf
    best_name   = None
    best_model  = None

    kfold = KFold(n_splits=5, shuffle=True, random_state=42)

    for name, (model, params) in models_cfg.items():
        print(f"\n  ── {name} ──")
        t0 = time.time()

        # Use scaled data only for Ridge
        X_tr = X_train_s if name == "Ridge" else X_train
        X_te = X_test_s  if name == "Ridge" else X_test

        model.fit(X_tr, y_train)
        elapsed = time.time() - t0

        metrics, y_true, y_pred = evaluate(model, X_te, y_test)
        print(f"  R²={metrics['R2']} | MAE={metrics['MAE']} | RMSE={metrics['RMSE']} | MAPE={metrics['MAPE']}% | {elapsed:.1f}s")

        # Cross-validation
        cv_scores = cross_val_score(model, X_tr, y_train, cv=kfold, scoring="r2", n_jobs=-1)
        cv_results[name] = {"mean": round(cv_scores.mean(), 4), "std": round(cv_scores.std(), 4)}
        print(f"  CV R² = {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

        results[name] = {
            "model":   model,
            "metrics": metrics,
            "y_true":  y_true,
            "y_pred":  y_pred,
            "X_te":    X_te,
            "y_te":    y_test,
        }

        tracker.log_run(name, params, {**metrics, "cv_r2_mean": cv_results[name]["mean"],
                                        "cv_r2_std": cv_results[name]["std"],
                                        "train_time_s": round(elapsed, 2)})

        if metrics["R2"] > best_r2:
            best_r2, best_name, best_model = metrics["R2"], name, model

    # Plots
    print("\n[4/5] Generating Plots...")
    plot_model_comparison(results)
    plot_cross_val(cv_results)

    for name, res in results.items():
        plot_actual_vs_predicted(res["y_true"], res["y_pred"], name)

    # SHAP-style importance for best model + RF
    print("\n  Computing SHAP-style importances...")
    for name in [best_name, "RandomForest"]:
        res = results[name]
        imp = compute_feature_importance(res["model"], res["X_te"], res["y_te"],
                                          feature_cols, name)
        plot_feature_importance(imp, feature_cols, name)
        pickle.dump(imp, open(os.path.join(MODEL_DIR, f"importance_{name}.pkl"), "wb"))

    # Save best model
    print(f"\n[5/5] Saving Best Model: {best_name} (R²={best_r2})")
    pickle.dump(best_model, open(os.path.join(MODEL_DIR, "best_model.pkl"), "wb"))

    # Save model card
    model_card = {
        "best_model":    best_name,
        "metrics":       results[best_name]["metrics"],
        "cv_results":    cv_results[best_name],
        "feature_count": len(feature_cols),
        "train_samples": meta["n_train"],
        "test_samples":  meta["n_test"],
        "trained_at":    datetime.now().isoformat(),
        "all_models":    {n: r["metrics"] for n, r in results.items()},
    }
    with open(os.path.join(MODEL_DIR, "model_card.json"), "w") as f:
        json.dump(model_card, f, indent=2)

    tracker.save_summary()

    elapsed_total = time.time() - start_total
    print("\n" + "=" * 60)
    print(f"  TRAINING COMPLETE in {elapsed_total:.1f}s")
    print(f"  Best model : {best_name}")
    print(f"  Test R²    : {best_r2}")
    print("=" * 60)

    return model_card


if __name__ == "__main__":
    main()
