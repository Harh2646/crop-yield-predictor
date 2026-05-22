# Crop Yield Predictor — Maharashtra

A machine learning project that predicts crop yield (in kg/hectare) for 10 major crops across 20 districts of Maharashtra, India. Built from scratch with a full ML pipeline — feature engineering, model benchmarking, SHAP-style explainability, experiment tracking, an LLM-powered explanation layer, and a Streamlit dashboard.

This was built as part of my AI/ML portfolio to demonstrate end-to-end data science skills: not just training a model, but making it explainable, reproducible, and deployable.

---

## What it does

You give it inputs like crop type, district, rainfall, temperature, soil type, fertilizer amounts, and irrigation coverage — and it predicts how many kilograms of yield per hectare you can expect. The Gradient Boosting model hits **R² = 0.977** on the held-out test set, which means it explains ~97.7% of yield variance.

Beyond the number, it also tells you *why* — which factors drove the prediction most, and gives a plain-English explanation (powered by Claude AI if you plug in an API key, or a rule-based summary otherwise).

---

## Screenshots

### Main Dashboard
![Dashboard Preview](assets/screenshots/dashboard_preview.png)

### EDA Overview — 6-panel analysis
![EDA Overview](assets/screenshots/eda_overview.png)

### SHAP-style Feature Importance
![SHAP Feature Importance](assets/screenshots/shap_importance.png)

### Model Comparison Benchmark
![Model Comparison](assets/screenshots/model_comparison.png)

### Actual vs Predicted (Test Set)
![Actual vs Predicted](assets/screenshots/actual_vs_predicted.png)

---

## Model Card

| Property | Value |
|---|---|
| **Best Model** | Gradient Boosting Regressor |
| **Test R²** | 0.9772 |
| **Test MAE** | 1,015 kg/ha |
| **Test RMSE** | 3,525 kg/ha |
| **Test MAPE** | 10.26% |
| **CV R² (5-fold)** | 0.9901 ± 0.0006 |
| **Training samples** | 2,240 |
| **Test samples** | 560 |
| **Features used** | 25 (raw + engineered) |
| **Target variable** | log(yield\_kgpha) — exponentiated at inference |
| **Dataset** | Synthetic, agronomically calibrated · 10 crops · 20 Maharashtra districts · 2010–2023 |

---

## All Models Benchmark

| Model | R² | MAE (kg/ha) | RMSE (kg/ha) | MAPE (%) | CV R² (mean ± std) | Train Time |
|---|---|---|---|---|---|---|
| **Gradient Boosting** ✅ | **0.9772** | **1,015** | **3,526** | **10.26** | **0.9901 ± 0.0006** | 2.6s |
| Extra Trees | 0.9649 | 1,295 | 4,374 | 11.96 | 0.9864 ± 0.0009 | 1.3s |
| Random Forest | 0.9646 | 1,304 | 4,389 | 12.25 | 0.9859 ± 0.0007 | 3.7s |
| Ridge Regression | -0.0149 | 7,726 | 23,510 | 71.88 | 0.2068 ± 0.0241 | <0.1s |

Ridge performed poorly because the target variable has complex non-linear interactions (e.g., rainfall × irrigation × soil type) that linear models can't capture without massive feature engineering. The tree-based models handled this naturally.

---

## Project Structure

```
crop-yield-predictor/
│
├── data/
│   ├── generate_dataset.py       # Creates the synthetic dataset
│   ├── raw/
│   │   └── crop_yield_india.csv  # 2,800 records (generated)
│   └── processed/
│       └── processed.csv         # Engineered features, label-encoded
│
├── src/
│   └── train.py                  # Full training pipeline
│                                 #   ├── Feature engineering
│                                 #   ├── Train/test split + scaling
│                                 #   ├── 4 model training + CV
│                                 #   ├── SHAP-style importance
│                                 #   ├── All plot generation
│                                 #   └── Experiment logging
│
├── models/
│   ├── best_model.pkl            # Serialized Gradient Boosting model
│   ├── scaler.pkl                # StandardScaler (for Ridge)
│   ├── encoders.pkl              # LabelEncoders for crop, district
│   ├── meta.pkl                  # Feature column list + metadata
│   ├── model_card.json           # Full metrics + model details
│   └── importance_*.pkl          # Permutation importance per model
│
├── mlruns/
│   ├── RandomForest_*.json       # Per-run experiment logs
│   ├── GradientBoosting_*.json
│   ├── ExtraTrees_*.json
│   ├── Ridge_*.json
│   └── experiment_summary.json   # Aggregated summary
│
├── app/
│   └── app.py                    # Streamlit web application
│                                 #   ├── Tab 1: Prediction UI
│                                 #   ├── Tab 2: SHAP explainability
│                                 #   ├── Tab 3: EDA & analysis
│                                 #   └── Tab 4: MLflow-style experiment logs
│
├── assets/
│   ├── eda_overview.png
│   ├── model_comparison.png
│   ├── cross_validation.png
│   ├── shap_importance_*.png
│   ├── actual_vs_predicted_*.png
│   └── screenshots/              # GitHub README images
│
├── predict_cli.py                # Command-line inference script
├── requirements.txt
└── README.md
```

---

## Features

### Machine Learning Pipeline
- **Feature engineering**: 25 features from 19 raw inputs including derived ratios (N:P ratio, rain-per-irrigation), log transforms, heat stress flags, soil quality scores, and irrigation scores
- **Log-transform target**: `log(yield)` as the prediction target to handle skewed distribution across crops (Rice: ~2,400 kg/ha vs Sugarcane: ~79,000 kg/ha)
- **Cross-validation**: 5-fold CV with stratified shuffle for honest evaluation
- **4 model benchmark**: Gradient Boosting, Extra Trees, Random Forest, Ridge — all compared on same train/test split

### SHAP-style Explainability
Permutation importance computes how much the model's R² drops when each feature is randomly shuffled. This is the model-agnostic equivalent of SHAP values — it captures true predictive contribution without needing to approximate Shapley values. Both built-in (Gini impurity) and permutation importance are computed and visualized.

Key findings from the importance analysis:
1. **Irrigation coverage %** — single biggest driver. Rainfed vs drip irrigation changes yield drastically
2. **Annual rainfall (mm)** — closely tied with irrigation; together they dominate water availability signal
3. **Total fertilizer (NPK)** — significant but with diminishing returns beyond ~150 kg/ha
4. **Max temperature** — heat stress above 35°C causes measurable yield drop

### Experiment Tracking
Every training run is logged as a structured JSON file in `mlruns/`. Each file stores:
- Hyperparameters used
- Full metrics (MAE, RMSE, R², MAPE, CV mean ± std)
- Training time
- ISO timestamp

This mirrors MLflow's experiment tracking philosophy. The Streamlit app has a dedicated tab to browse, compare, and download all run logs. To use actual MLflow instead, swap the `ExperimentTracker` class in `train.py` with `mlflow.start_run()` — the structure is identical.

### LLM-powered Explanation
The prediction app has a plain-English explanation layer. If you provide an Anthropic API key in the sidebar, it calls Claude Sonnet with the prediction context and generates a 3-paragraph agronomic explanation — what the yield means, what's driving it, and one practical improvement tip. Without an API key, a rule-based fallback explanation is generated automatically.

---

## How to run it

### 1. Clone and install

```bash
git clone https://github.com/yourusername/crop-yield-predictor.git
cd crop-yield-predictor
pip install -r requirements.txt
```

### 2. Generate the dataset

```bash
python data/generate_dataset.py
```

This creates `data/raw/crop_yield_india.csv` with 2,800 records.

### 3. Train the models

```bash
python src/train.py
```

This does everything: trains 4 models, runs cross-validation, computes SHAP-style importances, generates all plots, logs all experiments to `mlruns/`, and saves the best model.

Expected output:
```
TRAINING COMPLETE in ~50s
Best model : GradientBoosting
Test R²    : 0.9772
```

### 4. Launch the Streamlit app

```bash
streamlit run app/app.py
```

Open `http://localhost:8501` in your browser.

### 5. (Optional) CLI inference

```bash
python predict_cli.py --crop Rice --district Nashik --rainfall 900 --nitrogen 95 --irrigation Drip --irr_coverage 75

# Or run with defaults:
python predict_cli.py --demo
```

---

## Dataset

The dataset is synthetically generated but agronomically grounded — yield values are computed from real relationships between inputs and outputs:

- **Rainfall × crop water need** — rice needs more rain than bajra; yield scales accordingly
- **Irrigation compensates for rainfall deficit** — drip irrigation adds up to 35% yield boost
- **Fertilizer with diminishing returns** — modeled via `log1p(NPK_score)`
- **Heat stress** — temperatures above 35°C apply a 7–15% yield penalty
- **Soil type matching** — crop yield is penalized 5–25% when grown on non-preferred soil
- **Year trend** — 1.2% compounding annual yield improvement (reflects tech adoption)

| Feature | Type | Range |
|---|---|---|
| Crop | Categorical | 10 crops |
| District | Categorical | 20 Maharashtra districts |
| Season | Categorical | Kharif / Rabi / Zaid |
| Annual rainfall | Numeric | 300–1,800 mm |
| Temperature (min/mean/max) | Numeric | 15–45°C |
| Humidity | Numeric | 30–95% |
| Irrigation type | Categorical | 5 types |
| Irrigation coverage | Numeric | 0–100% |
| Nitrogen / Phosphorus / Potassium | Numeric | 0–200 kg/ha |
| Pesticide use | Numeric | 0–5 L/ha |
| Soil type | Categorical | 5 types |
| Area | Numeric | 0.5–15 ha |
| **Yield (target)** | **Numeric** | **700–148,000 kg/ha** |

---

## Tech Stack

| Layer | Tool |
|---|---|
| ML Models | scikit-learn (GradientBoosting, RF, ExtraTrees, Ridge) |
| Feature Importance | sklearn.inspection.permutation_importance |
| Experiment Tracking | Custom JSON tracker (MLflow-compatible structure) |
| Visualization | matplotlib, seaborn |
| Web App | Streamlit |
| LLM Explanation | Anthropic Claude API (claude-sonnet-4) |
| Data | pandas, numpy |
| Serialization | pickle |

---

## Things I'd add with more time

- Real district-level data from data.gov.in or ICRISAT instead of synthetic
- GeoPandas choropleth map showing district-wise predicted yield
- SHAP TreeExplainer with actual SHAP waterfall plots per prediction
- MLflow server with proper UI (`mlflow ui` command)
- Docker container for one-command deployment
- CI pipeline with model quality gate (R² must stay above 0.95)

---

## Author

Made by [Harsh Singh] — connect on [LinkedIn](https://www.linkedin.com/in/harsh-singh-a23334285) | [GitHub](https://github.com/Harh2646)

This project is part of my AI/ML portfolio. Also check out:
- [TellMe.AI](https://github.com/Harh2646/TellMe.ai) — RAG-based Q&A system
- [GenAI Job Hunt](https://github.com/Harh2646/jobhunt-ai) — Agent-based job application assistant
