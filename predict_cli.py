"""
predict_cli.py — Command-line inference for Crop Yield Predictor
Usage:
    python predict_cli.py --crop Rice --district Nashik --rainfall 900 --nitrogen 95 ...
    python predict_cli.py --demo     # runs a demo prediction with default values
"""

import argparse
import os
import json
import pickle
import numpy as np

BASE_DIR  = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")


def load_artifacts():
    model    = pickle.load(open(os.path.join(MODEL_DIR, "best_model.pkl"),  "rb"))
    encoders = pickle.load(open(os.path.join(MODEL_DIR, "encoders.pkl"),    "rb"))
    card     = json.load(open(os.path.join(MODEL_DIR, "model_card.json"),   "r"))
    return model, encoders, card


def build_features(args, encoders):
    n, p, k   = args.nitrogen, args.phosphorus, args.potassium
    fert_total = n + p + k
    n_p_ratio  = n / (p + 1e-3)
    temp_range = args.temp_max - args.temp_min
    heat_stress = int(args.temp_max > 35)
    log_rain    = np.log1p(args.rainfall)
    rain_irr    = args.rainfall / (args.irr_coverage + 1)
    is_kharif   = int(args.season.lower() == "kharif")
    decade      = (args.year - 2010) // 5
    area_log    = np.log1p(args.area)

    soil_score = {"black": 5, "loam": 4, "clay": 3, "red": 2, "sandy": 1}
    irr_score  = {"Drip": 5, "Canal": 4, "Well/Borewell": 3, "Tank": 2, "Rainfed": 1}

    crop_enc     = encoders["crop"].transform([args.crop])[0]
    district_enc = encoders["district"].transform([args.district])[0]

    return np.array([
        args.area, args.rainfall, log_rain,
        args.temp_mean, args.temp_min, args.temp_max,
        temp_range, heat_stress,
        args.humidity,
        args.irr_coverage, irr_score.get(args.irrigation, 3),
        n, p, k,
        fert_total, n_p_ratio,
        args.pesticide,
        soil_score.get(args.soil, 3),
        is_kharif, decade, args.year,
        rain_irr, area_log,
        crop_enc, district_enc,
    ]).reshape(1, -1)


def main():
    parser = argparse.ArgumentParser(description="Crop Yield Predictor — CLI")

    parser.add_argument("--demo",         action="store_true",  help="Run a demo prediction")
    parser.add_argument("--crop",         default="Rice",       help="Crop name")
    parser.add_argument("--district",     default="Nashik",     help="Maharashtra district")
    parser.add_argument("--season",       default="Kharif",     choices=["Kharif","Rabi","Zaid"])
    parser.add_argument("--year",         type=int, default=2024)
    parser.add_argument("--area",         type=float, default=2.0,   help="Area in hectares")
    parser.add_argument("--rainfall",     type=float, default=850.0, help="Annual rainfall mm")
    parser.add_argument("--temp_mean",    type=float, default=27.0)
    parser.add_argument("--temp_min",     type=float, default=20.0)
    parser.add_argument("--temp_max",     type=float, default=36.0)
    parser.add_argument("--humidity",     type=float, default=65.0)
    parser.add_argument("--soil",         default="loam",
                        choices=["black","loam","clay","sandy","red"])
    parser.add_argument("--irrigation",   default="Well/Borewell",
                        choices=["Canal","Well/Borewell","Tank","Rainfed","Drip"])
    parser.add_argument("--irr_coverage", type=float, default=45.0)
    parser.add_argument("--nitrogen",     type=float, default=90.0)
    parser.add_argument("--phosphorus",   type=float, default=40.0)
    parser.add_argument("--potassium",    type=float, default=30.0)
    parser.add_argument("--pesticide",    type=float, default=1.2)

    args = parser.parse_args()

    model, encoders, card = load_artifacts()

    X = build_features(args, encoders)
    log_pred  = model.predict(X)[0]
    yield_val = float(np.expm1(log_pred))

    print("\n" + "═" * 50)
    print("  🌾  CROP YIELD PREDICTOR — RESULT")
    print("═" * 50)
    print(f"  Crop       : {args.crop}")
    print(f"  District   : {args.district}, Maharashtra")
    print(f"  Season     : {args.season} | Year: {args.year}")
    print(f"  Rainfall   : {args.rainfall} mm")
    print(f"  Soil       : {args.soil} | Irrigation: {args.irrigation}")
    print(f"  N/P/K      : {args.nitrogen}/{args.phosphorus}/{args.potassium} kg/ha")
    print("─" * 50)
    print(f"  ✅ Predicted Yield : {yield_val:,.1f} kg/ha")
    print("─" * 50)
    print(f"  Model used : {card['best_model']} (R²={card['metrics']['R2']})")
    print("═" * 50 + "\n")


if __name__ == "__main__":
    main()
