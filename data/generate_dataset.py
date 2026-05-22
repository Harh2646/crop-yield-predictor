"""
Generates a realistic synthetic dataset for Indian crop yield prediction.
Based on real agronomic relationships between features and yield.
Run this once to create data/raw/crop_yield_india.csv
"""

import numpy as np
import pandas as pd
import os

np.random.seed(42)

DISTRICTS = [
    "Nashik", "Pune", "Aurangabad", "Nagpur", "Amravati",
    "Kolhapur", "Solapur", "Satara", "Sangli", "Latur",
    "Nanded", "Osmanabad", "Buldhana", "Akola", "Washim",
    "Yavatmal", "Wardha", "Chandrapur", "Gadchiroli", "Bhandara"
]

CROPS = {
    "Rice":       {"base": 2100, "kharif": True,  "rabi": False, "soil_pref": "clay",   "water_need": "high"},
    "Wheat":      {"base": 3000, "kharif": False, "rabi": True,  "soil_pref": "loam",   "water_need": "medium"},
    "Soybean":    {"base": 1400, "kharif": True,  "rabi": False, "soil_pref": "loam",   "water_need": "medium"},
    "Cotton":     {"base": 1100, "kharif": True,  "rabi": False, "soil_pref": "black",  "water_need": "medium"},
    "Sugarcane":  {"base": 68000,"kharif": True,  "rabi": True,  "soil_pref": "loam",   "water_need": "high"},
    "Jowar":      {"base": 1000, "kharif": True,  "rabi": True,  "soil_pref": "black",  "water_need": "low"},
    "Bajra":      {"base": 900,  "kharif": True,  "rabi": False, "soil_pref": "sandy",  "water_need": "low"},
    "Maize":      {"base": 2800, "kharif": True,  "rabi": True,  "soil_pref": "loam",   "water_need": "medium"},
    "Tur (Arhar)":{"base": 850,  "kharif": True,  "rabi": False, "soil_pref": "loam",   "water_need": "low"},
    "Gram":       {"base": 1100, "kharif": False, "rabi": True,  "soil_pref": "loam",   "water_need": "low"},
}

SOIL_TYPES = ["black", "loam", "clay", "sandy", "red"]
SEASONS = ["Kharif", "Rabi", "Zaid"]
IRRIGATION = ["Canal", "Well/Borewell", "Tank", "Rainfed", "Drip"]

DISTRICT_COORDS = {
    "Nashik":      (20.00, 73.79), "Pune":       (18.52, 73.85),
    "Aurangabad":  (19.88, 75.32), "Nagpur":     (21.15, 79.08),
    "Amravati":    (20.93, 77.75), "Kolhapur":   (16.70, 74.24),
    "Solapur":     (17.68, 75.90), "Satara":     (17.68, 74.00),
    "Sangli":      (16.86, 74.56), "Latur":      (18.40, 76.56),
    "Nanded":      (19.15, 77.32), "Osmanabad":  (18.17, 76.04),
    "Buldhana":    (20.53, 76.18), "Akola":      (20.71, 77.00),
    "Washim":      (20.11, 77.13), "Yavatmal":   (20.39, 78.12),
    "Wardha":      (20.74, 78.60), "Chandrapur": (19.96, 79.30),
    "Gadchiroli":  (20.18, 80.01), "Bhandara":   (21.17, 79.65),
}

records = []

for year in range(2010, 2024):
    for district in DISTRICTS:
        lat, lon = DISTRICT_COORDS[district]

        annual_rainfall = np.random.normal(850, 220)
        annual_rainfall = np.clip(annual_rainfall, 300, 1800)

        temp_mean = np.random.normal(27, 3)
        temp_min  = temp_mean - np.random.uniform(5, 10)
        temp_max  = temp_mean + np.random.uniform(5, 12)

        humidity = np.random.normal(65, 15)
        humidity = np.clip(humidity, 30, 95)

        # Year trend: gradual yield improvement due to tech
        year_trend = (year - 2010) * 0.012

        for crop, props in CROPS.items():
            # Season logic
            if props["kharif"] and not props["rabi"]:
                season = "Kharif"
            elif props["rabi"] and not props["kharif"]:
                season = "Rabi"
            else:
                season = np.random.choice(["Kharif", "Rabi"])

            soil = np.random.choice(SOIL_TYPES)
            soil_match = 1.0 if soil == props["soil_pref"] else np.random.uniform(0.75, 0.95)

            irrigation = np.random.choice(IRRIGATION, p=[0.15, 0.35, 0.10, 0.30, 0.10])
            if irrigation == "Rainfed":
                irrigation_coverage = np.random.uniform(0, 25)
            elif irrigation == "Drip":
                irrigation_coverage = np.random.uniform(70, 100)
            else:
                irrigation_coverage = np.random.uniform(30, 85)

            area_ha = np.random.uniform(0.5, 15.0)

            # Fertilizer (kg/ha)
            nitrogen   = np.random.normal(90, 25)
            phosphorus = np.random.normal(40, 12)
            potassium  = np.random.normal(30, 10)
            nitrogen   = max(0, nitrogen)
            phosphorus = max(0, phosphorus)
            potassium  = max(0, potassium)

            pesticide_use = np.random.uniform(0, 3.5)  # L/ha

            # Compute yield with agronomic logic
            base = props["base"]

            # Rainfall effect
            if props["water_need"] == "high":
                rain_effect = np.clip(annual_rainfall / 1000, 0.6, 1.25)
            elif props["water_need"] == "medium":
                rain_effect = np.clip(annual_rainfall / 800,  0.7, 1.20)
            else:
                rain_effect = np.clip(annual_rainfall / 600,  0.8, 1.10)

            # Irrigation compensates for lack of rain
            irr_effect = 1.0 + (irrigation_coverage / 100) * 0.35

            # Fertilizer effect (diminishing returns)
            fert_score = (nitrogen * 0.5 + phosphorus * 0.3 + potassium * 0.2)
            fert_effect = np.clip(1.0 + np.log1p(fert_score / 60) * 0.25, 0.8, 1.4)

            # Temperature stress
            if temp_max > 38:
                temp_effect = 0.85
            elif temp_max > 35:
                temp_effect = 0.93
            else:
                temp_effect = 1.0

            # Humidity
            humid_effect = 1.0 + (humidity - 60) / 200

            # Pesticide benefit (moderate use is good)
            pest_effect = 1.0 + min(pesticide_use, 2.0) * 0.05

            yield_val = (
                base
                * rain_effect
                * irr_effect
                * fert_effect
                * temp_effect
                * humid_effect
                * pest_effect
                * soil_match
                * (1 + year_trend)
                * np.random.uniform(0.88, 1.12)   # residual noise
            )
            yield_val = max(yield_val * 0.5, yield_val)  # no negative

            records.append({
                "year":                year,
                "district":            district,
                "latitude":            lat + np.random.uniform(-0.1, 0.1),
                "longitude":           lon + np.random.uniform(-0.1, 0.1),
                "crop":                crop,
                "season":              season,
                "soil_type":           soil,
                "area_ha":             round(area_ha, 2),
                "annual_rainfall_mm":  round(annual_rainfall, 1),
                "temperature_mean_c":  round(temp_mean, 1),
                "temperature_min_c":   round(temp_min, 1),
                "temperature_max_c":   round(temp_max, 1),
                "humidity_pct":        round(humidity, 1),
                "irrigation_type":     irrigation,
                "irrigation_coverage_pct": round(irrigation_coverage, 1),
                "nitrogen_kgpha":      round(nitrogen, 1),
                "phosphorus_kgpha":    round(phosphorus, 1),
                "potassium_kgpha":     round(potassium, 1),
                "pesticide_lpha":      round(pesticide_use, 2),
                "yield_kgpha":         round(yield_val, 1),
            })

df = pd.DataFrame(records)

os.makedirs("data/raw", exist_ok=True)
df.to_csv("data/raw/crop_yield_india.csv", index=False)

print(f"Dataset generated: {len(df)} records")
print(f"Crops: {df['crop'].nunique()} | Districts: {df['district'].nunique()} | Years: {df['year'].min()}-{df['year'].max()}")
print(f"\nYield stats (kg/ha):")
print(df.groupby("crop")["yield_kgpha"].agg(["mean","min","max"]).round(0))
