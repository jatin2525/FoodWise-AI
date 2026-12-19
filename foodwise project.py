# %% [markdown]
# # FoodWise AI — Digital Technology for Food-Waste Reduction
# Complete Google Colab implementation aligned with the dissertation Chapters 1–3.
#
# The notebook uses the Global Food Wastage Dataset (2018–2024) for global analysis and
# constructs a clearly labelled UK restaurant operational simulation for the dissertation's
# predictive prototype. The simulation is calibrated from the source dataset's food-category
# and year distributions when possible. It is not presented as observed restaurant data.

# %%
from __future__ import annotations

import json
import math
import os
import re
import shutil
import time
import warnings
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

warnings.filterwarnings("ignore")

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler, label_binarize
from sklearn.svm import SVC, SVR

try:
    from xgboost import XGBClassifier, XGBRegressor
    XGBOOST_AVAILABLE = True
except Exception:
    XGBOOST_AVAILABLE = False

try:
    import shap
    SHAP_AVAILABLE = True
except Exception:
    SHAP_AVAILABLE = False

try:
    from lime.lime_tabular import LimeTabularExplainer
    LIME_AVAILABLE = True
except Exception:
    LIME_AVAILABLE = False

try:
    import plotly.graph_objects as go
    import plotly.express as px
    PLOTLY_AVAILABLE = True
except Exception:
    PLOTLY_AVAILABLE = False

try:
    import gradio as gr
    GRADIO_AVAILABLE = True
except Exception:
    GRADIO_AVAILABLE = False

# %% [markdown]
# ## 1. Project configuration
# Edit the variables below before running the notebook when needed.

# %%
SEED = 42
np.random.seed(SEED)

DATASET_ZIP = Path("/content/Global Food Wastage Dataset.zip")
WORK_DIR = Path("/content/foodwise_ai_workspace")
EXTRACT_DIR = WORK_DIR / "extracted_dataset"
OUTPUT_DIR = Path("/content/foodwise_ai_outputs")
MODEL_DIR = OUTPUT_DIR / "models"
FIGURE_DIR = OUTPUT_DIR / "figures"
REPORT_DIR = OUTPUT_DIR / "reports"

for folder in [WORK_DIR, EXTRACT_DIR, OUTPUT_DIR, MODEL_DIR, FIGURE_DIR, REPORT_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

# Set to a CSV/XLSX filename after extraction if the ZIP contains several tables.
DATA_FILE_OVERRIDE: str | None = None

# UK restaurant simulation size. Increase for a larger experiment.
SIMULATED_RESTAURANT_ROWS = 5000

# Turn this on for a quick trial. The final dissertation run should use False.
FAST_MODE = False

# Models can be disabled to reduce runtime.
RUN_XGBOOST = True
RUN_SVM = True
RUN_NEURAL_NETWORK = True
RUN_SHAP = True
RUN_LIME = True

# Evaluation and recommendation settings.
EXPECTED_REDUCTION_LOW = 0.05
EXPECTED_REDUCTION_MEDIUM = 0.12
EXPECTED_REDUCTION_HIGH = 0.22

print("FoodWise AI configuration loaded.")
print(f"Dataset path: {DATASET_ZIP}")
print(f"Outputs: {OUTPUT_DIR}")

# %% [markdown]
# ## 2. Utility functions

# %%
def clean_column_name(value: Any) -> str:
    text = str(value).strip().lower()
    text = re.sub(r"[%$£€()]", " ", text)
    text = re.sub(r"[^a-z0-9]+", "_", text)
    return re.sub(r"_+", "_", text).strip("_")


def make_one_hot_encoder() -> OneHotEncoder:
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:  # Compatibility with older Colab scikit-learn versions.
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def safe_numeric(series: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce")
    cleaned = (
        series.astype(str)
        .str.replace(",", "", regex=False)
        .str.replace("%", "", regex=False)
        .str.replace("$", "", regex=False)
        .str.replace("£", "", regex=False)
        .str.replace("€", "", regex=False)
        .str.extract(r"([-+]?\d*\.?\d+)", expand=False)
    )
    return pd.to_numeric(cleaned, errors="coerce")


def save_current_figure(filename: str, dpi: int = 180) -> Path:
    path = FIGURE_DIR / filename
    plt.tight_layout()
    plt.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.show()
    plt.close()
    return path


def dataframe_overview(df: pd.DataFrame, name: str) -> pd.DataFrame:
    overview = pd.DataFrame({
        "column": df.columns,
        "dtype": [str(df[c].dtype) for c in df.columns],
        "non_null": [int(df[c].notna().sum()) for c in df.columns],
        "missing": [int(df[c].isna().sum()) for c in df.columns],
        "missing_percent": [round(float(df[c].isna().mean() * 100), 3) for c in df.columns],
        "unique_values": [int(df[c].nunique(dropna=True)) for c in df.columns],
    })
    overview.to_csv(OUTPUT_DIR / f"{name}_data_dictionary.csv", index=False)
    return overview


def read_table(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        for encoding in ["utf-8", "utf-8-sig", "latin-1"]:
            try:
                return pd.read_csv(path, encoding=encoding)
            except Exception:
                continue
        return pd.read_csv(path, engine="python")
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    if suffix == ".json":
        return pd.read_json(path)
    raise ValueError(f"Unsupported file type: {path}")


def extract_and_find_tables(zip_path: Path) -> list[Path]:
    if EXTRACT_DIR.exists():
        shutil.rmtree(EXTRACT_DIR)
    EXTRACT_DIR.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as archive:
        archive.extractall(EXTRACT_DIR)
    supported = {".csv", ".xlsx", ".xls", ".json"}
    return sorted([p for p in EXTRACT_DIR.rglob("*") if p.is_file() and p.suffix.lower() in supported])


def choose_best_table(paths: list[Path]) -> tuple[Path, pd.DataFrame]:
    if not paths:
        raise FileNotFoundError("No CSV, Excel or JSON table was found inside the ZIP file.")
    if DATA_FILE_OVERRIDE:
        for p in paths:
            if p.name == DATA_FILE_OVERRIDE or str(p).endswith(DATA_FILE_OVERRIDE):
                return p, read_table(p)
        raise FileNotFoundError(f"DATA_FILE_OVERRIDE was not found: {DATA_FILE_OVERRIDE}")

    candidates: list[tuple[float, Path, pd.DataFrame]] = []
    for path in paths:
        try:
            df = read_table(path)
            if df.empty:
                continue
            cols = " ".join(clean_column_name(c) for c in df.columns)
            keyword_score = sum(k in cols for k in ["country", "year", "food", "waste", "economic", "capita"])
            size_score = min(len(df), 100000) / 100000
            candidates.append((keyword_score * 10 + size_score, path, df))
        except Exception:
            continue
    if not candidates:
        raise ValueError("The files were found but none could be read as a valid table.")
    candidates.sort(key=lambda item: item[0], reverse=True)
    _, path, df = candidates[0]
    return path, df


def find_column(columns: Iterable[str], include_groups: list[list[str]], exclude: list[str] | None = None) -> str | None:
    exclude = exclude or []
    best: tuple[int, str] | None = None
    for col in columns:
        text = clean_column_name(col)
        if any(term in text for term in exclude):
            continue
        score = 0
        valid = True
        for group in include_groups:
            matched = [term for term in group if term in text]
            if not matched:
                valid = False
                break
            score += max(len(term) for term in matched)
        if valid and (best is None or score > best[0]):
            best = (score, col)
    return best[1] if best else None

# %% [markdown]
# ## 3. Synthetic global dataset fallback
# The fallback keeps the notebook fully executable when the real ZIP is not uploaded.
# It must not be reported as empirical dissertation evidence.

# %%
def generate_dummy_global_food_waste(seed: int = SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    countries = [
        "United Kingdom", "United States", "Canada", "Germany", "France", "Italy",
        "Spain", "Netherlands", "Australia", "Japan", "South Korea", "India",
        "Pakistan", "Bangladesh", "China", "Brazil", "Mexico", "South Africa",
        "Nigeria", "Kenya", "Egypt", "Saudi Arabia", "United Arab Emirates",
        "Sweden", "Norway", "Poland", "Turkey", "Indonesia", "Malaysia", "Thailand",
    ]
    food_categories = [
        "Cereals", "Fruit and Vegetables", "Meat", "Dairy", "Seafood",
        "Bakery", "Prepared Meals", "Roots and Tubers",
    ]
    years = list(range(2018, 2025))
    country_income = {country: rng.uniform(0.65, 1.45) for country in countries}
    country_population = {country: rng.uniform(5, 250) for country in countries}
    category_factor = {
        "Cereals": 1.05, "Fruit and Vegetables": 1.35, "Meat": 0.62,
        "Dairy": 0.72, "Seafood": 0.45, "Bakery": 0.83,
        "Prepared Meals": 0.91, "Roots and Tubers": 0.78,
    }
    rows = []
    for country in countries:
        for year in years:
            population = country_population[country] * (1 + 0.009 * (year - 2018))
            development = country_income[country]
            for category in food_categories:
                trend = 1 + 0.023 * (year - 2018)
                per_capita = max(2, 14 * category_factor[category] * development * trend + rng.normal(0, 1.6))
                total_tons = per_capita * population * 1000
                household_share = np.clip(51 + 15 * development + rng.normal(0, 7), 30, 92)
                price_per_ton = {
                    "Meat": 5200, "Seafood": 4900, "Dairy": 2800,
                    "Prepared Meals": 3200, "Fruit and Vegetables": 1300,
                    "Bakery": 1900, "Cereals": 1100, "Roots and Tubers": 900,
                }[category] * development
                economic_loss_million = total_tons * price_per_ton / 1_000_000
                rows.append({
                    "Country": country,
                    "Year": year,
                    "Food Category": category,
                    "Total Waste (Tons)": round(total_tons, 2),
                    "Economic Loss (Million USD)": round(economic_loss_million, 3),
                    "Average Waste per Capita (Kg)": round(per_capita, 3),
                    "Population (Million)": round(population, 3),
                    "Household Waste (%)": round(household_share, 2),
                })
    return pd.DataFrame(rows)

# %% [markdown]
# ## 4. Load and standardise the Global Food Wastage Dataset

# %%
USING_DUMMY_GLOBAL_DATA = False
SOURCE_TABLE_PATH = None

if DATASET_ZIP.exists():
    try:
        table_paths = extract_and_find_tables(DATASET_ZIP)
        SOURCE_TABLE_PATH, global_raw = choose_best_table(table_paths)
        print(f"Loaded source table: {SOURCE_TABLE_PATH}")
    except Exception as exc:
        print(f"Dataset loading failed: {exc}")
        print("Using the synthetic global fallback so the notebook remains testable.")
        global_raw = generate_dummy_global_food_waste()
        USING_DUMMY_GLOBAL_DATA = True
else:
    print("Dataset ZIP was not found. Using the synthetic global fallback.")
    global_raw = generate_dummy_global_food_waste()
    USING_DUMMY_GLOBAL_DATA = True

original_columns = list(global_raw.columns)
global_raw.columns = [clean_column_name(c) for c in global_raw.columns]
print(f"Rows: {len(global_raw):,} | Columns: {len(global_raw.columns)}")
print("Original columns:", original_columns)
print("Normalised columns:", list(global_raw.columns))

global_raw.head()

# %%
def standardise_global_dataset(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, str | None]]:
    source = df.copy()
    columns = list(source.columns)
    mapping = {
        "country": find_column(columns, [["country", "nation", "location"]]),
        "year": find_column(columns, [["year"]]),
        "food_category": find_column(columns, [["food", "category", "type", "item"]]),
        "total_waste_tons": find_column(columns, [["waste"], ["ton", "total", "quantity", "amount"]], exclude=["capita", "percent", "percentage", "household"]),
        "economic_loss_million_usd": find_column(columns, [["economic", "cost", "loss", "value"], ["loss", "cost", "million", "usd", "dollar"]]),
        "avg_waste_per_capita_kg": find_column(columns, [["waste"], ["capita", "person"]]),
        "population_million": find_column(columns, [["population"]]),
        "household_waste_percent": find_column(columns, [["household"], ["percent", "percentage", "share", "waste"]]),
    }

    canonical = pd.DataFrame(index=source.index)
    for target, source_col in mapping.items():
        if source_col is not None:
            canonical[target] = source[source_col]

    n = len(canonical)
    if "country" not in canonical:
        canonical["country"] = "Unknown"
    canonical["country"] = canonical["country"].astype(str).str.strip().replace({"nan": "Unknown"})

    if "year" not in canonical:
        canonical["year"] = np.tile(np.arange(2018, 2025), math.ceil(n / 7))[:n]
    canonical["year"] = safe_numeric(canonical["year"]).round().fillna(2021).astype(int)

    if "food_category" not in canonical:
        canonical["food_category"] = "Unspecified Food"
    canonical["food_category"] = canonical["food_category"].astype(str).str.strip().replace({"nan": "Unspecified Food"})

    numeric_targets = [
        "total_waste_tons", "economic_loss_million_usd", "avg_waste_per_capita_kg",
        "population_million", "household_waste_percent",
    ]
    for col in numeric_targets:
        if col in canonical:
            canonical[col] = safe_numeric(canonical[col])

    rng = np.random.default_rng(SEED)
    if "population_million" not in canonical:
        country_pop = {c: rng.uniform(5, 180) for c in canonical["country"].unique()}
        canonical["population_million"] = canonical["country"].map(country_pop)

    # Population is sometimes recorded as absolute population rather than millions.
    median_population = canonical["population_million"].median(skipna=True)
    if pd.notna(median_population) and median_population > 10000:
        canonical["population_million"] = canonical["population_million"] / 1_000_000

    if "avg_waste_per_capita_kg" not in canonical and "total_waste_tons" in canonical:
        canonical["avg_waste_per_capita_kg"] = (
            canonical["total_waste_tons"] * 1000 /
            (canonical["population_million"].replace(0, np.nan) * 1_000_000)
        )

    if "avg_waste_per_capita_kg" not in canonical:
        canonical["avg_waste_per_capita_kg"] = rng.gamma(5, 3, n)

    if "total_waste_tons" not in canonical:
        canonical["total_waste_tons"] = (
            canonical["avg_waste_per_capita_kg"] * canonical["population_million"] * 1000
        )

    if "economic_loss_million_usd" not in canonical:
        unit_value = canonical["food_category"].astype("category").cat.codes.map(lambda x: 900 + 350 * (x % 8))
        canonical["economic_loss_million_usd"] = canonical["total_waste_tons"] * unit_value / 1_000_000

    if "household_waste_percent" not in canonical:
        canonical["household_waste_percent"] = rng.uniform(45, 82, n)

    canonical["household_waste_percent"] = canonical["household_waste_percent"].clip(0, 100)
    canonical = canonical.replace([np.inf, -np.inf], np.nan)

    for col in numeric_targets:
        if col in canonical:
            canonical[col] = canonical[col].fillna(canonical[col].median())

    canonical = canonical.drop_duplicates().reset_index(drop=True)
    canonical["economic_loss_per_ton_usd"] = (
        canonical["economic_loss_million_usd"] * 1_000_000 /
        canonical["total_waste_tons"].replace(0, np.nan)
    ).replace([np.inf, -np.inf], np.nan)
    canonical["economic_loss_per_ton_usd"] = canonical["economic_loss_per_ton_usd"].fillna(
        canonical["economic_loss_per_ton_usd"].median()
    )
    canonical["waste_intensity_index"] = (
        canonical["avg_waste_per_capita_kg"] /
        max(canonical["avg_waste_per_capita_kg"].median(), 1e-6)
    )
    return canonical, mapping


global_df, detected_mapping = standardise_global_dataset(global_raw)
print("Detected schema mapping:")
print(json.dumps(detected_mapping, indent=2))
print(f"Standardised rows: {len(global_df):,}")
print(f"Synthetic fallback used: {USING_DUMMY_GLOBAL_DATA}")

global_df.to_csv(OUTPUT_DIR / "global_food_waste_standardised.csv", index=False)
global_overview = dataframe_overview(global_df, "global_food_waste")
global_df.head()

# %% [markdown]
# ## 5. Global exploratory data analysis (2018–2024)

# %%
print(global_df.describe(include="all").T)

missing = global_df.isna().sum().sort_values(ascending=False)
plt.figure(figsize=(10, 5))
plt.bar(missing.index, missing.values)
plt.title("Missing Values after Schema Standardisation")
plt.ylabel("Missing records")
plt.xticks(rotation=65, ha="right")
save_current_figure("01_missing_values.png")

# %%
year_trend = global_df.groupby("year", as_index=False).agg(
    total_waste_tons=("total_waste_tons", "sum"),
    economic_loss_million_usd=("economic_loss_million_usd", "sum"),
    avg_per_capita_kg=("avg_waste_per_capita_kg", "mean"),
    household_waste_percent=("household_waste_percent", "mean"),
)
year_trend.to_csv(OUTPUT_DIR / "global_year_trends.csv", index=False)

plt.figure(figsize=(10, 5))
plt.plot(year_trend["year"], year_trend["total_waste_tons"], marker="o")
plt.title("Global Food Waste Trend by Year")
plt.xlabel("Year")
plt.ylabel("Total waste (tons)")
plt.grid(alpha=0.25)
save_current_figure("02_global_waste_trend.png")

plt.figure(figsize=(10, 5))
plt.plot(year_trend["year"], year_trend["economic_loss_million_usd"], marker="o")
plt.title("Estimated Economic Loss from Food Waste")
plt.xlabel("Year")
plt.ylabel("Economic loss (million USD)")
plt.grid(alpha=0.25)
save_current_figure("03_economic_loss_trend.png")

# %%
category_summary = global_df.groupby("food_category", as_index=False).agg(
    total_waste_tons=("total_waste_tons", "sum"),
    economic_loss_million_usd=("economic_loss_million_usd", "sum"),
    avg_per_capita_kg=("avg_waste_per_capita_kg", "mean"),
    household_waste_percent=("household_waste_percent", "mean"),
).sort_values("total_waste_tons", ascending=False)
category_summary.to_csv(OUTPUT_DIR / "global_food_category_summary.csv", index=False)

plt.figure(figsize=(11, 6))
plot_data = category_summary.head(15).sort_values("total_waste_tons")
plt.barh(plot_data["food_category"], plot_data["total_waste_tons"])
plt.title("Food Categories with the Highest Recorded Waste")
plt.xlabel("Total waste (tons)")
save_current_figure("04_food_category_waste.png")

plt.figure(figsize=(11, 6))
plot_data = category_summary.head(15).sort_values("economic_loss_million_usd")
plt.barh(plot_data["food_category"], plot_data["economic_loss_million_usd"])
plt.title("Economic Loss by Food Category")
plt.xlabel("Economic loss (million USD)")
save_current_figure("05_food_category_economic_loss.png")

# %%
country_summary = global_df.groupby("country", as_index=False).agg(
    total_waste_tons=("total_waste_tons", "sum"),
    economic_loss_million_usd=("economic_loss_million_usd", "sum"),
    avg_per_capita_kg=("avg_waste_per_capita_kg", "mean"),
    household_waste_percent=("household_waste_percent", "mean"),
).sort_values("total_waste_tons", ascending=False)
country_summary.to_csv(OUTPUT_DIR / "global_country_summary.csv", index=False)

plt.figure(figsize=(11, 6))
plot_data = country_summary.head(15).sort_values("total_waste_tons")
plt.barh(plot_data["country"], plot_data["total_waste_tons"])
plt.title("Top Countries by Total Food Waste in the Dataset")
plt.xlabel("Total waste (tons)")
save_current_figure("06_top_countries_total_waste.png")

plt.figure(figsize=(11, 6))
plot_data = country_summary.sort_values("avg_per_capita_kg", ascending=False).head(15).sort_values("avg_per_capita_kg")
plt.barh(plot_data["country"], plot_data["avg_per_capita_kg"])
plt.title("Top Countries by Average Waste per Capita")
plt.xlabel("Average waste per capita (kg)")
save_current_figure("07_top_countries_per_capita.png")

# %%
numeric_corr_cols = [
    "year", "total_waste_tons", "economic_loss_million_usd",
    "avg_waste_per_capita_kg", "population_million",
    "household_waste_percent", "economic_loss_per_ton_usd",
]
corr = global_df[numeric_corr_cols].corr(numeric_only=True)
plt.figure(figsize=(9, 7))
image = plt.imshow(corr, aspect="auto", cmap="viridis", vmin=-1, vmax=1)
plt.colorbar(image, label="Correlation")
plt.xticks(range(len(corr.columns)), corr.columns, rotation=65, ha="right")
plt.yticks(range(len(corr.index)), corr.index)
for i in range(len(corr.index)):
    for j in range(len(corr.columns)):
        plt.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=8)
plt.title("Correlation Matrix for Global Food-Waste Indicators")
save_current_figure("08_global_correlation_matrix.png")

# %% [markdown]
# ## 6. Construct the UK restaurant operational simulation
#
# The public global dataset does not normally include restaurant-level variables such as meals
# prepared, meals sold, stock, meal period and weather. Chapter 3 explicitly permits a UK-focused
# simulation where a complete restaurant dataset is unavailable. The following data are therefore
# labelled as simulated and are calibrated from the source food-category and year distributions.

# %%
def prepare_category_calibration(global_data: pd.DataFrame) -> pd.DataFrame:
    calibration = global_data.groupby("food_category", as_index=False).agg(
        waste_intensity=("avg_waste_per_capita_kg", "mean"),
        unit_loss_usd=("economic_loss_per_ton_usd", "median"),
        household_share=("household_waste_percent", "mean"),
    )
    calibration["weight"] = calibration["waste_intensity"].clip(lower=0.01)
    calibration["weight"] = calibration["weight"] / calibration["weight"].sum()
    return calibration


def construct_uk_restaurant_simulation(global_data: pd.DataFrame, n_rows: int, seed: int = SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    calibration = prepare_category_calibration(global_data)
    categories = calibration["food_category"].astype(str).tolist()
    category_probs = calibration["weight"].to_numpy()
    category_intensity = dict(zip(calibration["food_category"], calibration["waste_intensity"]))
    category_cost = dict(zip(calibration["food_category"], calibration["unit_loss_usd"]))

    # Fallback labels more suited to restaurant menus when source categories are too generic.
    if len(categories) < 3 or any(c.lower() in {"nan", "unknown"} for c in categories):
        categories = ["Vegetables", "Meat", "Dairy", "Bakery", "Seafood", "Prepared Meals"]
        category_probs = np.array([0.23, 0.15, 0.14, 0.18, 0.09, 0.21])
        category_intensity = {c: 10 + i * 1.4 for i, c in enumerate(categories)}
        category_cost = {c: 900 + i * 520 for i, c in enumerate(categories)}

    restaurant_types = ["Full-service", "Casual dining", "Ethnic restaurant", "Cafe", "Delivery-focused", "Hotel restaurant"]
    regions = ["London", "South East", "North West", "West Midlands", "Scotland", "Wales", "Yorkshire", "South West"]
    meal_periods = ["Breakfast", "Lunch", "Dinner", "Late service"]
    weather_values = ["Clear", "Cloudy", "Rain", "Cold", "Warm"]
    dates = pd.date_range("2018-01-01", "2024-12-31", freq="D")

    records: list[dict[str, Any]] = []
    global_median_intensity = max(float(calibration["waste_intensity"].median()), 0.1)
    for record_id in range(n_rows):
        date = pd.Timestamp(rng.choice(dates))
        category = str(rng.choice(categories, p=category_probs))
        restaurant_type = str(rng.choice(restaurant_types, p=[0.22, 0.20, 0.16, 0.16, 0.16, 0.10]))
        region = str(rng.choice(regions, p=[0.27, 0.14, 0.12, 0.11, 0.10, 0.07, 0.10, 0.09]))
        meal_period = str(rng.choice(meal_periods, p=[0.14, 0.31, 0.48, 0.07]))
        weather = str(rng.choice(weather_values, p=[0.31, 0.24, 0.20, 0.13, 0.12]))
        event_flag = int(rng.random() < 0.11)
        weekend = int(date.dayofweek >= 5)

        base_demand = {
            "Full-service": 115, "Casual dining": 100, "Ethnic restaurant": 92,
            "Cafe": 74, "Delivery-focused": 128, "Hotel restaurant": 108,
        }[restaurant_type]
        meal_factor = {"Breakfast": 0.66, "Lunch": 0.94, "Dinner": 1.18, "Late service": 0.48}[meal_period]
        region_factor = {"London": 1.22, "South East": 1.08, "North West": 0.96, "West Midlands": 0.94,
                         "Scotland": 0.91, "Wales": 0.86, "Yorkshire": 0.92, "South West": 0.89}[region]
        weather_factor = {"Clear": 1.02, "Cloudy": 0.98, "Rain": 0.86, "Cold": 0.91, "Warm": 1.07}[weather]
        season_factor = 1 + 0.10 * math.sin((date.dayofyear / 365.25) * 2 * math.pi)
        weekend_factor = 1.12 if weekend else 1.0
        event_factor = 1.16 if event_flag else 1.0
        expected_demand = base_demand * meal_factor * region_factor * weather_factor * season_factor * weekend_factor * event_factor
        meals_sold = max(8, int(rng.normal(expected_demand, max(7, expected_demand * 0.11))))

        forecast_bias = rng.normal(1.09, 0.10)
        if weather == "Rain":
            forecast_bias += rng.normal(0.05, 0.03)
        meals_prepared = max(meals_sold, int(meals_sold * forecast_bias + rng.normal(4, 5)))
        unsold_meals = max(meals_prepared - meals_sold, 0)

        portion_size_g = float(np.clip(rng.normal(390 if meal_period == "Dinner" else 330, 52), 180, 650))
        ingredient_cost_gbp = float(np.clip(rng.normal(3.9, 1.35), 0.8, 12.0))
        selling_price_gbp = float(np.clip(ingredient_cost_gbp * rng.uniform(2.5, 4.2), 5.0, 55.0))
        inventory_kg = float(np.clip(meals_prepared * portion_size_g / 1000 * rng.uniform(1.08, 1.42), 5, 180))
        staff_experience_years = float(np.clip(rng.gamma(2.4, 1.7), 0.1, 18))
        previous_waste_rate = float(np.clip(rng.beta(2.0, 10.0), 0.015, 0.55))

        intensity = category_intensity.get(category, global_median_intensity) / global_median_intensity
        trim_rate = np.clip(0.028 * intensity + rng.normal(0, 0.008), 0.005, 0.14)
        spoilage_pressure = max(inventory_kg - meals_sold * portion_size_g / 1000, 0) * rng.uniform(0.03, 0.10)
        overproduction_waste = unsold_meals * portion_size_g / 1000 * rng.uniform(0.55, 0.88)
        plate_waste = meals_sold * portion_size_g / 1000 * np.clip(rng.normal(0.065, 0.018), 0.01, 0.16)
        prep_waste = meals_prepared * portion_size_g / 1000 * trim_rate
        weather_penalty = 0.7 if weather == "Rain" else 0.0
        inexperience_penalty = max(3.0 - staff_experience_years, 0) * 0.10
        waste_kg = max(0.05, overproduction_waste + plate_waste + prep_waste + spoilage_pressure + weather_penalty + inexperience_penalty + rng.normal(0, 0.75))

        reasons = {
            "Overproduction": overproduction_waste,
            "Plate leftovers": plate_waste,
            "Preparation waste": prep_waste,
            "Spoilage/stock rotation": spoilage_pressure,
        }
        waste_reason = max(reasons, key=reasons.get)
        cost_per_kg_gbp = max(category_cost.get(category, 1800) / 1000 * 0.79, 0.4)
        waste_cost_gbp = waste_kg * cost_per_kg_gbp

        records.append({
            "record_id": f"UKR-{record_id + 1:06d}",
            "date": date,
            "restaurant_type": restaurant_type,
            "region": region,
            "meal_period": meal_period,
            "food_category": category,
            "weather": weather,
            "event_flag": event_flag,
            "meals_prepared": meals_prepared,
            "meals_sold": meals_sold,
            "inventory_kg": round(inventory_kg, 3),
            "ingredient_cost_gbp": round(ingredient_cost_gbp, 3),
            "selling_price_gbp": round(selling_price_gbp, 3),
            "portion_size_g": round(portion_size_g, 2),
            "staff_experience_years": round(staff_experience_years, 2),
            "previous_waste_rate": round(previous_waste_rate, 4),
            "waste_reason": waste_reason,
            "waste_kg": round(waste_kg, 4),
            "waste_cost_gbp": round(waste_cost_gbp, 4),
            "source_status": "UK-focused simulation calibrated from global dataset",
        })

    return pd.DataFrame(records).sort_values("date").reset_index(drop=True)


n_sim = 1200 if FAST_MODE else SIMULATED_RESTAURANT_ROWS
restaurant_raw = construct_uk_restaurant_simulation(global_df, n_rows=n_sim)
restaurant_raw.to_csv(OUTPUT_DIR / "uk_restaurant_simulation_raw.csv", index=False)
print(f"UK restaurant simulation rows: {len(restaurant_raw):,}")
restaurant_raw.head()

# %% [markdown]
# ## 7. Restaurant feature engineering and exploratory analysis

# %%
def engineer_restaurant_features(df: pd.DataFrame) -> pd.DataFrame:
    data = df.copy()
    data["date"] = pd.to_datetime(data["date"], errors="coerce")
    data["year"] = data["date"].dt.year
    data["month"] = data["date"].dt.month
    data["quarter"] = data["date"].dt.quarter
    data["day_of_week"] = data["date"].dt.day_name()
    data["day_of_week_number"] = data["date"].dt.dayofweek
    data["weekend"] = (data["date"].dt.dayofweek >= 5).astype(int)
    data["unsold_meals"] = (data["meals_prepared"] - data["meals_sold"]).clip(lower=0)
    data["sell_through_rate"] = data["meals_sold"] / data["meals_prepared"].replace(0, np.nan)
    data["prep_to_sales_ratio"] = data["meals_prepared"] / data["meals_sold"].replace(0, np.nan)
    data["stock_to_sales_ratio"] = data["inventory_kg"] / data["meals_sold"].replace(0, np.nan)
    data["revenue_gbp"] = data["meals_sold"] * data["selling_price_gbp"]
    data["potential_food_cost_gbp"] = data["meals_prepared"] * data["ingredient_cost_gbp"]
    data["demand_gap"] = data["meals_prepared"] - data["meals_sold"]
    data["portion_inventory_kg"] = data["meals_prepared"] * data["portion_size_g"] / 1000
    data["seasonal_sin"] = np.sin(2 * np.pi * data["month"] / 12)
    data["seasonal_cos"] = np.cos(2 * np.pi * data["month"] / 12)
    data["observed_waste_rate"] = data["waste_kg"] / data["portion_inventory_kg"].replace(0, np.nan)
    data = data.replace([np.inf, -np.inf], np.nan)
    return data


restaurant_df = engineer_restaurant_features(restaurant_raw)
restaurant_df.to_csv(OUTPUT_DIR / "uk_restaurant_simulation_engineered.csv", index=False)
restaurant_overview = dataframe_overview(restaurant_df, "uk_restaurant_simulation")
restaurant_df.head()

# %%
restaurant_year = restaurant_df.groupby("year", as_index=False).agg(
    total_waste_kg=("waste_kg", "sum"),
    average_waste_kg=("waste_kg", "mean"),
    total_waste_cost_gbp=("waste_cost_gbp", "sum"),
    average_sell_through=("sell_through_rate", "mean"),
)
restaurant_year.to_csv(OUTPUT_DIR / "restaurant_year_summary.csv", index=False)

plt.figure(figsize=(10, 5))
plt.plot(restaurant_year["year"], restaurant_year["average_waste_kg"], marker="o")
plt.title("Simulated UK Restaurant Average Waste by Year")
plt.xlabel("Year")
plt.ylabel("Average waste per record (kg)")
plt.grid(alpha=0.25)
save_current_figure("09_restaurant_waste_by_year.png")

# %%
for group_col, filename, title in [
    ("restaurant_type", "10_waste_by_restaurant_type.png", "Average Waste by Restaurant Type"),
    ("food_category", "11_waste_by_food_category.png", "Average Waste by Food Category"),
    ("meal_period", "12_waste_by_meal_period.png", "Average Waste by Meal Period"),
    ("waste_reason", "13_waste_by_reason.png", "Total Waste by Main Waste Reason"),
]:
    agg_function = "sum" if group_col == "waste_reason" else "mean"
    grouped = restaurant_df.groupby(group_col)["waste_kg"].agg(agg_function).sort_values()
    plt.figure(figsize=(10, max(4.5, len(grouped) * 0.45)))
    plt.barh(grouped.index.astype(str), grouped.values)
    plt.title(title)
    plt.xlabel("Waste (kg)")
    save_current_figure(filename)

# %%
heatmap_data = restaurant_df.pivot_table(
    index="day_of_week",
    columns="meal_period",
    values="waste_kg",
    aggfunc="mean",
)
day_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
heatmap_data = heatmap_data.reindex(day_order)
plt.figure(figsize=(9, 6))
image = plt.imshow(heatmap_data.fillna(0).values, aspect="auto", cmap="magma")
plt.colorbar(image, label="Average waste (kg)")
plt.xticks(range(len(heatmap_data.columns)), heatmap_data.columns, rotation=30, ha="right")
plt.yticks(range(len(heatmap_data.index)), heatmap_data.index)
for i in range(heatmap_data.shape[0]):
    for j in range(heatmap_data.shape[1]):
        value = heatmap_data.iloc[i, j]
        plt.text(j, i, f"{value:.1f}" if pd.notna(value) else "-", ha="center", va="center", fontsize=8)
plt.title("Restaurant Waste Heatmap by Day and Meal Period")
save_current_figure("14_day_meal_waste_heatmap.png")

# %% [markdown]
# ## 8. Leakage-controlled chronological split and preprocessing

# %%
MODEL_FEATURES = [
    "year", "month", "quarter", "day_of_week", "weekend",
    "restaurant_type", "region", "meal_period", "food_category", "weather", "event_flag",
    "meals_prepared", "meals_sold", "inventory_kg", "ingredient_cost_gbp",
    "selling_price_gbp", "portion_size_g", "staff_experience_years", "previous_waste_rate",
    "unsold_meals", "sell_through_rate", "prep_to_sales_ratio", "stock_to_sales_ratio",
    "revenue_gbp", "potential_food_cost_gbp", "demand_gap", "portion_inventory_kg",
    "seasonal_sin", "seasonal_cos",
]
REGRESSION_TARGET = "waste_kg"

restaurant_df = restaurant_df.sort_values("date").reset_index(drop=True)
n_total = len(restaurant_df)
train_end = int(n_total * 0.70)
valid_end = int(n_total * 0.85)

train_df = restaurant_df.iloc[:train_end].copy()
valid_df = restaurant_df.iloc[train_end:valid_end].copy()
test_df = restaurant_df.iloc[valid_end:].copy()

X_train = train_df[MODEL_FEATURES]
y_train_reg = train_df[REGRESSION_TARGET]
X_valid = valid_df[MODEL_FEATURES]
y_valid_reg = valid_df[REGRESSION_TARGET]
X_test = test_df[MODEL_FEATURES]
y_test_reg = test_df[REGRESSION_TARGET]

# Risk thresholds are learned from training data only.
RISK_LOW_THRESHOLD = float(y_train_reg.quantile(0.50))
RISK_HIGH_THRESHOLD = float(y_train_reg.quantile(0.80))
RISK_LABELS = ["Low", "Medium", "High"]


def waste_risk_label(values: pd.Series | np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    return np.where(
        values <= RISK_LOW_THRESHOLD,
        "Low",
        np.where(values <= RISK_HIGH_THRESHOLD, "Medium", "High"),
    )


y_train_class_text = waste_risk_label(y_train_reg)
y_valid_class_text = waste_risk_label(y_valid_reg)
y_test_class_text = waste_risk_label(y_test_reg)

label_encoder = LabelEncoder()
label_encoder.fit(RISK_LABELS)
y_train_cls = label_encoder.transform(y_train_class_text)
y_valid_cls = label_encoder.transform(y_valid_class_text)
y_test_cls = label_encoder.transform(y_test_class_text)

numeric_features = [c for c in MODEL_FEATURES if pd.api.types.is_numeric_dtype(X_train[c])]
categorical_features = [c for c in MODEL_FEATURES if c not in numeric_features]

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])
categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", make_one_hot_encoder()),
])
preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_features),
    ("categorical", categorical_pipeline, categorical_features),
], remainder="drop")

split_summary = pd.DataFrame({
    "split": ["Training", "Validation", "Testing"],
    "rows": [len(train_df), len(valid_df), len(test_df)],
    "start_date": [train_df.date.min(), valid_df.date.min(), test_df.date.min()],
    "end_date": [train_df.date.max(), valid_df.date.max(), test_df.date.max()],
})
split_summary.to_csv(OUTPUT_DIR / "chronological_split_summary.csv", index=False)
print(split_summary)
print(f"Low/medium threshold: {RISK_LOW_THRESHOLD:.3f} kg")
print(f"Medium/high threshold: {RISK_HIGH_THRESHOLD:.3f} kg")

# %% [markdown]
# ## 9. Regression model comparison — predict waste quantity in kilograms

# %%
regression_estimators: dict[str, Any] = {
    "Dummy Mean Baseline": DummyRegressor(strategy="mean"),
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(
        n_estimators=120 if FAST_MODE else 320,
        min_samples_leaf=2,
        random_state=SEED,
        n_jobs=-1,
    ),
    "Gradient Boosting": GradientBoostingRegressor(
        n_estimators=100 if FAST_MODE else 220,
        learning_rate=0.045,
        max_depth=3,
        random_state=SEED,
        loss="huber",
    ),
}
if RUN_XGBOOST and XGBOOST_AVAILABLE:
    regression_estimators["XGBoost"] = XGBRegressor(
        n_estimators=140 if FAST_MODE else 380,
        max_depth=4,
        learning_rate=0.04,
        subsample=0.88,
        colsample_bytree=0.88,
        objective="reg:squarederror",
        eval_metric="rmse",
        random_state=SEED,
        n_jobs=-1,
    )
if RUN_SVM:
    regression_estimators["Support Vector Regression"] = SVR(C=8.0, epsilon=0.08, gamma="scale")
if RUN_NEURAL_NETWORK:
    regression_estimators["Neural Network"] = MLPRegressor(
        hidden_layer_sizes=(72, 36),
        activation="relu",
        alpha=0.001,
        learning_rate_init=0.002,
        max_iter=180 if FAST_MODE else 360,
        early_stopping=True,
        random_state=SEED,
    )

regression_models: dict[str, Pipeline] = {}
regression_rows: list[dict[str, Any]] = []
regression_predictions: dict[str, np.ndarray] = {}

for name, estimator in regression_estimators.items():
    print(f"Training regression model: {name}")
    pipeline = Pipeline([
        ("preprocessor", clone(preprocessor)),
        ("model", estimator),
    ])
    start = time.perf_counter()
    pipeline.fit(X_train, y_train_reg)
    training_seconds = time.perf_counter() - start

    start = time.perf_counter()
    valid_pred = pipeline.predict(X_valid)
    prediction_seconds = time.perf_counter() - start
    test_pred = np.maximum(pipeline.predict(X_test), 0)
    valid_pred = np.maximum(valid_pred, 0)

    regression_models[name] = pipeline
    regression_predictions[name] = test_pred
    regression_rows.append({
        "model": name,
        "validation_mae": mean_absolute_error(y_valid_reg, valid_pred),
        "validation_rmse": float(np.sqrt(mean_squared_error(y_valid_reg, valid_pred))),
        "validation_r2": r2_score(y_valid_reg, valid_pred),
        "test_mae": mean_absolute_error(y_test_reg, test_pred),
        "test_rmse": float(np.sqrt(mean_squared_error(y_test_reg, test_pred))),
        "test_r2": r2_score(y_test_reg, test_pred),
        "training_seconds": training_seconds,
        "validation_prediction_ms_per_record": prediction_seconds / max(len(X_valid), 1) * 1000,
    })

regression_results = pd.DataFrame(regression_rows).sort_values("validation_rmse").reset_index(drop=True)
BEST_REGRESSION_NAME = str(regression_results.iloc[0]["model"])
BEST_REGRESSION_MODEL = regression_models[BEST_REGRESSION_NAME]
BEST_REGRESSION_TEST_PRED = regression_predictions[BEST_REGRESSION_NAME]

regression_results.to_csv(OUTPUT_DIR / "regression_model_comparison.csv", index=False)
print(regression_results.round(4))
print(f"Selected regression model: {BEST_REGRESSION_NAME}")

# %%
plt.figure(figsize=(11, 6))
ordered = regression_results.sort_values("test_rmse", ascending=True)
plt.barh(ordered["model"], ordered["test_rmse"])
plt.title("Regression Model Comparison by Test RMSE")
plt.xlabel("RMSE (kg; lower is better)")
save_current_figure("15_regression_model_rmse.png")

plt.figure(figsize=(7, 7))
plt.scatter(y_test_reg, BEST_REGRESSION_TEST_PRED, alpha=0.55)
minimum = min(float(y_test_reg.min()), float(BEST_REGRESSION_TEST_PRED.min()))
maximum = max(float(y_test_reg.max()), float(BEST_REGRESSION_TEST_PRED.max()))
plt.plot([minimum, maximum], [minimum, maximum], linestyle="--")
plt.title(f"Actual vs Predicted Waste — {BEST_REGRESSION_NAME}")
plt.xlabel("Actual waste (kg)")
plt.ylabel("Predicted waste (kg)")
save_current_figure("16_actual_vs_predicted_waste.png")

residuals = y_test_reg.to_numpy() - BEST_REGRESSION_TEST_PRED
plt.figure(figsize=(9, 5))
plt.scatter(BEST_REGRESSION_TEST_PRED, residuals, alpha=0.55)
plt.axhline(0, linestyle="--")
plt.title(f"Residual Analysis — {BEST_REGRESSION_NAME}")
plt.xlabel("Predicted waste (kg)")
plt.ylabel("Residual (actual − predicted)")
save_current_figure("17_regression_residuals.png")

# %% [markdown]
# ## 10. Classification model comparison — low, medium or high waste risk

# %%
classification_estimators: dict[str, Any] = {
    "Dummy Majority Baseline": DummyClassifier(strategy="most_frequent"),
    "Logistic Regression": LogisticRegression(max_iter=1200, class_weight="balanced", random_state=SEED),
    "Random Forest": RandomForestClassifier(
        n_estimators=120 if FAST_MODE else 320,
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        random_state=SEED,
        n_jobs=-1,
    ),
    "Gradient Boosting": GradientBoostingClassifier(
        n_estimators=100 if FAST_MODE else 220,
        learning_rate=0.045,
        max_depth=3,
        random_state=SEED,
    ),
}
if RUN_XGBOOST and XGBOOST_AVAILABLE:
    classification_estimators["XGBoost"] = XGBClassifier(
        n_estimators=140 if FAST_MODE else 360,
        max_depth=4,
        learning_rate=0.04,
        subsample=0.88,
        colsample_bytree=0.88,
        objective="multi:softprob",
        num_class=len(label_encoder.classes_),
        eval_metric="mlogloss",
        random_state=SEED,
        n_jobs=-1,
    )
if RUN_SVM:
    classification_estimators["Support Vector Machine"] = SVC(
        C=5.0,
        kernel="rbf",
        class_weight="balanced",
        probability=True,
        random_state=SEED,
    )
if RUN_NEURAL_NETWORK:
    classification_estimators["Neural Network"] = MLPClassifier(
        hidden_layer_sizes=(72, 36),
        activation="relu",
        alpha=0.001,
        learning_rate_init=0.002,
        max_iter=180 if FAST_MODE else 360,
        early_stopping=True,
        random_state=SEED,
    )

classification_models: dict[str, Pipeline] = {}
classification_rows: list[dict[str, Any]] = []
classification_predictions: dict[str, np.ndarray] = {}
classification_probabilities: dict[str, np.ndarray | None] = {}

for name, estimator in classification_estimators.items():
    print(f"Training classification model: {name}")
    pipeline = Pipeline([
        ("preprocessor", clone(preprocessor)),
        ("model", estimator),
    ])
    start = time.perf_counter()
    pipeline.fit(X_train, y_train_cls)
    training_seconds = time.perf_counter() - start

    valid_pred = pipeline.predict(X_valid)
    test_pred = pipeline.predict(X_test)
    try:
        test_prob = pipeline.predict_proba(X_test)
        auc = roc_auc_score(y_test_cls, test_prob, multi_class="ovr", average="macro")
    except Exception:
        test_prob = None
        auc = np.nan

    classification_models[name] = pipeline
    classification_predictions[name] = test_pred
    classification_probabilities[name] = test_prob
    classification_rows.append({
        "model": name,
        "validation_accuracy": accuracy_score(y_valid_cls, valid_pred),
        "validation_macro_f1": f1_score(y_valid_cls, valid_pred, average="macro", zero_division=0),
        "test_accuracy": accuracy_score(y_test_cls, test_pred),
        "test_macro_precision": precision_score(y_test_cls, test_pred, average="macro", zero_division=0),
        "test_macro_recall": recall_score(y_test_cls, test_pred, average="macro", zero_division=0),
        "test_macro_f1": f1_score(y_test_cls, test_pred, average="macro", zero_division=0),
        "test_weighted_f1": f1_score(y_test_cls, test_pred, average="weighted", zero_division=0),
        "test_roc_auc_ovr": auc,
        "training_seconds": training_seconds,
    })

classification_results = pd.DataFrame(classification_rows).sort_values("validation_macro_f1", ascending=False).reset_index(drop=True)
BEST_CLASSIFICATION_NAME = str(classification_results.iloc[0]["model"])
BEST_CLASSIFICATION_MODEL = classification_models[BEST_CLASSIFICATION_NAME]
BEST_CLASS_TEST_PRED = classification_predictions[BEST_CLASSIFICATION_NAME]
BEST_CLASS_TEST_PROB = classification_probabilities[BEST_CLASSIFICATION_NAME]

classification_results.to_csv(OUTPUT_DIR / "classification_model_comparison.csv", index=False)
print(classification_results.round(4))
print(f"Selected classification model: {BEST_CLASSIFICATION_NAME}")

# %%
plt.figure(figsize=(11, 6))
ordered = classification_results.sort_values("test_macro_f1")
plt.barh(ordered["model"], ordered["test_macro_f1"])
plt.title("Classification Model Comparison by Test Macro F1")
plt.xlabel("Macro F1 (higher is better)")
plt.xlim(0, 1)
save_current_figure("18_classification_model_f1.png")

class_names = list(label_encoder.classes_)
cm = confusion_matrix(y_test_cls, BEST_CLASS_TEST_PRED, labels=np.arange(len(class_names)))
plt.figure(figsize=(7, 6))
image = plt.imshow(cm, cmap="Blues")
plt.colorbar(image)
plt.xticks(range(len(class_names)), class_names)
plt.yticks(range(len(class_names)), class_names)
plt.xlabel("Predicted risk")
plt.ylabel("Actual risk")
plt.title(f"Confusion Matrix — {BEST_CLASSIFICATION_NAME}")
for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        plt.text(j, i, str(cm[i, j]), ha="center", va="center")
save_current_figure("19_best_classifier_confusion_matrix.png")

classification_report_df = pd.DataFrame(
    classification_report(
        y_test_cls,
        BEST_CLASS_TEST_PRED,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
).T
classification_report_df.to_csv(OUTPUT_DIR / "best_classifier_class_report.csv")
classification_report_df

# %% [markdown]
# ## 11. Feature importance and explainable AI

# %%
def get_transformed_feature_names(pipeline: Pipeline) -> list[str]:
    transformer = pipeline.named_steps["preprocessor"]
    try:
        return list(transformer.get_feature_names_out())
    except Exception:
        return [f"feature_{i}" for i in range(transformer.transform(X_train.iloc[:1]).shape[1])]


def clean_transformed_name(name: str) -> str:
    name = re.sub(r"^(numeric|categorical)__", "", name)
    return name.replace("_", " ")


def compute_global_importance(pipeline: Pipeline, X_reference: pd.DataFrame, y_reference: pd.Series) -> pd.DataFrame:
    model = pipeline.named_steps["model"]
    feature_names = get_transformed_feature_names(pipeline)
    transformed = pipeline.named_steps["preprocessor"].transform(X_reference)
    if hasattr(model, "feature_importances_"):
        importance = np.asarray(model.feature_importances_)
    elif hasattr(model, "coef_"):
        coefficients = np.asarray(model.coef_)
        importance = np.mean(np.abs(coefficients), axis=0) if coefficients.ndim > 1 else np.abs(coefficients)
    else:
        perm = permutation_importance(
            pipeline,
            X_reference,
            y_reference,
            n_repeats=5,
            random_state=SEED,
            scoring="neg_root_mean_squared_error",
        )
        return pd.DataFrame({
            "feature": X_reference.columns,
            "importance": perm.importances_mean,
        }).sort_values("importance", ascending=False)

    size = min(len(feature_names), len(importance))
    output = pd.DataFrame({
        "feature": [clean_transformed_name(v) for v in feature_names[:size]],
        "importance": importance[:size],
    })
    return output.groupby("feature", as_index=False)["importance"].sum().sort_values("importance", ascending=False)


global_importance = compute_global_importance(BEST_REGRESSION_MODEL, X_test, y_test_reg)
global_importance.to_csv(OUTPUT_DIR / "best_regression_feature_importance.csv", index=False)

plt.figure(figsize=(11, 7))
plot_data = global_importance.head(18).sort_values("importance")
plt.barh(plot_data["feature"], plot_data["importance"])
plt.title(f"Global Feature Importance — {BEST_REGRESSION_NAME}")
plt.xlabel("Importance")
save_current_figure("20_global_feature_importance.png")

global_importance.head(15)

# %%
SHAP_SUMMARY_PATH: Path | None = None
SHAP_LOCAL_PATH: Path | None = None
shap_explanation_status = "Not generated"

if RUN_SHAP and SHAP_AVAILABLE:
    try:
        pipeline = BEST_REGRESSION_MODEL
        model = pipeline.named_steps["model"]
        transformer = pipeline.named_steps["preprocessor"]
        feature_names = get_transformed_feature_names(pipeline)
        background_original = X_train.sample(min(180, len(X_train)), random_state=SEED)
        explain_original = X_test.sample(min(120, len(X_test)), random_state=SEED)
        background = transformer.transform(background_original)
        explain_data = transformer.transform(explain_original)

        if hasattr(model, "feature_importances_"):
            explainer = shap.TreeExplainer(model)
            shap_values = explainer.shap_values(explain_data)
            if isinstance(shap_values, list):
                shap_values = shap_values[0]
        elif hasattr(model, "coef_"):
            explainer = shap.LinearExplainer(model, background)
            shap_values = explainer.shap_values(explain_data)
        else:
            explainer = shap.Explainer(model.predict, background[:60])
            shap_values = explainer(explain_data[:35]).values
            explain_data = explain_data[:35]

        plt.figure()
        shap.summary_plot(shap_values, explain_data, feature_names=feature_names, show=False, max_display=18)
        SHAP_SUMMARY_PATH = FIGURE_DIR / "21_shap_summary.png"
        plt.savefig(SHAP_SUMMARY_PATH, dpi=180, bbox_inches="tight")
        plt.show()
        plt.close()

        local_values = np.asarray(shap_values)[0]
        top = np.argsort(np.abs(local_values))[-12:]
        plt.figure(figsize=(9, 6))
        plt.barh([clean_transformed_name(feature_names[i]) for i in top], local_values[top])
        plt.axvline(0, linewidth=1)
        plt.title("Local SHAP Explanation for One Test Record")
        plt.xlabel("SHAP contribution to predicted waste")
        SHAP_LOCAL_PATH = save_current_figure("22_shap_local_explanation.png")
        shap_explanation_status = "SHAP summary and local explanation generated"
    except Exception as exc:
        shap_explanation_status = f"SHAP could not be generated: {exc}"
else:
    shap_explanation_status = "SHAP was disabled or unavailable"

print(shap_explanation_status)

# %%
LIME_REPORT_PATH: Path | None = None
lime_status = "Not generated"
if RUN_LIME and LIME_AVAILABLE:
    try:
        transformer = BEST_REGRESSION_MODEL.named_steps["preprocessor"]
        model = BEST_REGRESSION_MODEL.named_steps["model"]
        transformed_train = transformer.transform(X_train.sample(min(800, len(X_train)), random_state=SEED))
        transformed_test = transformer.transform(X_test.iloc[[0]])
        feature_names = get_transformed_feature_names(BEST_REGRESSION_MODEL)
        lime_explainer = LimeTabularExplainer(
            transformed_train,
            feature_names=feature_names,
            mode="regression",
            discretize_continuous=True,
            random_state=SEED,
        )
        explanation = lime_explainer.explain_instance(
            transformed_test[0],
            model.predict,
            num_features=min(12, transformed_test.shape[1]),
        )
        LIME_REPORT_PATH = REPORT_DIR / "lime_local_explanation.html"
        explanation.save_to_file(str(LIME_REPORT_PATH))
        lime_status = f"LIME report generated: {LIME_REPORT_PATH}"
    except Exception as exc:
        lime_status = f"LIME could not be generated: {exc}"
else:
    lime_status = "LIME was disabled or unavailable"
print(lime_status)

# %% [markdown]
# ## 12. Sustainability scenario and recommendation engine

# %%
def expected_reduction_fraction(risk: str) -> float:
    return {
        "Low": EXPECTED_REDUCTION_LOW,
        "Medium": EXPECTED_REDUCTION_MEDIUM,
        "High": EXPECTED_REDUCTION_HIGH,
    }.get(risk, EXPECTED_REDUCTION_MEDIUM)


def build_recommendations(row: pd.Series | dict[str, Any], predicted_waste: float, risk: str) -> list[str]:
    row = pd.Series(row)
    recommendations: list[str] = []
    prep_ratio = float(row.get("prep_to_sales_ratio", 1.0))
    sell_through = float(row.get("sell_through_rate", 1.0))
    stock_ratio = float(row.get("stock_to_sales_ratio", 0.0))
    portion = float(row.get("portion_size_g", 350))
    previous_rate = float(row.get("previous_waste_rate", 0.1))
    meal_period = str(row.get("meal_period", "service"))
    food_category = str(row.get("food_category", "the selected category"))

    if prep_ratio > 1.15 or sell_through < 0.86:
        recommendations.append(
            f"Reduce the first preparation batch for {food_category} during {meal_period.lower()} service and replenish in smaller batches."
        )
    if stock_ratio > 0.35:
        recommendations.append("Review ordering levels and apply first-expire-first-out stock rotation before the next delivery.")
    if portion > 430:
        recommendations.append("Test a smaller standard portion or offer two portion sizes to reduce plate leftovers.")
    if previous_rate > 0.18:
        recommendations.append("Create a manager review for this category because its historical waste rate is above the preferred level.")
    if int(row.get("event_flag", 0)) == 0 and str(row.get("weather", "")) == "Rain":
        recommendations.append("Use the weather-adjusted demand forecast; rainy conditions may reduce walk-in demand.")
    if risk == "High":
        recommendations.append("Require a pre-service production check and record the final cause of waste for learning and accountability.")
    if not recommendations:
        recommendations.append("Maintain current preparation levels, continue daily measurement and review any repeated category-level waste pattern.")
    return recommendations[:5]


test_predictions = test_df[["record_id", "date", "waste_kg", "waste_cost_gbp"]].copy()
test_predictions["predicted_waste_kg"] = BEST_REGRESSION_TEST_PRED
test_predictions["actual_risk"] = label_encoder.inverse_transform(y_test_cls)
test_predictions["predicted_risk"] = label_encoder.inverse_transform(BEST_CLASS_TEST_PRED)
test_predictions["absolute_error_kg"] = np.abs(test_predictions["waste_kg"] - test_predictions["predicted_waste_kg"])
test_predictions["expected_reduction_fraction"] = test_predictions["predicted_risk"].map({
    "Low": EXPECTED_REDUCTION_LOW,
    "Medium": EXPECTED_REDUCTION_MEDIUM,
    "High": EXPECTED_REDUCTION_HIGH,
})
test_predictions["scenario_reduced_waste_kg"] = test_predictions["predicted_waste_kg"] * (1 - test_predictions["expected_reduction_fraction"])
test_predictions["scenario_avoided_waste_kg"] = test_predictions["predicted_waste_kg"] - test_predictions["scenario_reduced_waste_kg"]

test_predictions.to_csv(OUTPUT_DIR / "test_predictions_and_reduction_scenario.csv", index=False)

scenario_summary = pd.DataFrame({
    "metric": [
        "Predicted waste before recommendations (kg)",
        "Scenario waste after recommendations (kg)",
        "Scenario avoided waste (kg)",
        "Scenario waste reduction (%)",
    ],
    "value": [
        test_predictions["predicted_waste_kg"].sum(),
        test_predictions["scenario_reduced_waste_kg"].sum(),
        test_predictions["scenario_avoided_waste_kg"].sum(),
        100 * test_predictions["scenario_avoided_waste_kg"].sum() / max(test_predictions["predicted_waste_kg"].sum(), 1e-6),
    ],
})
scenario_summary.to_csv(OUTPUT_DIR / "sustainability_scenario_summary.csv", index=False)
scenario_summary

# %%
plt.figure(figsize=(8, 5))
labels = ["Before recommendations", "After scenario"]
values = [
    test_predictions["predicted_waste_kg"].sum(),
    test_predictions["scenario_reduced_waste_kg"].sum(),
]
plt.bar(labels, values)
plt.title("Modelled Waste-Reduction Scenario on the Test Period")
plt.ylabel("Predicted waste (kg)")
save_current_figure("23_waste_reduction_scenario.png")

# %% [markdown]
# ## 13. Save models, tables, workbook and automatic Chapter 4 notes

# %%
MODEL_BUNDLE = {
    "best_regression_name": BEST_REGRESSION_NAME,
    "best_regression_model": BEST_REGRESSION_MODEL,
    "best_classification_name": BEST_CLASSIFICATION_NAME,
    "best_classification_model": BEST_CLASSIFICATION_MODEL,
    "label_encoder": label_encoder,
    "model_features": MODEL_FEATURES,
    "risk_low_threshold": RISK_LOW_THRESHOLD,
    "risk_high_threshold": RISK_HIGH_THRESHOLD,
    "global_schema_mapping": detected_mapping,
    "global_source_is_dummy": USING_DUMMY_GLOBAL_DATA,
}
MODEL_BUNDLE_PATH = MODEL_DIR / "foodwise_ai_model_bundle.joblib"
joblib.dump(MODEL_BUNDLE, MODEL_BUNDLE_PATH)

summary_text = f"""
FOODWISE AI — AUTOMATIC RESULTS SUMMARY
========================================

Data status
-----------
Global source table: {SOURCE_TABLE_PATH if SOURCE_TABLE_PATH else 'Synthetic fallback'}
Global synthetic fallback used: {USING_DUMMY_GLOBAL_DATA}
Global standardised records: {len(global_df):,}
UK restaurant simulation records: {len(restaurant_df):,}
Restaurant simulation status: Simulated operational data, calibrated from global food-category/year patterns.

Regression task
---------------
Selected model: {BEST_REGRESSION_NAME}
Test MAE: {float(regression_results.loc[regression_results.model == BEST_REGRESSION_NAME, 'test_mae'].iloc[0]):.4f} kg
Test RMSE: {float(regression_results.loc[regression_results.model == BEST_REGRESSION_NAME, 'test_rmse'].iloc[0]):.4f} kg
Test R-squared: {float(regression_results.loc[regression_results.model == BEST_REGRESSION_NAME, 'test_r2'].iloc[0]):.4f}

Classification task
-------------------
Selected model: {BEST_CLASSIFICATION_NAME}
Test accuracy: {float(classification_results.loc[classification_results.model == BEST_CLASSIFICATION_NAME, 'test_accuracy'].iloc[0]):.4f}
Test macro F1: {float(classification_results.loc[classification_results.model == BEST_CLASSIFICATION_NAME, 'test_macro_f1'].iloc[0]):.4f}
Low/medium threshold: {RISK_LOW_THRESHOLD:.4f} kg
Medium/high threshold: {RISK_HIGH_THRESHOLD:.4f} kg

Scenario analysis
-----------------
The recommendation impact is a modelled scenario, not an observed causal result.
Estimated scenario reduction: {float(scenario_summary.loc[scenario_summary.metric == 'Scenario waste reduction (%)', 'value'].iloc[0]):.2f}%

Explainability
--------------
{shap_explanation_status}
{lime_status}

Important interpretation note
-----------------------------
Results obtained from the synthetic fallback or UK restaurant simulation should be described as prototype evidence.
They must not be represented as observed performance of real UK restaurants. The global source dataset can be used
for descriptive international analysis, while the simulated restaurant data demonstrates the proposed digital system.
""".strip()

(OUTPUT_DIR / "automatic_results_summary.txt").write_text(summary_text, encoding="utf-8")

chapter4_template = f"""
# Chapter 4: Results and Analysis — Drafting Template

## 4.1 Dataset Preparation
The project loaded **{len(global_df):,}** standardised global food-wastage records. The dataset status was
**{'synthetic fallback' if USING_DUMMY_GLOBAL_DATA else 'uploaded secondary dataset'}**. Because the source did not
provide complete restaurant-operational variables, a clearly labelled UK restaurant simulation of
**{len(restaurant_df):,}** observations was constructed in line with Chapter 3. The simulation included meal demand,
preparation, inventory, cost, weather, service period and food-category variables.

## 4.2 Descriptive Findings
Use Figures 02–14 and Tables in `smart_food_waste_results.xlsx` to discuss annual trends, food categories,
countries, restaurant types, meal periods, waste reasons and the day-by-service heatmap. Avoid causal wording.

## 4.3 Regression Model Performance
The validation procedure selected **{BEST_REGRESSION_NAME}**. Its test MAE was
**{float(regression_results.loc[regression_results.model == BEST_REGRESSION_NAME, 'test_mae'].iloc[0]):.3f} kg**,
RMSE was **{float(regression_results.loc[regression_results.model == BEST_REGRESSION_NAME, 'test_rmse'].iloc[0]):.3f} kg**,
and R² was **{float(regression_results.loc[regression_results.model == BEST_REGRESSION_NAME, 'test_r2'].iloc[0]):.3f}**.
Compare this result with every baseline in the regression model table.

## 4.4 Waste-Risk Classification
The selected classifier was **{BEST_CLASSIFICATION_NAME}**, with test accuracy of
**{float(classification_results.loc[classification_results.model == BEST_CLASSIFICATION_NAME, 'test_accuracy'].iloc[0]):.3f}**
and macro F1 of **{float(classification_results.loc[classification_results.model == BEST_CLASSIFICATION_NAME, 'test_macro_f1'].iloc[0]):.3f}**.
Discuss the confusion matrix and class-level report, particularly missed high-risk cases.

## 4.5 Explainability
Discuss the global importance chart, SHAP outputs and LIME HTML report where generated. Explain the most influential
operational drivers in managerial language and acknowledge that post-hoc explanations are supporting evidence rather
than proof of causality.

## 4.6 Recommendation Scenario
The prototype estimated a **{float(scenario_summary.loc[scenario_summary.metric == 'Scenario waste reduction (%)', 'value'].iloc[0]):.2f}%**
scenario reduction when risk-based actions were applied. This is a simulated planning scenario, not a controlled before-and-after intervention.

## 4.7 Research-Question Mapping
- **RQ1:** Use global and restaurant descriptive outputs to identify major waste patterns and operational causes.
- **RQ2:** Explain how the pipeline improves monitoring through automated cleaning, prediction, XAI and dashboards.
- **RQ3:** Compare regression and classification models using the exported tables.
- **RQ4:** Evaluate the Gradio dashboard, recommendations and scenario analysis as managerial decision support.
""".strip()
(OUTPUT_DIR / "chapter4_results_template.md").write_text(chapter4_template, encoding="utf-8")

# Save a sample batch file for Gradio testing.
sample_batch = test_df[MODEL_FEATURES].head(12).copy()
sample_batch.to_csv(OUTPUT_DIR / "sample_restaurant_batch.csv", index=False)

workbook_path = OUTPUT_DIR / "smart_food_waste_results.xlsx"
with pd.ExcelWriter(workbook_path, engine="openpyxl") as writer:
    global_overview.to_excel(writer, sheet_name="Global Data Dictionary", index=False)
    global_df.head(5000).to_excel(writer, sheet_name="Global Standardised", index=False)
    year_trend.to_excel(writer, sheet_name="Global Year Trends", index=False)
    category_summary.to_excel(writer, sheet_name="Food Categories", index=False)
    country_summary.to_excel(writer, sheet_name="Country Summary", index=False)
    restaurant_overview.to_excel(writer, sheet_name="Restaurant Dictionary", index=False)
    restaurant_df.head(5000).to_excel(writer, sheet_name="Restaurant Simulation", index=False)
    split_summary.to_excel(writer, sheet_name="Data Splits", index=False)
    regression_results.to_excel(writer, sheet_name="Regression Results", index=False)
    classification_results.to_excel(writer, sheet_name="Classification Results", index=False)
    classification_report_df.to_excel(writer, sheet_name="Class Report")
    global_importance.to_excel(writer, sheet_name="Feature Importance", index=False)
    test_predictions.to_excel(writer, sheet_name="Test Predictions", index=False)
    scenario_summary.to_excel(writer, sheet_name="Reduction Scenario", index=False)

OUTPUT_ZIP_PATH = Path("/content/foodwise_ai_complete_outputs.zip")
if OUTPUT_ZIP_PATH.exists():
    OUTPUT_ZIP_PATH.unlink()
shutil.make_archive(str(OUTPUT_ZIP_PATH.with_suffix("")), "zip", root_dir=OUTPUT_DIR)

print(summary_text)
print(f"Workbook: {workbook_path}")
print(f"Model bundle: {MODEL_BUNDLE_PATH}")
print(f"Complete outputs: {OUTPUT_ZIP_PATH}")

# %% [markdown]
# ## 14. Gradio decision-support application
# The application supports a single restaurant scenario, batch CSV/XLSX scoring, dashboard analytics,
# local model drivers and practical waste-reduction recommendations.

# %%
def prepare_ui_record(
    date_value: str,
    restaurant_type: str,
    region: str,
    meal_period: str,
    food_category: str,
    weather: str,
    event_flag: bool,
    meals_prepared: float,
    meals_sold: float,
    inventory_kg: float,
    ingredient_cost_gbp: float,
    selling_price_gbp: float,
    portion_size_g: float,
    staff_experience_years: float,
    previous_waste_rate_percent: float,
) -> pd.DataFrame:
    date = pd.to_datetime(date_value, errors="coerce")
    if pd.isna(date):
        date = pd.Timestamp("2024-06-15")
    raw = pd.DataFrame([{
        "record_id": "LIVE-SCENARIO",
        "date": date,
        "restaurant_type": restaurant_type,
        "region": region,
        "meal_period": meal_period,
        "food_category": food_category,
        "weather": weather,
        "event_flag": int(bool(event_flag)),
        "meals_prepared": float(meals_prepared),
        "meals_sold": float(meals_sold),
        "inventory_kg": float(inventory_kg),
        "ingredient_cost_gbp": float(ingredient_cost_gbp),
        "selling_price_gbp": float(selling_price_gbp),
        "portion_size_g": float(portion_size_g),
        "staff_experience_years": float(staff_experience_years),
        "previous_waste_rate": float(previous_waste_rate_percent) / 100,
        "waste_reason": "Prediction scenario",
        "waste_kg": 0.0,
        "waste_cost_gbp": 0.0,
        "source_status": "User scenario",
    }])
    engineered = engineer_restaurant_features(raw)
    for feature in MODEL_FEATURES:
        if feature not in engineered:
            engineered[feature] = np.nan
    return engineered


def local_sensitivity_explanation(row_features: pd.DataFrame, max_features: int = 8) -> pd.DataFrame:
    baseline = float(np.maximum(BEST_REGRESSION_MODEL.predict(row_features[MODEL_FEATURES])[0], 0))
    impacts = []
    numeric_ui_features = [
        "meals_prepared", "meals_sold", "inventory_kg", "ingredient_cost_gbp",
        "portion_size_g", "staff_experience_years", "previous_waste_rate",
    ]
    training_std = X_train[numeric_ui_features].std(numeric_only=True)
    for feature in numeric_ui_features:
        perturbed = row_features.copy()
        step = max(float(training_std.get(feature, 1.0)) * 0.12, 0.01)
        perturbed[feature] = perturbed[feature].astype(float) + step
        if feature in {"meals_prepared", "meals_sold"}:
            perturbed[feature] = perturbed[feature].round()
        # Recompute engineered ratios after perturbing raw operational values.
        perturbed["unsold_meals"] = (perturbed["meals_prepared"] - perturbed["meals_sold"]).clip(lower=0)
        perturbed["sell_through_rate"] = perturbed["meals_sold"] / perturbed["meals_prepared"].replace(0, np.nan)
        perturbed["prep_to_sales_ratio"] = perturbed["meals_prepared"] / perturbed["meals_sold"].replace(0, np.nan)
        perturbed["stock_to_sales_ratio"] = perturbed["inventory_kg"] / perturbed["meals_sold"].replace(0, np.nan)
        perturbed["revenue_gbp"] = perturbed["meals_sold"] * perturbed["selling_price_gbp"]
        perturbed["potential_food_cost_gbp"] = perturbed["meals_prepared"] * perturbed["ingredient_cost_gbp"]
        perturbed["demand_gap"] = perturbed["meals_prepared"] - perturbed["meals_sold"]
        perturbed["portion_inventory_kg"] = perturbed["meals_prepared"] * perturbed["portion_size_g"] / 1000
        prediction = float(np.maximum(BEST_REGRESSION_MODEL.predict(perturbed[MODEL_FEATURES])[0], 0))
        impacts.append({
            "driver": feature.replace("_", " ").title(),
            "estimated_effect_kg": prediction - baseline,
            "absolute_effect": abs(prediction - baseline),
        })
    return pd.DataFrame(impacts).sort_values("absolute_effect", ascending=False).head(max_features)


def risk_probability_chart(probabilities: np.ndarray | None, predicted_risk: str):
    if not PLOTLY_AVAILABLE:
        return None
    if probabilities is None:
        values = [0.05, 0.15, 0.80] if predicted_risk == "High" else ([0.15, 0.70, 0.15] if predicted_risk == "Medium" else [0.80, 0.15, 0.05])
    else:
        values = probabilities.tolist()
    figure = go.Figure(go.Bar(x=class_names, y=values, text=[f"{v:.1%}" for v in values], textposition="auto"))
    figure.update_layout(
        title="Waste-Risk Probability",
        yaxis_title="Probability",
        yaxis_tickformat=".0%",
        margin=dict(l=30, r=20, t=55, b=35),
        height=330,
    )
    return figure


def driver_chart(driver_df: pd.DataFrame):
    if not PLOTLY_AVAILABLE or driver_df.empty:
        return None
    data = driver_df.sort_values("estimated_effect_kg")
    figure = go.Figure(go.Bar(
        x=data["estimated_effect_kg"],
        y=data["driver"],
        orientation="h",
        text=[f"{v:+.2f} kg" for v in data["estimated_effect_kg"]],
        textposition="auto",
    ))
    figure.update_layout(
        title="Local Model Sensitivity",
        xaxis_title="Estimated change in predicted waste",
        margin=dict(l=30, r=20, t=55, b=35),
        height=390,
    )
    return figure


def predict_restaurant_scenario(*inputs):
    row = prepare_ui_record(*inputs)
    features = row[MODEL_FEATURES]
    predicted_waste = float(np.maximum(BEST_REGRESSION_MODEL.predict(features)[0], 0))
    predicted_class_code = int(BEST_CLASSIFICATION_MODEL.predict(features)[0])
    predicted_risk = str(label_encoder.inverse_transform([predicted_class_code])[0])
    try:
        risk_probabilities = BEST_CLASSIFICATION_MODEL.predict_proba(features)[0]
        confidence = float(np.max(risk_probabilities))
    except Exception:
        risk_probabilities = None
        confidence = 1.0

    expected_reduction = expected_reduction_fraction(predicted_risk)
    avoided_waste = predicted_waste * expected_reduction
    expected_after = predicted_waste - avoided_waste
    cost_per_kg = max(float(row["ingredient_cost_gbp"].iloc[0]) / max(float(row["portion_size_g"].iloc[0]) / 1000, 0.05), 0.1)
    estimated_cost = predicted_waste * cost_per_kg
    potential_saving = avoided_waste * cost_per_kg
    recommendations = build_recommendations(row.iloc[0], predicted_waste, predicted_risk)
    drivers = local_sensitivity_explanation(row)

    risk_class = predicted_risk.lower()
    result_html = f"""
    <div class='result-card risk-{risk_class}'>
      <div class='eyebrow'>AI DECISION SUPPORT</div>
      <h2>{predicted_risk} waste risk</h2>
      <div class='metric-grid'>
        <div><span>Predicted waste</span><strong>{predicted_waste:.2f} kg</strong></div>
        <div><span>Model confidence</span><strong>{confidence:.1%}</strong></div>
        <div><span>Estimated waste cost</span><strong>£{estimated_cost:,.2f}</strong></div>
        <div><span>Scenario saving</span><strong>{avoided_waste:.2f} kg</strong></div>
      </div>
      <p>The scenario assumes a {expected_reduction:.0%} potential reduction after recommended actions,
      leaving approximately <b>{expected_after:.2f} kg</b>. This is a planning scenario, not a guaranteed outcome.</p>
    </div>
    """
    recommendation_md = "### Recommended operational actions\n" + "\n".join(f"{i+1}. {text}" for i, text in enumerate(recommendations))
    recommendation_md += f"\n\n**Illustrative cost saving:** £{potential_saving:,.2f} per comparable service record."
    driver_table = drivers[["driver", "estimated_effect_kg"]].rename(columns={
        "driver": "Operational driver",
        "estimated_effect_kg": "Local model effect (kg)",
    })
    return result_html, recommendation_md, risk_probability_chart(risk_probabilities, predicted_risk), driver_chart(drivers), driver_table


def load_batch_input(file_value: Any) -> pd.DataFrame:
    if file_value is None:
        raise ValueError("Upload a CSV or Excel file.")
    path = Path(file_value if isinstance(file_value, str) else getattr(file_value, "name", str(file_value)))
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)
    if path.suffix.lower() in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    raise ValueError("Only CSV and Excel files are supported.")


def score_batch_file(file_value: Any):
    try:
        batch = load_batch_input(file_value)
        batch.columns = [clean_column_name(c) for c in batch.columns]
        missing = [feature for feature in MODEL_FEATURES if feature not in batch.columns]
        if missing:
            return pd.DataFrame({"error": ["Missing required columns: " + ", ".join(missing)]}), None, None
        batch_features = batch[MODEL_FEATURES].copy()
        predictions = np.maximum(BEST_REGRESSION_MODEL.predict(batch_features), 0)
        risk_codes = BEST_CLASSIFICATION_MODEL.predict(batch_features)
        risks = label_encoder.inverse_transform(risk_codes.astype(int))
        result = batch.copy()
        result["predicted_waste_kg"] = predictions
        result["predicted_risk"] = risks
        result["expected_reduction_fraction"] = pd.Series(risks).map({
            "Low": EXPECTED_REDUCTION_LOW,
            "Medium": EXPECTED_REDUCTION_MEDIUM,
            "High": EXPECTED_REDUCTION_HIGH,
        }).to_numpy()
        result["scenario_avoided_waste_kg"] = result["predicted_waste_kg"] * result["expected_reduction_fraction"]
        export_path = OUTPUT_DIR / "gradio_batch_predictions.csv"
        result.to_csv(export_path, index=False)
        if PLOTLY_AVAILABLE:
            summary = result.groupby("predicted_risk", as_index=False).agg(
                records=("predicted_risk", "size"),
                predicted_waste_kg=("predicted_waste_kg", "sum"),
            )
            figure = px.bar(summary, x="predicted_risk", y="predicted_waste_kg", text="records", title="Batch Predicted Waste by Risk Level")
        else:
            figure = None
        return result.head(250), figure, str(export_path)
    except Exception as exc:
        return pd.DataFrame({"error": [str(exc)]}), None, None


def overview_dashboard_figure():
    if not PLOTLY_AVAILABLE:
        return None
    data = restaurant_df.groupby(["year", "waste_reason"], as_index=False)["waste_kg"].sum()
    figure = px.area(data, x="year", y="waste_kg", color="waste_reason", title="Simulated UK Restaurant Waste Trend by Cause")
    figure.update_layout(yaxis_title="Waste (kg)", height=430)
    return figure


def model_dashboard_figure():
    if not PLOTLY_AVAILABLE:
        return None
    data = regression_results[["model", "test_rmse", "test_mae"]].melt("model", var_name="metric", value_name="value")
    figure = px.bar(data, x="value", y="model", color="metric", barmode="group", orientation="h", title="Regression Model Performance")
    figure.update_layout(height=470, xaxis_title="Error (kg; lower is better)")
    return figure

# %%
CUSTOM_CSS = """
:root {
  --fw-ink: #10231f;
  --fw-muted: #5e716c;
  --fw-card: rgba(255,255,255,.86);
  --fw-green: #0f9f74;
  --fw-lime: #b9dc57;
  --fw-amber: #f7ae45;
}
.gradio-container {
  background:
    radial-gradient(circle at 8% 10%, rgba(91, 211, 164, .23), transparent 28%),
    radial-gradient(circle at 92% 4%, rgba(247, 174, 69, .18), transparent 24%),
    linear-gradient(145deg, #f4fbf7 0%, #f8f6ed 52%, #eef8f5 100%);
  color: var(--fw-ink);
}
#hero {
  padding: 32px;
  border: 1px solid rgba(255,255,255,.75);
  border-radius: 28px;
  background: linear-gradient(125deg, rgba(6,91,71,.96), rgba(15,159,116,.92) 58%, rgba(91,183,128,.88));
  box-shadow: 0 22px 55px rgba(23, 79, 65, .18);
  overflow: hidden;
}
#hero h1 { color: white; font-size: clamp(2.2rem, 5vw, 4.5rem); line-height: .98; margin: 0; letter-spacing: -.04em; }
#hero p { color: rgba(255,255,255,.84); font-size: 1.03rem; max-width: 850px; margin: 16px 0 0; }
.hero-pill { display:inline-block; padding:8px 13px; border-radius:999px; background:rgba(255,255,255,.14); color:white; font-weight:700; margin-bottom:18px; }
.panel, .form { background: var(--fw-card) !important; border:1px solid rgba(27,83,68,.10) !important; box-shadow:0 16px 38px rgba(46,79,70,.08) !important; border-radius:22px !important; }
.result-card { padding:24px; border-radius:24px; background:white; border-left:8px solid var(--fw-green); box-shadow:0 16px 36px rgba(30,70,60,.10); }
.result-card.risk-high { border-left-color:#d85d4a; background:linear-gradient(145deg,#fff,#fff2ef); }
.result-card.risk-medium { border-left-color:#e6a034; background:linear-gradient(145deg,#fff,#fff8e8); }
.result-card.risk-low { border-left-color:#15966d; background:linear-gradient(145deg,#fff,#edfbf5); }
.result-card h2 { margin:.25rem 0 1rem; font-size:2rem; }
.eyebrow { font-size:.72rem; font-weight:800; letter-spacing:.15em; color:var(--fw-muted); }
.metric-grid { display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:12px; margin:14px 0; }
.metric-grid div { padding:14px; border-radius:16px; background:rgba(255,255,255,.72); border:1px solid rgba(20,80,65,.10); }
.metric-grid span { display:block; color:var(--fw-muted); font-size:.78rem; }
.metric-grid strong { display:block; font-size:1.25rem; margin-top:3px; }
.footer-note { text-align:center; color:#6d7c78; font-size:.82rem; padding:14px; }
button.primary { background:linear-gradient(90deg,#087d5b,#15a77b) !important; }
@media (max-width: 760px) { .metric-grid { grid-template-columns:1fr; } #hero { padding:24px; } }
"""

if GRADIO_AVAILABLE:
    theme = gr.themes.Soft(
        primary_hue="emerald",
        secondary_hue="amber",
        neutral_hue="slate",
        radius_size="lg",
        spacing_size="md",
    )
    category_choices = sorted(restaurant_df["food_category"].astype(str).unique().tolist())
    with gr.Blocks(theme=theme, css=CUSTOM_CSS, title="FoodWise AI") as demo:
        gr.HTML(f"""
        <section id='hero'>
          <div class='hero-pill'>UK RESTAURANT DECISION SUPPORT • AI + XAI + ANALYTICS</div>
          <h1>FoodWise AI</h1>
          <p>Predict food-waste quantity and risk, inspect operational drivers, test reduction actions and explore global food-wastage trends. The prototype is aligned with the dissertation methodology and uses decision-support language rather than replacing managerial judgement.</p>
        </section>
        """)

        with gr.Tabs():
            with gr.Tab("🍽️ Waste Predictor"):
                with gr.Row():
                    with gr.Column(scale=5, elem_classes=["form"]):
                        gr.Markdown("### Build a restaurant service scenario")
                        with gr.Row():
                            ui_date = gr.Textbox(label="Service date", value="2024-06-15")
                            ui_restaurant = gr.Dropdown(label="Restaurant type", choices=sorted(restaurant_df.restaurant_type.unique()), value="Full-service")
                        with gr.Row():
                            ui_region = gr.Dropdown(label="UK region", choices=sorted(restaurant_df.region.unique()), value="London")
                            ui_meal = gr.Dropdown(label="Meal period", choices=sorted(restaurant_df.meal_period.unique()), value="Dinner")
                        with gr.Row():
                            ui_category = gr.Dropdown(label="Food category", choices=category_choices, value=category_choices[0])
                            ui_weather = gr.Dropdown(label="Weather", choices=sorted(restaurant_df.weather.unique()), value="Clear")
                        ui_event = gr.Checkbox(label="Local event or unusually strong demand expected", value=False)
                        with gr.Row():
                            ui_prepared = gr.Number(label="Meals prepared", value=130, minimum=1)
                            ui_sold = gr.Number(label="Meals sold", value=105, minimum=0)
                            ui_inventory = gr.Number(label="Inventory available (kg)", value=55, minimum=0)
                        with gr.Row():
                            ui_ingredient_cost = gr.Number(label="Ingredient cost per meal (£)", value=4.2, minimum=0)
                            ui_selling_price = gr.Number(label="Selling price per meal (£)", value=14.5, minimum=0)
                            ui_portion = gr.Number(label="Portion size (g)", value=390, minimum=1)
                        with gr.Row():
                            ui_experience = gr.Number(label="Average staff experience (years)", value=3.5, minimum=0)
                            ui_previous_rate = gr.Slider(label="Historical waste rate (%)", minimum=0, maximum=60, value=14, step=0.5)
                        predict_button = gr.Button("Generate prediction and action plan", variant="primary")

                    with gr.Column(scale=5):
                        result_card = gr.HTML("<div class='result-card'><h2>Ready for a scenario</h2><p>Enter operational details and run the model.</p></div>")
                        recommendation_output = gr.Markdown()

                with gr.Row():
                    risk_plot = gr.Plot(label="Risk probabilities")
                    driver_plot_output = gr.Plot(label="Local drivers")
                driver_table_output = gr.Dataframe(label="Local model-driver table", interactive=False)

                predictor_inputs = [
                    ui_date, ui_restaurant, ui_region, ui_meal, ui_category, ui_weather,
                    ui_event, ui_prepared, ui_sold, ui_inventory, ui_ingredient_cost,
                    ui_selling_price, ui_portion, ui_experience, ui_previous_rate,
                ]
                predict_button.click(
                    fn=predict_restaurant_scenario,
                    inputs=predictor_inputs,
                    outputs=[result_card, recommendation_output, risk_plot, driver_plot_output, driver_table_output],
                )

            with gr.Tab("📦 Batch Scoring"):
                gr.Markdown("### Upload multiple prepared restaurant scenarios\nUse the downloadable sample file as the required schema template.")
                batch_file = gr.File(label="CSV or Excel file", file_types=[".csv", ".xlsx", ".xls"], type="filepath")
                score_button = gr.Button("Score batch", variant="primary")
                batch_table = gr.Dataframe(label="Batch predictions", interactive=False)
                batch_plot = gr.Plot(label="Batch risk summary")
                batch_download = gr.File(label="Download predictions")
                score_button.click(score_batch_file, inputs=batch_file, outputs=[batch_table, batch_plot, batch_download])
                gr.File(value=str(OUTPUT_DIR / "sample_restaurant_batch.csv"), label="Sample batch template")

            with gr.Tab("📊 Analytics"):
                with gr.Row():
                    gr.Plot(value=overview_dashboard_figure(), label="Waste trend")
                    gr.Plot(value=model_dashboard_figure(), label="Model comparison")
                gr.Markdown("### Regression model leaderboard")
                gr.Dataframe(value=regression_results.round(4), interactive=False)
                gr.Markdown("### Classification model leaderboard")
                gr.Dataframe(value=classification_results.round(4), interactive=False)
                gr.Markdown("### Top global waste drivers")
                gr.Dataframe(value=global_importance.head(20).round(5), interactive=False)

            with gr.Tab("🌍 Global Dataset"):
                gr.Markdown(
                    f"### Global Food Wastage Dataset overview\n"
                    f"Records: **{len(global_df):,}**  \n"
                    f"Years: **{global_df.year.min()}–{global_df.year.max()}**  \n"
                    f"Countries: **{global_df.country.nunique()}**  \n"
                    f"Food categories: **{global_df.food_category.nunique()}**  \n"
                    f"Synthetic fallback used: **{USING_DUMMY_GLOBAL_DATA}**"
                )
                gr.Dataframe(value=year_trend.round(3), label="Annual trends", interactive=False)
                gr.Dataframe(value=category_summary.head(30).round(3), label="Food-category summary", interactive=False)
                gr.Dataframe(value=country_summary.head(30).round(3), label="Country summary", interactive=False)

            with gr.Tab("ℹ️ Method and Ethics"):
                gr.Markdown(f"""
                ## Method summary
                The project uses a global secondary dataset for descriptive analysis and a clearly labelled UK restaurant simulation for the operational prediction prototype. It compares baseline, linear, ensemble, boosting, support-vector and neural models under a chronological split.

                **Selected regression model:** {BEST_REGRESSION_NAME}  
                **Selected classification model:** {BEST_CLASSIFICATION_NAME}  
                **Explainability:** global importance, SHAP where technically supported, LIME HTML report and local sensitivity in the application.

                ## Responsible interpretation
                - Predictions support managers; they are not absolute instructions.
                - Recommendation savings are scenario estimates, not proven causal effects.
                - Simulated restaurant results must be described as prototype evidence.
                - Real restaurant records should be anonymised because operational performance can be commercially sensitive.
                """)
                gr.File(value=str(workbook_path), label="Download results workbook")
                gr.File(value=str(OUTPUT_ZIP_PATH), label="Download complete outputs")

        gr.HTML("<div class='footer-note'>FoodWise AI • Explainable digital decision support for restaurant food-waste reduction</div>")
else:
    demo = None
    print("Gradio is not installed. Run the dependency installation cell before building the application.")

# %% [markdown]
# ## 15. Launch the Gradio application
# In Colab, run the following after every previous section has completed:
#
# ```python
# demo.queue().launch(share=True, debug=False)
# ```
