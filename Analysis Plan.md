# Traffic Demand Prediction — Analysis & Modeling Plan

## Problem Overview

Predict normalized **traffic demand** (continuous value in [0, 1]) for each geospatial location
and time-slot in the test set. The target variable is the `demand` column; output must be a
`41,778 × 2` CSV with columns `Index` and `demand`.

---

## Dataset Quick Reference

| File | Rows | Columns | Notes |
|------|------|---------|-------|
| `train.csv` | 77,299 | 11 | Includes `demand` target |
| `test.csv` | 41,778 | 10 | No `demand` column |
| `sample_submission.csv` | 5 | 2 | `Index`, `demand` |

### Key Observations from Data Inspection

- **Index** – unique row ID (matches submission key)  
- **geohash** – alphanumeric geo-code (e.g., `qp02z1`) → latitude/longitude bounding box  
- **day** – integer day number (train shows day **48**, test starts at day **49**); likely a week-of-data scenario  
- **timestamp** – `HH:MM` strings (`0:0`, `2:15`, etc.) → 15-minute or 30-minute time slots  
- **demand** – normalized float (0.0 to 1.0); Highway locations can hit 1.0; Residential near 0.001  
- **RoadType** – `Residential`, `Street`, `Highway` (+ some missing values)  
- **NumberofLanes** – 1–5 (integer)  
- **LargeVehicles** – `Allowed` / `Not Allowed` (binary)  
- **Landmarks** – `Yes` / `No` (binary)  
- **Temperature** – float in Celsius (range ≈ −12 to 38 °C; some missing)  
- **Weather** – `Sunny`, `Rainy`, `Foggy`, `Snowy` (+ some missing)

---

## Analysis TODO List

---

### 📌 Phase 1 — Data Understanding & Quality Assessment

- [ ] **1.1 — Basic Summary Statistics**
  - Shape, dtypes, memory usage for train and test
  - `describe()` on all columns (mean, std, min, max, percentiles)
  - Count of unique values per categorical column
  - Identify the demand distribution: is it skewed? bimodal?

- [ ] **1.2 — Missing Value Analysis**
  - Count & percentage of NaN per column (both train and test)
  - Visualize missingness heatmap (missingno library)
  - Check if missingness in `RoadType`, `Temperature`, `Weather` is random (MAR/MCAR/MNAR)
  - Compare missing pattern between train and test to detect distribution shift

- [ ] **1.3 — Target Variable (`demand`) Deep Dive**
  - Plot histogram & KDE of demand values
  - Check for zeros (no-demand slots) vs active demand
  - Box-plot demand by `RoadType`, `Weather`, `LargeVehicles`, `Landmarks`
  - Check if demand is already normalized [0,1] or needs transformation

- [ ] **1.4 — Train/Test Split Integrity**
  - Verify Index ranges do not overlap
  - Check day ranges: training days vs. test days
  - Check if geohash locations in test also appear in train (leakage check)

---

### 📌 Phase 2 — Exploratory Data Analysis (EDA)

- [ ] **2.1 — Temporal Pattern Analysis**
  - Parse `timestamp` → numeric minutes-from-midnight
  - Plot average demand by time-of-day (all locations combined)
  - Identify peak hours vs. off-peak hours
  - Plot demand by `day` (if multiple days exist in training)
  - Compute demand autocorrelation by time slot (to understand periodicity)

- [ ] **2.2 — Geospatial Analysis**
  - Decode geohash → (lat, lon) center coordinates
  - Plot demand intensity on a map (scatter/heatmap using folium or plotly)
  - Identify high-demand vs. low-demand zones
  - Cluster geohash cells by average demand level
  - Check spatial autocorrelation (are neighboring cells correlated?)

- [ ] **2.3 — Road Infrastructure Analysis**
  - Demand distribution by `RoadType` (Highway > Street > Residential expected)
  - Demand vs. `NumberofLanes` (correlation plot)
  - Demand for `LargeVehicles Allowed` vs. `Not Allowed`
  - Demand vs. `Landmarks` presence

- [ ] **2.4 — Weather & Environmental Impact**
  - Average demand by `Weather` category (Sunny, Rainy, Foggy, Snowy)
  - Scatter plot of `Temperature` vs. `demand`
  - Correlation between temperature and demand grouped by weather type
  - Check weather-temperature consistency (e.g., Snowy + high temperature = anomaly?)

- [ ] **2.5 — Correlation & Feature Relationship Matrix**
  - Pearson/Spearman correlation heatmap (numerical features)
  - Point-biserial correlations for binary features vs. demand
  - Cramér's V for categorical pairs
  - Identify multicollinearity issues (e.g., NumberofLanes ↔ LargeVehicles)

- [ ] **2.6 — Outlier Detection**
  - IQR-based and Z-score outlier detection on `demand` and `Temperature`
  - Visualize outliers with box plots
  - Investigate whether demand = 1.0 (max) are true values or data artifacts
  - Check for impossible combinations (e.g., temperature < -20°C)

---

### 📌 Phase 3 — Feature Engineering

- [ ] **3.1 — Temporal Features**
  - Extract `hour` and `minute` from timestamp
  - Create `time_slot_minutes` (minutes since midnight, e.g., 0, 15, 30, …)
  - Encode `hour` with cyclical encoding: `sin(2π·hour/24)`, `cos(2π·hour/24)`
  - Create `is_peak_hour` flag (e.g., 7–9 AM and 5–7 PM)
  - Extract `day_of_week` if enough days are available

- [ ] **3.2 — Geospatial Features**
  - Decode geohash into latitude, longitude, and bounding box dimensions
  - Compute geohash precision level (all are level-6 by inspection)
  - Calculate distance to city center (approximate) per geohash cell
  - Create `geohash_prefix` (first 4 chars) as a region cluster feature
  - Aggregate historical demand statistics per geohash: mean, median, std, max

- [ ] **3.3 — Road Infrastructure Features**
  - Label-encode `RoadType` with demand-ordered encoding (Residential=0, Street=1, Highway=2)
  - One-hot encode `RoadType` as alternative
  - Binary encode `LargeVehicles` and `Landmarks`
  - Create `capacity_score` = `NumberofLanes` × road_type_weight

- [ ] **3.4 — Weather/Environmental Features**
  - Label-encode `Weather` (Sunny=3, Foggy=2, Rainy=1, Snowy=0 — demand order)
  - One-hot encode `Weather`
  - Bin `Temperature` into Cold (<5°C), Mild (5–20°C), Warm (20–30°C), Hot (>30°C)
  - Create `weather_severity` index combining Temperature bins and Weather type

- [ ] **3.5 — Target Encoding / Historical Aggregations**
  - Target encode `geohash` using cross-validated mean demand (avoid leakage)
  - Target encode `(geohash, hour)` interaction for spatiotemporal patterns
  - Target encode `(RoadType, Weather)` interaction
  - Create lag features by time slot per geohash (demand at t-1, t-2)
  - Compute rolling-window statistics (mean demand over prior 2 hours per geohash)

- [ ] **3.6 — Interaction Features**
  - `lanes × peak_hour` interaction
  - `road_type × weather` interaction score
  - `temperature × weather_severity` combined score
  - `geohash_region × time_slot` joint feature

- [ ] **3.7 — Missing Value Imputation Strategy**
  - For `Temperature`: impute with median per `Weather` type or KNN imputation
  - For `Weather`: impute with mode per geohash region and time slot
  - For `RoadType`: impute using nearest-neighbor geohash lookup
  - Evaluate imputation quality by comparing train subsets

---

### 📌 Phase 4 — Model Selection & Baseline Building

- [ ] **4.1 — Define Evaluation Metric**
  - Determine the competition scoring metric (likely RMSE or MAE for regression)
  - Establish a stratified CV strategy (group by day or geohash to prevent leakage)
  - Implement 5-fold cross-validation with proper train/validation splits

- [ ] **4.2 — Baseline Models**
  - Naïve baseline: predict mean demand for all rows
  - Geohash-mean baseline: predict per-geohash historical mean demand
  - Linear Regression with engineered features
  - Ridge / Lasso regression (regularized)

- [ ] **4.3 — Tree-Based Models (Primary Candidates)**
  - **Random Forest** — good interpretability, handles mixed data
  - **XGBoost** — high performance gradient boosting; tune `max_depth`, `learning_rate`, `n_estimators`
  - **LightGBM** — faster than XGBoost; better for large datasets; categorical feature support
  - **CatBoost** — handles categorical features natively; robust to missing values

- [ ] **4.4 — Advanced / Deep Learning Models (Optional)**
  - **MLP Regressor** — feedforward neural network for tabular data
  - **TabNet** — attention-based tabular model
  - **LSTM / GRU** — if temporal sequence structure is confirmed (per geohash time series)

- [ ] **4.5 — Hyperparameter Tuning**
  - Use **Optuna** or **Bayesian Optimization** for top-2 models
  - Grid search for simpler models (Linear, RF)
  - Early stopping for boosting models

---

### 📌 Phase 5 — Model Validation & Interpretability

- [ ] **5.1 — Cross-Validation Strategy**
  - Time-aware CV: since test is a future day (day 49), use day 48 as validation
  - GroupKFold by `geohash` to test generalization to unseen locations
  - Out-of-fold (OOF) predictions for stacking

- [ ] **5.2 — Error Analysis**
  - Plot residuals (predicted − actual) vs. each feature
  - Identify which geohash cells / time slots have highest errors
  - Check for systematic under/over-prediction by Road Type or Weather
  - Analyze high-demand errors separately (tails of distribution)

- [ ] **5.3 — Feature Importance**
  - SHAP values for LightGBM / XGBoost (global and per-sample explanations)
  - Permutation importance for model-agnostic ranking
  - Partial dependence plots (PDPs) for top 5 features
  - Drop the least important features and check if performance improves

- [ ] **5.4 — Model Calibration**
  - Check if predicted demand values stay in [0, 1] range
  - Clip predictions to [0, 1] post-inference if necessary
  - Analyze prediction distribution vs. true demand distribution

---

### 📌 Phase 6 — Ensembling & Final Prediction

- [ ] **6.1 — Model Ensembling**
  - Simple average ensemble of XGBoost + LightGBM + CatBoost
  - Weighted average based on CV performance
  - Stacking: use OOF predictions as meta-features; meta-learner = Ridge Regression

- [ ] **6.2 — Post-Processing**
  - Clip all predictions to [0, 1] to match target range
  - Apply smoothing per geohash time series if predictions are noisy
  - Validate submission format: 41,778 rows, columns = `Index` and `demand`

- [ ] **6.3 — Submission Generation**
  - Load test set index
  - Generate predictions with best model / ensemble
  - Save as `submission.csv` with correct column names
  - Verify shape is exactly `41,778 × 2`
  - Sample a few rows against `sample_submission.csv` to confirm format

---

### 📌 Phase 7 — Insights & Reporting

- [ ] **7.1 — Key Insights Summary**
  - Which features drive demand the most?
  - What time periods experience peak congestion?
  - Which geographic areas have highest demand?
  - How does weather impact traffic flow?

- [ ] **7.2 — Business Recommendations**
  - Suggest infrastructure improvements based on demand hotspots
  - Recommend dynamic routing strategies for high-demand periods
  - Propose weather-adaptive traffic management policies
  - Identify opportunities for demand-based congestion pricing

- [ ] **7.3 — Model Documentation**
  - Document the winning pipeline end-to-end
  - Summarize feature engineering decisions and their impact
  - Record CV scores, final test prediction statistics
  - Note limitations and potential improvements

---

## Recommended Execution Order

```mermaid
flowchart TD
    A[Phase 1: Data Quality] --> B[Phase 2: EDA]
    B --> C[Phase 3: Feature Engineering]
    C --> D[Phase 4: Baseline & Model Selection]
    D --> E[Phase 5: Validation & Interpretability]
    E --> F[Phase 6: Ensembling & Submission]
    F --> G[Phase 7: Insights & Reporting]
```

## Recommended Tech Stack

| Task | Library |
|------|---------|
| Data Manipulation | `pandas`, `numpy` |
| Geohash Decoding | `python-geohash` or `pygeohash` |
| Visualization | `matplotlib`, `seaborn`, `plotly` |
| Missing Values | `missingno`, `sklearn.impute` |
| Modeling | `scikit-learn`, `xgboost`, `lightgbm`, `catboost` |
| Hyperparameter Tuning | `optuna` |
| Interpretability | `shap` |
| Submission | `pandas` to CSV |

> [!IMPORTANT]
> Use **GroupKFold by day** for cross-validation to simulate the real-world scenario
> where test is a future day (day 49) not seen during training (day 48).

> [!TIP]
> Geohash decoding will unlock powerful spatial features. Even simple geohash prefix
> grouping (first 4 chars) can dramatically improve model accuracy.

> [!WARNING]
> Target encoding on `geohash` must use cross-validated means to avoid target leakage.
> Never compute mean demand over the full training set before splitting.
