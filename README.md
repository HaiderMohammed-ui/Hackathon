# 🌪️ Iraq Dust Storm Prediction – Track 1 (Environment & Climate Sustainability)

Binary classification of dust-wave occurrence (`Dust_Storm` = 0/1) for five Iraqi governorates from climate and vegetation indicators (SDG 13, 15, 3).

**Live demo:** _add Streamlit link here_ · **Team:** _add names here_

## Data
| File | Rows | Notes |
|---|---|---|
| `iraq_dust_train.csv` | 512 | features + target (62% dust / 38% normal) |
| `iraq_dust_test.csv` | 100 | no target |

Features: `Governorate`, `Temperature_C`, `Humidity_Pct`, `Wind_Speed_kmh`, `Pressure_hPa`, `NDVI_Index`, `PM10_ug_m3`. `Record_ID` and `Date` are not used as model inputs.

## Cleaning methodology
| Issue found | Fix |
|---|---|
| 12 exact duplicate rows (train) | dropped (train only; test rows never dropped) |
| 24 spellings of 5 governorates (casing, `Dhi_Qar`, Arabic names) | normalised via an explicit mapping to Baghdad, Basra, Anbar, Nineveh, Dhi Qar |
| 129 missing numeric values (train), 24 (test) | median imputation **inside the sklearn pipeline** (fit on training folds only) |
| Sentinel outliers: Temp 210/145/-45 °C, Humidity 250/185/-10 %, Wind 480/620/-15 km/h (20 train, 6 test) | set to NaN with physical-range rules, then imputed |

## Modeling
- Preprocessing: median imputer + `StandardScaler` for numerics; `OneHotEncoder` for Governorate; all in a `ColumnTransformer` inside a `Pipeline` (no leakage).
- Validation: stratified 80/20 split plus 5-fold stratified CV, seed 42.
- Feature engineering tested (wind × bare land, temp − humidity): no gain, so not used.

| Model | Val Accuracy | Val F1 | CV F1 (5-fold) |
|---|---|---|---|
| Logistic Regression | 1.000 | 1.000 | 0.987 |
| KNN (k=15) | 0.980 | 0.984 | 0.982 |
| Random Forest | 1.000 | 1.000 | **0.992** |
| Gradient Boosting (HistGB) | 1.000 | 1.000 | 0.989 |

**Final model: tuned Random Forest** (RandomizedSearchCV, scoring F1): CV F1 ≈ 0.992, CV accuracy ≈ 0.99, holdout 37/37 and 63/63 correct.

## Key insights
- **PM10 dominates** (permutation importance 0.35 F1 drop; wind is a distant second). This is expected, since PM10 measures airborne dust directly.
- Without PM10 the model still reaches CV F1 ≈ 0.91 (accuracy ≈ 0.88), so it can forecast from weather and vegetation alone, with lower reliability.
- Dust rate by governorate: Anbar 96%, Dhi Qar 96%, Basra 55%, Baghdad 49%, Nineveh 20%.

## Repository
```
pipeline.py / dust_storm_pipeline.ipynb   full pipeline (cleaning → model → submission)
submission_track1.csv                      Record_ID, Dust_Storm (100 rows)
app.py, dust_model.joblib                 Streamlit demo (bonus)
model_comparison.csv, metrics.json, *.png results and plots
data/                                     input CSVs
```
## Run
```
pip install -r requirements.txt
python pipeline.py
streamlit run app.py
```
