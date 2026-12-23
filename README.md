<div align="center">

# 🩺 Early Disease Prediction & Outbreak Surveillance System

**Early disease-trend warning from combined AYUSH and Allopathic OPD clinical records**

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-API-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-Data%20Pipeline-150458?style=for-the-badge&logo=pandas&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML%20Fallback-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![SciPy](https://img.shields.io/badge/SciPy-NB2%20%2B%20CUSUM-8CAAE6?style=for-the-badge&logo=scipy&logoColor=white)
![pytest](https://img.shields.io/badge/Tests-pytest-0A9EDC?style=for-the-badge&logo=pytest&logoColor=white)

</div>

---

> **⚠️ Synthetic Data Notice:** **All data used in this project is 100% synthetic.** No real patient records, personally identifiable information, or live hospital feeds are included or required. `outbreak_records.csv` and `syndrome_labels_sample.csv` are synthetic benchmark files generated for development, evaluation, and reproducibility.

## 🌟 Overview

This project is an end-to-end **early disease-trend warning system** built with **FastAPI**, **pandas**, **scikit-learn**, and **SciPy**. It ingests both **Allopathic OPD** and **AYUSH** (Ayurveda, Unani, Siddha, Homeopathy, etc.) outpatient visit CSVs, cleans and standardises messy multilingual diagnosis entries, maps every visit into four priority surveillance syndromes — **`AFIR`** *(acute febrile illness with rash)*, **`AFIH`** *(acute febrile illness with haemorrhage / severe features)*, **`ENTERIC`** *(acute diarrhoeal / GI illness)*, and **`ILI`** *(influenza-like illness)* — aggregates zero-filled daily and weekly time series across wards, detects emerging outbreaks using **EARS C2**, a **ward-level 7-day rule**, and a **past-only Negative Binomial (NB2) + CUSUM** model, forecasts short-term weekly case counts, and generates publication-ready figures.

```mermaid
flowchart LR
    A["📂 Raw OPD & AYUSH CSVs"] --> B["⚡ POST /upload/csv\nValidate & Save"]
    B --> C["🧹 clean_visits()\nprocessed/"]
    C --> D["🧠 Rules + ML Fallback\nmodels/"]
    D --> E["📊 Zero-Filled Counts\nresults/"]
    E --> F["🚨 Detection & Replay\nEARS C2 · Ward Rule · NB-CUSUM"]
    E --> G["📈 Weekly Forecasting\nMAE Comparison"]
    F --> H["🖼️ IEEE-Style Figures\nfigures/"]
```

---

## 🎯 Tracked Syndromes

| Code | Syndrome | Example Terms (Allopathic & AYUSH) | Color |
| :--- | :--- | :--- | :---: |
| **`AFIR`** | Acute Febrile Illness with Rash | Dengue, chikungunya, measles, *masurika*, *visphota* | 🟠 |
| **`AFIH`** | Acute Febrile Illness (Haemorrhagic / Severe) | Severe dengue, bleeding, low platelets, *raktapitta*, leptospirosis | 🔴 |
| **`ENTERIC`** | Enteric / Acute Diarrhoeal Illness | Gastroenteritis, cholera, typhoid, *atisara*, *chardi*, *haiza* | 🟢 |
| **`ILI`** | Influenza-Like Illness | Influenza, COVID-19, fever + cough, *jwara* + *kasa*, *pratishyaya* | 🔵 |

---

## 📁 Folder Structure

```text
.
├── main.py                      # FastAPI application entrypoint
├── router/
│   └── upload.py                # POST /upload/csv validation, raw backup, & cleaning
├── services/
│   ├── cleaning.py              # Deduplication, date parsing, ward & age standardisation
│   ├── mapping.py               # Typo-tolerant text normalisation, ICD-10 & keyword rules
│   ├── classifier.py            # TF-IDF + Logistic Regression fallback classifier
│   ├── aggregation.py           # Zero-filled daily/weekly ward & district count builders
│   ├── baselines.py             # EARS C2 and 7-day ward-rule outbreak detectors
│   ├── nb_model.py              # Past-only NB2 IRLS regression & CUSUM detector
│   ├── replay.py                # Historical outbreak replay scoring (v1 & v2)
│   └── forecasting.py           # Seasonal naive, 4-week MA & NB2 rolling-origin forecasting
├── tests/                       # pytest unit tests for every service module
├── uploads/                     # (gitignored) Raw original uploaded CSVs
├── processed/                   # (gitignored) Cleaned CSVs created by /upload/csv
├── models/                      # (gitignored) Trained fallback classifier (.joblib)
├── results/                     # (gitignored) Aggregated counts, replay & forecast CSVs
├── figures/                     # (gitignored) 300-dpi IEEE-style output PNGs
├── evaluate_mapping.py          # Rule-based mapping evaluation script
├── evaluate_classifier.py       # 5-fold CV comparison + saves models/syndrome_clf.joblib
├── run_aggregation.py           # Builds zero-filled count tables in results/
├── run_baselines.py             # Runs EARS C2 & ward rule replay (v1)
├── run_comparison.py            # 4-way detector comparison replay (v2)
├── run_forecast_eval.py         # Rolling-origin weekly forecast evaluation
├── make_figures.py              # Generates paper-ready PNG figures in figures/
├── outbreak_records.csv         # Synthetic outbreak ground-truth registry
├── syndrome_labels_sample.csv   # Synthetic labelled sample for mapping/ML evaluation
├── pytest.ini                   # Sets pythonpath = . for direct pytest runs
├── requirements.txt             # Python dependencies
└── .gitignore                   # Ignores venvs, caches, large CSVs, & generated outputs
```

---

## 🛠️ Setup

> Requires **Python 3.10+**

### 1. Create and activate a virtual environment

**Windows (PowerShell):**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

---

## 🧪 Generate Synthetic Data

```bash
python scripts/generate_synthetic_data.py
```

This generates the two large synthetic input datasets inside the **`data/`** folder:

- `data/opd_records.csv` *(Allopathic outpatient visits — gitignored)*
- `data/ayush_records.csv` *(AYUSH outpatient visits — gitignored)*

*(If your fork does not include `scripts/generate_synthetic_data.py`, place your synthetic `opd_records.csv` and `ayush_records.csv` files in `data/` before uploading.)*

---

## 🚀 Start the API & Upload Data

Launch the FastAPI server from the project root:

```bash
uvicorn main:app --reload
```

Then open the interactive Swagger docs at **http://127.0.0.1:8000/docs**:

1. Expand **`POST /upload/csv`**.
2. Upload `opd_records.csv` as `opd_file` and `ayush_records.csv` as `ayush_file`.
3. Click **Execute**.

What happens automatically:
- Both files are validated (CSV format, required columns, system purity).
- Original raw bytes are saved untouched in **`uploads/`**.
- Cleaned versions (`clean_opd_<timestamp>.csv` and `clean_ayush_<timestamp>.csv`) are saved in **`processed/`**.
- A JSON response returns row counts, date ranges, cleaning reports, and saved filenames.

---

## 📋 Script Pipeline (Run in Order)

Every script automatically creates its output folder if missing and prints a friendly message if a prerequisite file hasn't been created yet.

| Step | Command | What It Produces |
| :---: | :--- | :--- |
| **1** | `python evaluate_mapping.py` | Prints accuracy, per-class precision/recall/F1, and confusion matrix for rule-based mapping. |
| **2** | `python evaluate_classifier.py` | Runs 5-fold stratified CV (rules vs. ML vs. hybrid) and saves **`models/syndrome_clf.joblib`**. |
| **3** | `python run_aggregation.py` | Maps all records and writes `counts_daily.csv`, `counts_weekly.csv`, `counts_weekly_by_age.csv`, and `counts_district_weekly.csv` into **`results/`**. |
| **4** | `python run_baselines.py` | Scores EARS C2 and the ward rule (v1 replay) and saves `baseline_per_outbreak.csv` and `baseline_summary.csv` into **`results/`**. |
| **5** | `python run_comparison.py` | Runs the fair 4-way post-warmup comparison (v2 replay) and saves `comparison_summary.csv` and `comparison_per_outbreak.csv` into **`results/`**. |
| **6** | `python run_forecast_eval.py` | Runs rolling-origin 1- and 2-week forecast evaluation and saves `forecast_mae.csv` and `forecast_details.csv` into **`results/`**. |
| **7** | `python make_figures.py` | Generates 300-dpi IEEE-style **`figures/fig_outbreak_example.png`** (pass an ID like `OB08` to change) and **`figures/fig_lead_times.png`**. |

---

## ✅ Run the Tests

Run the full pytest suite from the project root:

```bash
python -m pytest tests -v
```

Unit tests use tiny hand-made DataFrames and time series, so they run cleanly **on a fresh clone** even before uploading any CSVs or generating outputs.

---

## ⚠️ Limitations

- **Synthetic data only:** Reported accuracy, lead times, and false-alarm rates reflect synthetic benchmark datasets and have **not** been validated on real clinical records or live health-system deployments.
- **No lagged outbreak autoregression in forecasting:** The NB2 regression forecaster models day-of-week and annual seasonality only; during active peaks, a simple 4-week moving average can achieve lower short-term MAE.
- **Language & coding coverage:** Typo repair and keyword rules cover curated English and transliterated AYUSH terms (`VOCAB`), and unseen local phrasing may fall back to the TF-IDF classifier or `"NONE"`.
- **Single-district fixed ward schema:** Ward validation is configured for `W01`–`W12`; deploying to another region requires updating the valid ward list and retraining the fallback classifier.
- **Not a clinical diagnostic tool:** This system is designed for **population-level surveillance and early-warning research**, not individual patient diagnosis or treatment decisions.

---

<div align="center">

Made for public-health surveillance research & academic project review 💙

</div>
