# 🔌 Smart Meter Anomaly Detection System

> **End-to-end ML pipeline for detecting anomalies in AMI smart meter data**
> Simulates MDMS/HES-style readings at 15-minute intervals for 100 consumers over 90 days, then flags bad readings with rules, Isolation Forest and XGBoost.

---

## 📋 Overview

This project finds bad readings in smart electricity meter (AMI) data. It generates realistic interval data, injects six kinds of anomalies that utilities see in the field, and detects them three ways: utility-style validation rules, an unsupervised Isolation Forest and a supervised XGBoost classifier.

The data model and checks are based on how meter data management systems (MDMS) validate readings under India's RDSS smart metering programme: zero reads, negative energy, frozen registers, communication loss and so on.

**Two steps:**

1. **Generate synthetic AMI data** (`src/generate_data.py`)
   - 100 consumers (60% residential, 25% commercial, 15% industrial) across 4 zones and 5 feeders
   - 15-minute readings for 90 days from 1 Oct 2024: **864,000 readings**
   - Each reading has energy (kWh), voltage, current and power factor, shaped by daily load curves and weekday/weekend patterns per consumer type, with a small standby floor so a healthy meter never reads exactly 0
   - Anomalies injected into 3% of readings (25,920 rows), each labelled with its type
2. **Detect anomalies** (`src/anomaly_detector.py`)
   - Builds time, rolling and lag features per consumer
   - Runs rule-based checks, Isolation Forest and XGBoost
   - Saves charts, a metrics file and a CSV of every flagged reading

### Anomaly types

| Type | How it is simulated | What it usually means in the field |
|---|---|---|
| `spike` | Energy multiplied by 8 to 20 | Meter fault or tamper |
| `zero_read` | Energy set to 0 | CT failure or communication problem |
| `negative` | Energy made negative | Reversed connection or tamper |
| `stuck` | Same value as the previous reading | Frozen meter register |
| `communication_loss` | Energy set to missing | Head-end system did not receive the reading |
| `tamper` | Energy cut to 5 to 15% of normal | Under-reporting (theft) |

---

## 🤖 Detection methods

### 1. Rule-based checks (domain knowledge)
Each rule marks a reading as suspect, mirroring MDMS billing validation:
- Negative energy
- Zero energy
- Energy above 10 times the 24-hour rolling mean
- Voltage outside 230 V ± 10% (below 207 V or above 253 V)
- Power factor below 0.75

### 2. Isolation Forest (unsupervised)
- scikit-learn `IsolationForest` with 200 trees and contamination set to 3%
- Needs no labels, so the same approach works on real data where anomalies are not tagged
- Gives every reading an anomaly score, plotted against a 97th-percentile threshold

### 3. XGBoost classifier (supervised)
- Trained on the injected labels with a time-based split: the first 80% of the period for training, the last 20% for testing
- Class imbalance handled with `scale_pos_weight`
- Reports a classification report, ROC-AUC and PR-AUC on the test set, plus 5-fold time-series cross-validated ROC-AUC (each fold trains on the past only)

### ⚙️ Features

| Feature | Description |
|---|---|
| `hour`, `day_of_week`, `is_weekend`, `time_slot` | Calendar features (`time_slot` is the 15-minute slot, 0 to 95) |
| `roll_mean_24h`, `roll_std_24h` | 24-hour (96-slot) rolling mean and standard deviation per consumer |
| `dev_from_mean` | Z-score of the reading against its rolling mean |
| `lag_1`, `lag_4` | Reading 15 minutes and 1 hour earlier |
| `voltage_dev` | Distance from 230 V nominal |
| `is_missing` | 1 when the reading never arrived (set before gaps are filled) |
| `energy_kwh`, `voltage_v`, `current_a`, `power_factor` | Raw measurements |
| `consumer_type_enc`, `zone_enc` | Encoded consumer type and zone |

---

## 🛠️ Tech stack

`Python` · `pandas` · `NumPy` · `scikit-learn` · `XGBoost` · `Matplotlib` · `seaborn`

---

## 🚀 Getting started

**Requirements:** Python 3 with `pip`, and the packages in `requirements.txt`.

```bash
# 1. Clone the repo
git clone https://github.com/anshsingh0212/smart-meter-anomaly-detection.git
cd smart-meter-anomaly-detection

# 2. Install dependencies
pip install -r requirements.txt

# 3. Generate the synthetic data (writes to data/)
python src/generate_data.py

# 4. Run the detection pipeline (writes to outputs/)
python src/anomaly_detector.py
```

Run both scripts from the repository root, because they use relative paths. The generator is seeded, so every run produces the same data.

**Configuration:** no environment variables are needed. The number of consumers, days, interval length and anomaly rate are constants at the top of `src/generate_data.py`.

### 📈 Results

From a run of the current code on the full 864,000 readings:

| Method | Result |
|---|---|
| Rule-based checks | 10,894 readings flagged (1.26%) |
| Isolation Forest | 25,920 readings flagged (3.00%, set by the contamination setting) |
| XGBoost (last 20% of the period) | ROC-AUC **0.975** · PR-AUC **0.850** · anomaly recall 0.82, precision 0.60 |
| XGBoost, 5-fold time-series CV | ROC-AUC 0.969 ± 0.006 |

### 📊 Outputs

| File | Contents |
|---|---|
| `data/consumers.csv` | Consumer master: type, zone, feeder, sanctioned load |
| `data/smart_meter_readings.csv` | All interval readings with anomaly labels |
| `outputs/01_eda.png` | Load distributions, daily load profile, anomaly mix, correlations, weekly heatmap, anomaly rate by zone |
| `outputs/02_model_results.png` | XGBoost confusion matrix, ROC curve and top 12 feature importances |
| `outputs/03_anomaly_timeline.png` | 30 days of readings for one consumer, with anomalies and Isolation Forest scores |
| `outputs/model_metrics.json` | Test ROC-AUC, PR-AUC and cross-validation mean and spread |
| `outputs/anomaly_report.csv` | Every reading flagged by the labels, the rules or Isolation Forest |

`data/` and the files in `outputs/` are not committed. They are created when you run the scripts.

### 🧪 Tests

```bash
pip install pytest
pytest
```

The tests build a small 10-consumer, 14-day dataset and check that current stays consistent with energy after anomalies are injected, that only anomalies read zero, that missing readings are flagged, that the model is tested only on readings later than its training data, and that the full pipeline runs.

---

## 🏗️ Project structure

```
smart-meter-anomaly-detection/
├── src/
│   ├── generate_data.py      # synthetic AMI data generator
│   └── anomaly_detector.py   # features, rules, Isolation Forest, XGBoost, charts
├── tests/
│   └── test_pipeline.py      # generator and detector tests (pytest)
├── requirements.txt
└── README.md
```

---

## 🏢 Real-world context

The project mirrors AMI/MDMS analytics work:
- **Block load profiles** at 15-minute granularity, the standard in RDSS/MDMS systems
- **Billing validation** checks (zero reads, negative energy) of the kind used in SAT testing
- **Communication-loss tracking**, which feeds meter communication SLA monitoring
- **Consumer segmentation** by type, zone and feeder for root-cause analysis

---

## 🧭 Limitations and next steps

The data is synthetic, so some results reflect how it was generated rather than how real meters behave:

- **Voltage and power factor stay in range.** Generated voltage stays roughly between 216 V and 245 V and power factor between 0.85 and 0.99, so the voltage and power factor rules never fire on this data.
- **Anomalies are single readings.** Real faults such as a stuck register or a communication outage usually last hours or days; simulating runs of anomalies would make the task closer to field data.

Planned: anomalies that touch voltage and power factor, multi-reading fault runs, and per-anomaly-type recall in the report.

---

## 👤 Author

**Ansh Singh**
Electrical Engineer | Smart Metering & Data Analytics
[LinkedIn](https://linkedin.com/in/anshsingh-data) · [Email](mailto:anshsingh2022@gmail.com)
