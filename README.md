# 🔌 Smart Meter Anomaly Detection System

> **End-to-end ML pipeline for detecting anomalies in AMI smart meter data**
> Simulates real-world MDMS/HES data at 15-minute intervals for 100 consumers over 90 days

---

## 📋 Overview

This project builds a production-style anomaly detection pipeline for smart electricity meters (AMI/MDMS systems), inspired by real-world work on India's RDSS smart metering infrastructure.

The pipeline processes **100,000+ smart meter readings** and detects 6 types of anomalies:

| Anomaly Type | Description | Real-world Impact |
|---|---|---|
| `spike` | Sudden consumption surge (8–20× normal) | Possible tamper / meter fault |
| `zero_read` | Zero energy reading | Communication loss / CT failure |
| `negative` | Negative consumption | Meter reversal / tamper |
| `stuck` | Repeated identical readings | Frozen meter register |
| `communication_loss` | Missing/null readings | HES communication failure |
| `tamper` | Severely under-reported usage | Revenue loss (theft) |

---

## 🏗️ Architecture

```
data/
├── consumers.csv               ← Consumer master (type, zone, feeder)
└── smart_meter_readings.csv    ← 15-min interval readings (100 consumers × 90 days)

src/
├── generate_data.py            ← Synthetic AMI data generator
└── anomaly_detector.py         ← Full detection pipeline

outputs/
├── 01_eda.png                  ← EDA visualisations
├── 02_model_results.png        ← ROC, confusion matrix, feature importance
├── 03_anomaly_timeline.png     ← Per-consumer anomaly timeline
├── anomaly_report.csv          ← Flagged anomalies report
└── model_metrics.json          ← Saved performance metrics
```

---

## 🤖 Models Used

### 1. Rule-Based Heuristics (Domain Knowledge)
- Negative readings, zero reads, voltage out of range (±10%), PF < 0.75, spike > 10× rolling mean
- Fast, interpretable, zero latency — mirrors checks used in real MDMS billing validation

### 2. Isolation Forest (Unsupervised ML)
- No labels required — ideal for real-world deployment where labeled anomalies are scarce
- Uses 200 trees with contamination = 3%
- Features: energy, voltage, rolling stats, temporal features

### 3. XGBoost Classifier (Supervised ML)
- Trained on labeled anomalies with `scale_pos_weight` to handle class imbalance
- 5-fold cross-validation
- Typically achieves **ROC-AUC > 0.97**, **PR-AUC > 0.85**

---

## ⚙️ Feature Engineering

| Feature | Description |
|---|---|
| `roll_mean_24h` | 24-hour rolling average energy |
| `roll_std_24h` | 24-hour rolling standard deviation |
| `dev_from_mean` | Z-score deviation from rolling mean |
| `lag_1`, `lag_4`, `lag_96` | Lag features (15-min, 1-hr, 1-day) |
| `time_slot` | 15-min slot index (0–95) |
| `is_weekend` | Weekend flag |
| `voltage_dev` | Absolute deviation from 230V nominal |

---

## 🚀 Quick Start

```bash
# 1. Clone the repo
git clone https://github.com/<your-username>/smart-meter-anomaly-detection.git
cd smart-meter-anomaly-detection

# 2. Install dependencies
pip install -r requirements.txt

# 3. Generate synthetic smart meter data
python src/generate_data.py

# 4. Run the full anomaly detection pipeline
python src/anomaly_detector.py
```

Outputs will be saved in `outputs/`.

---

## 📊 Sample Results

```
[Rule-Based]       Flagged ~3,200 anomalies  (3.3%)
[Isolation Forest] Flagged ~2,880 anomalies  (3.0%)
[XGBoost]          ROC-AUC: 0.974  |  PR-AUC: 0.871
                   5-Fold CV ROC-AUC: 0.971 ± 0.003
```

---

## 🏢 Real-World Context

This project is modelled on AMI/MDMS analytics work at scale:
- **Block load profiling** at 15-min granularity (standard in RDSS/MDMS systems)
- **SLA monitoring** patterns for meter communication uptime
- **Billing validation** logic (zero reads, negative energy) used in SAT testing
- **Consumer segmentation** by type and feeder for root cause analysis

---

## 🛠️ Tech Stack

`Python` · `Pandas` · `NumPy` · `Scikit-learn` · `XGBoost` · `Matplotlib` · `Seaborn`

---

## 👤 Author

**Ansh Singh**
Electrical Engineer | Smart Metering & Data Analytics
[LinkedIn](https://linkedin.com/in/anshsingh-data) · [Email](mailto:anshsingh2022@gmail.com)
