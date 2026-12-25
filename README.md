# 🔌 Smart Meter Anomaly Detection

> Finding tampering, meter faults and communication loss in **864,000 smart meter
> readings** by comparing three approaches: utility rules, Isolation Forest and XGBoost.

![Python](https://img.shields.io/badge/Python-3776AB?style=flat&logo=python&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?style=flat&logo=pandas&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat&logo=scikit-learn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-006ACC?style=flat)

---

## 📌 Table of contents
- [What this project does](#-what-this-project-does)
- [Results at a glance](#-results-at-a-glance)
- [Architecture](#-architecture)
- [The dataset](#-the-dataset)
- [Detection methods](#-detection-methods)
- [Results in detail](#-results-in-detail)
- [Run it yourself](#-run-it-yourself)
- [Project structure](#-project-structure)
- [Limitations](#-limitations)

---

## 🎯 What this project does

Smart meters send a reading every 15 minutes. A small share of those readings is wrong
because of tampering, a faulty meter or a lost connection, and each one can turn into a
billing error or lost revenue.

This project:

1. **Generates** 90 days of 15-minute readings for 100 consumers, with six kinds of anomaly injected and labelled.
2. **Engineers** time, rolling-window and lag features for each consumer.
3. **Detects** anomalies with three methods, from simple rules to supervised ML.
4. **Reports** metrics, charts and a CSV of every flagged reading.

The scenario is modelled on AMI/MDMS validation work under India's RDSS smart metering
programme. All data is synthetic.

---

## 📊 Results at a glance

| Method | Needs labels? | Precision | Recall |
|---|:-:|--:|--:|
| Rule engine | No | 0.32 | 0.43 |
| Isolation Forest | No | 0.11 | 0.11 |
| **XGBoost** (default 0.5 cut-off) | Yes | 0.36 | **0.84** |
| **XGBoost** (0.9 cut-off) | Yes | **0.86** | 0.73 |

XGBoost scores **ROC-AUC 0.972** and **PR-AUC 0.815** on a held-out 20% test set, with a
5-fold cross-validated ROC-AUC of 0.972 ± 0.001. The other two methods are scored on the
full dataset.

![Model results](assets/model_results.png)

---

## 🏗 Architecture

```mermaid
flowchart LR
    A[generate_data.py<br/>864k labelled readings] --> B[Feature engineering<br/>time · rolling · lag]
    B --> C[Rule engine]
    B --> D[Isolation Forest]
    B --> E[XGBoost]
    C --> F[anomaly_report.csv]
    D --> F
    E --> G[model_metrics.json<br/>charts]
```

---

## 🗂 The dataset

`src/generate_data.py` creates residential, commercial and industrial consumers, each with
a realistic daily and weekend load curve. 3% of readings (25,920) are then turned into
anomalies:

| Type | What is injected | What it looks like in the field |
|---|---|---|
| `spike` | 8–20× normal usage | Meter fault or tampering |
| `zero_read` | Reading set to 0 | CT failure or supply loss |
| `negative` | Sign flipped | Reversed meter |
| `stuck` | Previous reading repeated | Frozen register |
| `communication_loss` | Reading missing | HES communication failure |
| `tamper` | 5–15% of true usage | Theft |

![Exploratory analysis](assets/eda.png)

---

## 🔍 Detection methods

**1. Rule engine.** Flags negative readings, zero readings, usage above 10× the 24-hour
rolling mean, voltage outside ±10% of 230 V, and power factor below 0.75. It is instant and
easy to explain.

**2. Isolation Forest.** 200 trees, contamination set to 3%. It needs no labels.

**3. XGBoost.** 300 trees, depth 6, with `scale_pos_weight` to handle the 3% class
imbalance.

| Main features | Meaning |
|---|---|
| `roll_mean_24h`, `roll_std_24h` | Consumer's rolling 24-hour average and spread |
| `dev_from_mean` | Distance from that average, in standard deviations |
| `lag_1`, `lag_4` | Reading 15 minutes and 1 hour earlier |
| `hour`, `time_slot`, `is_weekend` | Position in the daily and weekly cycle |
| `voltage_dev`, `current_a`, `power_factor` | Electrical measurements |

---

## 📈 Results in detail

Share of each anomaly type caught (XGBoost at the default 0.5 cut-off):

| Type | Rules | Isolation Forest | XGBoost |
|---|--:|--:|--:|
| `negative` | 100% | 6% | 100% |
| `zero_read` | 100% | 3% | 100% |
| `spike` | 57% | 53% | 98% |
| `communication_loss` | 0% | 1% | 100% |
| `tamper` | 3% | 2% | 96% |
| `stuck` | 4% | 3% | 10% |

**What this shows**

- **Rules are perfect for what they describe and blind to the rest.** They catch every
  negative and zero reading but almost no tampering. Their false alarms come from genuine
  zero readings at low-load hours.
- **Isolation Forest only sees the obvious.** It finds about half the spikes and little
  else, because most of these anomalies are only odd *for that consumer at that time*.
- **The cut-off is a business choice.** At 0.5, XGBoost catches 84% of anomalies but about
  two in three alerts are false. At 0.9, 86% of alerts are real and it still catches 73%.
- **Stuck readings remain unsolved.** One repeated value looks like a normal reading, so
  every method misses about 90% of them or more.

![Anomaly timeline for one consumer](assets/anomaly_timeline.png)

---

## 🚀 Run it yourself

```bash
git clone https://github.com/anshsingh0212/smart-meter-anomaly-detection.git
cd smart-meter-anomaly-detection
pip install -r requirements.txt

python src/generate_data.py       # about 15 seconds
python src/anomaly_detector.py    # about 1–2 minutes
```

Results are written to `outputs/`. The random seed is fixed, so your numbers should closely
match the ones above.

---

## 📁 Project structure

```
smart-meter-anomaly-detection/
├── src/
│   ├── generate_data.py       # synthetic readings with labelled anomalies
│   └── anomaly_detector.py    # features, three detectors, charts, report
├── assets/                    # charts used in this README
├── requirements.txt
├── data/                      # created by generate_data.py (not committed)
└── outputs/                   # created by anomaly_detector.py (not committed)
```

---

## 🚧 Limitations

- **The data is synthetic.** Real anomalies are messier and labels are rarely complete, so
  expect lower scores in the field.
- **The train/test split is random.** Splitting by time instead (train on the first 80%,
  test on the last 20%) gives a similar PR-AUC of 0.80.
- **Anomalies are single readings.** Real tampering and frozen meters last for hours or
  days.

---

## 👤 Author

**Ansh Singh** · Electrical Engineer, Smart Metering & Data Analytics
[LinkedIn](https://linkedin.com/in/anshsingh-data) · [Email](mailto:anshsingh2022@gmail.com)
