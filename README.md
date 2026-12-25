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
| Isolation Forest | No | 0.07 | 0.07 |
| **XGBoost** | Yes | **0.96** | **0.91** |

XGBoost scores **ROC-AUC 0.994** and **PR-AUC 0.954** on a held-out 20% test set, with a
5-fold cross-validated ROC-AUC of 0.994 ± 0.001. The other two methods are scored on the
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

Share of each anomaly type caught:

| Type | Rules | Isolation Forest | XGBoost |
|---|--:|--:|--:|
| `negative` | 100% | 6% | 98% |
| `zero_read` | 100% | 4% | 98% |
| `spike` | 57% | 23% | 97% |
| `communication_loss` | 0% | 2% | 100% |
| `tamper` | 3% | 4% | 97% |
| `stuck` | 4% | 3% | 56% |

**What this shows**

- **Rules are perfect for what they describe and blind to the rest.** They catch every
  negative and zero reading but almost no tampering. Their false alarms come from genuine
  zero readings at low-load hours.
- **Isolation Forest is a poor fit here.** At 3% contamination it does little better than
  chance, because most of these anomalies are only odd *for that consumer at that time*.
- **Stuck readings are the hardest.** One repeated value looks like a normal reading, so
  XGBoost finds only about half of them.

![Anomaly timeline for one consumer](assets/anomaly_timeline.png)

---

## ▶️ Run it yourself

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

## ⚠️ Limitations

- **Synthetic data flatters the model.** `current_a` is calculated before the anomaly is
  injected, so a mismatch between current and energy gives many anomalies away. Without
  that feature, PR-AUC falls from 0.95 to 0.81 and precision from 0.96 to 0.36.
- **The train/test split is random.** Splitting by time instead (train on the first 80%,
  test on the last 20%) gives a similar PR-AUC of 0.945.
- **Anomalies are single readings.** Real tampering and frozen meters last for hours or
  days.

---

## 👤 Author

**Ansh Singh** · Electrical Engineer, Smart Metering & Data Analytics
[LinkedIn](https://linkedin.com/in/anshsingh-data) · [Email](mailto:anshsingh2022@gmail.com)
