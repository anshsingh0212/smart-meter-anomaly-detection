"""
anomaly_detector.py
Multi-model anomaly detection pipeline for AMI smart meter data.

Models used:
  1. Rule-based heuristics  (domain knowledge)
  2. Isolation Forest       (unsupervised ML)
  3. XGBoost Classifier     (supervised ML, uses injected labels)

Author: Ansh Singh
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings, os, json

from sklearn.ensemble         import IsolationForest
from sklearn.preprocessing    import LabelEncoder, StandardScaler
from sklearn.model_selection  import TimeSeriesSplit, cross_val_score
from sklearn.pipeline         import make_pipeline
from sklearn.metrics          import (classification_report, confusion_matrix,
                                       roc_auc_score, roc_curve, average_precision_score)
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
os.makedirs("outputs", exist_ok=True)
sns.set_theme(style="whitegrid", palette="muted")


# ══════════════════════════════════════════════════════════════════════════════
#  1. DATA LOADING & PREPROCESSING
# ══════════════════════════════════════════════════════════════════════════════

def load_data(path: str = "data/smart_meter_readings.csv") -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["timestamp"])
    df = df.sort_values(["consumer_id", "timestamp"]).reset_index(drop=True)
    print(f"Loaded {len(df):,} readings | {df['consumer_id'].nunique()} consumers")
    return df


def feature_engineering(df: pd.DataFrame) -> pd.DataFrame:
    """Create temporal, rolling, and lag features."""
    df = df.copy()

    # Temporal
    df["hour"]        = df["timestamp"].dt.hour
    df["day_of_week"] = df["timestamp"].dt.day_of_week
    df["month"]       = df["timestamp"].dt.month
    df["is_weekend"]  = (df["day_of_week"] >= 5).astype(int)
    df["time_slot"]   = (df["hour"] * 4 + df["timestamp"].dt.minute // 15)  # 0-95

    # Per-consumer rolling stats (24h window = 96 slots)
    df = df.sort_values(["consumer_id", "timestamp"])
    grp = df.groupby("consumer_id")["energy_kwh"]

    df["roll_mean_24h"] = grp.transform(lambda x: x.rolling(96, min_periods=1).mean())
    df["roll_std_24h"]  = grp.transform(lambda x: x.rolling(96, min_periods=1).std().fillna(0))
    df["roll_max_24h"]  = grp.transform(lambda x: x.rolling(96, min_periods=1).max())

    # Lag features
    df["lag_1"]  = grp.transform(lambda x: x.shift(1))
    df["lag_4"]  = grp.transform(lambda x: x.shift(4))   # 1 hour ago
    df["lag_96"] = grp.transform(lambda x: x.shift(96))  # same slot yesterday

    # Repeated identical readings (a frozen register repeats its last value)
    same = (df["energy_kwh"] == df["lag_1"]) & df["energy_kwh"].notna()
    run_id = (~same).groupby(df["consumer_id"]).cumsum()
    df["repeat_count"] = same.groupby([df["consumer_id"], run_id]).cumsum()

    # Deviation from rolling mean
    df["dev_from_mean"] = (df["energy_kwh"] - df["roll_mean_24h"]) / (df["roll_std_24h"] + 1e-6)

    # Voltage deviation
    df["voltage_dev"] = abs(df["voltage_v"] - 230)

    # Flag missing readings before filling, so communication loss stays visible
    df["is_missing"] = df["energy_kwh"].isna().astype(int)

    # Fill NaNs from rolling/lag
    df.fillna(df.median(numeric_only=True), inplace=True)

    # Encode categoricals
    le = LabelEncoder()
    df["consumer_type_enc"] = le.fit_transform(df["consumer_type"])
    df["zone_enc"]           = le.fit_transform(df["zone"])
    df["feeder_enc"]         = le.fit_transform(df["feeder_id"])

    return df


# ══════════════════════════════════════════════════════════════════════════════
#  2. RULE-BASED HEURISTICS  (domain-driven)
# ══════════════════════════════════════════════════════════════════════════════

def rule_based_detection(df: pd.DataFrame) -> pd.DataFrame:
    """Apply utility-grade heuristic rules."""
    df = df.copy()
    df["rule_anomaly"] = 0

    # R1: Negative readings
    df.loc[df["energy_kwh"] < 0, "rule_anomaly"] = 1

    # R2: Zero reads (possible meter communication loss)
    df.loc[df["energy_kwh"] == 0, "rule_anomaly"] = 1

    # R3: Extreme spike (> 10x rolling mean)
    spike_mask = df["energy_kwh"] > (df["roll_mean_24h"] * 10)
    df.loc[spike_mask, "rule_anomaly"] = 1

    # R4: Voltage out of range (±10%)
    df.loc[(df["voltage_v"] < 207) | (df["voltage_v"] > 253), "rule_anomaly"] = 1

    # R5: Power factor too low
    df.loc[df["power_factor"] < 0.75, "rule_anomaly"] = 1

    # R6: Stuck register (same value 3+ times in a row after the first)
    df.loc[df["repeat_count"] >= 3, "rule_anomaly"] = 1

    # R7: Missing reading (communication loss)
    df.loc[df["is_missing"] == 1, "rule_anomaly"] = 1

    n = df["rule_anomaly"].sum()
    print(f"[Rule-Based]  Flagged {n:,} anomalies ({n/len(df)*100:.2f}%)")
    return df


# ══════════════════════════════════════════════════════════════════════════════
#  3. ISOLATION FOREST  (unsupervised)
# ══════════════════════════════════════════════════════════════════════════════

FEATURES = [
    "energy_kwh", "voltage_v", "current_a", "power_factor",
    "hour", "day_of_week", "is_weekend", "time_slot",
    "roll_mean_24h", "roll_std_24h", "dev_from_mean",
    "lag_1", "lag_4", "lag_96", "voltage_dev", "is_missing", "repeat_count",
    "consumer_type_enc", "zone_enc",
]


def isolation_forest_detection(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    X   = df[FEATURES].fillna(0)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    iso = IsolationForest(
        n_estimators=200,
        contamination=0.03,
        random_state=42,
        n_jobs=-1
    )
    preds = iso.fit_predict(X_scaled)
    scores = iso.decision_function(X_scaled)

    df["iso_anomaly"]      = (preds == -1).astype(int)
    df["iso_anomaly_score"] = -scores   # higher = more anomalous

    n = df["iso_anomaly"].sum()
    print(f"[Isolation Forest]  Flagged {n:,} anomalies ({n/len(df)*100:.2f}%)")
    return df


# ══════════════════════════════════════════════════════════════════════════════
#  4. XGBOOST CLASSIFIER  (supervised)
# ══════════════════════════════════════════════════════════════════════════════

def xgboost_detection(df: pd.DataFrame):
    # Time-based split: train on the first 80% of the period, test on the
    # last 20%. A random split would put neighbouring readings, which share
    # rolling and lag features, on both sides and inflate the score.
    df = df.sort_values("timestamp", kind="stable")
    X = df[FEATURES].fillna(0)
    y = df["is_anomaly"]

    cut = int(len(df) * 0.8)
    X_train, X_test = X.iloc[:cut], X.iloc[cut:]
    y_train, y_test = y.iloc[:cut], y.iloc[cut:]

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)

    scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()

    def make_xgb():
        return XGBClassifier(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=scale_pos_weight,
            eval_metric="logloss",
            random_state=42,
            verbosity=0,
        )

    xgb = make_xgb()
    xgb.fit(X_train_s, y_train)

    y_pred  = xgb.predict(X_test_s)
    y_proba = xgb.predict_proba(X_test_s)[:, 1]

    print("\n[XGBoost Classifier  — Test Set Report]")
    print(classification_report(y_test, y_pred, target_names=["Normal", "Anomaly"]))

    roc_auc = roc_auc_score(y_test, y_proba)
    pr_auc  = average_precision_score(y_test, y_proba)
    print(f"  ROC-AUC : {roc_auc:.4f}")
    print(f"  PR-AUC  : {pr_auc:.4f}")

    # Time-series cross-validation (each fold trains on the past only);
    # the scaler sits inside the pipeline so it is fit on training folds only
    cv = TimeSeriesSplit(n_splits=5)
    cv_scores = cross_val_score(make_pipeline(StandardScaler(), make_xgb()), X, y,
                                cv=cv, scoring="roc_auc", n_jobs=-1)
    print(f"  5-fold time-series CV ROC-AUC: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

    # Save metrics
    metrics = {
        "roc_auc": round(roc_auc, 4),
        "pr_auc":  round(pr_auc,  4),
        "cv_mean": round(cv_scores.mean(), 4),
        "cv_std":  round(cv_scores.std(),  4),
    }
    with open("outputs/model_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    return xgb, scaler, X_test, y_test, y_pred, y_proba, X


def recall_by_type(df: pd.DataFrame, test_index, y_pred) -> pd.DataFrame:
    """
    Share of each anomaly type that each method catches, on the test period.
    Shows which faults the rules handle well and where the models add value.
    """
    test = df.loc[test_index, ["anomaly_type", "rule_anomaly", "iso_anomaly"]].copy()
    test["xgb_anomaly"] = y_pred
    anomalies = test[test["anomaly_type"] != "normal"]
    table = (anomalies.groupby("anomaly_type")
             .agg(count=("anomaly_type", "size"),
                  rules_recall=("rule_anomaly", "mean"),
                  isolation_forest_recall=("iso_anomaly", "mean"),
                  xgboost_recall=("xgb_anomaly", "mean"))
             .round(3)
             .sort_values("xgboost_recall"))
    false_alarm = test[test["anomaly_type"] == "normal"][
        ["rule_anomaly", "iso_anomaly", "xgb_anomaly"]].mean().round(4)
    table.to_csv("outputs/recall_by_type.csv")
    print("\n[Recall by anomaly type — test period]")
    print(table.to_string())
    print(f"  False-alarm rate on normal readings: rules {false_alarm['rule_anomaly']:.2%}, "
          f"Isolation Forest {false_alarm['iso_anomaly']:.2%}, XGBoost {false_alarm['xgb_anomaly']:.2%}")
    return table


# ══════════════════════════════════════════════════════════════════════════════
#  5. VISUALISATIONS
# ══════════════════════════════════════════════════════════════════════════════

def plot_eda(df: pd.DataFrame):
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle("Smart Meter EDA — Energy Consumption Patterns", fontsize=15, fontweight="bold")

    # 1. Distribution by consumer type
    for ctype, grp in df.groupby("consumer_type"):
        axes[0, 0].hist(grp["energy_kwh"].clip(0, 3), bins=60, alpha=0.5, label=ctype)
    axes[0, 0].set_title("Energy Distribution by Consumer Type")
    axes[0, 0].set_xlabel("Energy (kWh per 15-min)")
    axes[0, 0].legend()

    # 2. Hourly average load profile
    hourly = df.groupby(["hour", "consumer_type"])["energy_kwh"].mean().reset_index()
    for ctype in hourly["consumer_type"].unique():
        sub = hourly[hourly["consumer_type"] == ctype]
        axes[0, 1].plot(sub["hour"], sub["energy_kwh"], marker="o", markersize=3, label=ctype)
    axes[0, 1].set_title("Diurnal Load Profile")
    axes[0, 1].set_xlabel("Hour of Day")
    axes[0, 1].set_ylabel("Avg Energy (kWh)")
    axes[0, 1].legend()

    # 3. Anomaly type distribution
    anom = df[df["is_anomaly"] == 1]["anomaly_type"].value_counts()
    axes[0, 2].bar(anom.index, anom.values, color="salmon", edgecolor="black")
    axes[0, 2].set_title("Injected Anomaly Type Distribution")
    axes[0, 2].set_xlabel("Type")
    axes[0, 2].tick_params(axis="x", rotation=35)

    # 4. Correlation heatmap
    corr_cols = ["energy_kwh", "voltage_v", "current_a", "power_factor",
                 "roll_mean_24h", "dev_from_mean", "is_anomaly"]
    corr = df[corr_cols].corr()
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", ax=axes[1, 0], linewidths=0.5)
    axes[1, 0].set_title("Feature Correlation Matrix")

    # 5. Weekly consumption heatmap (residential sample)
    res = df[df["consumer_type"] == "residential"].copy()
    pivot = res.pivot_table(values="energy_kwh", index="hour",
                             columns="day_of_week", aggfunc="mean")
    pivot.columns = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    sns.heatmap(pivot, cmap="YlOrRd", ax=axes[1, 1], linewidths=0.3)
    axes[1, 1].set_title("Residential: Avg Load (Hour × Day)")
    axes[1, 1].set_xlabel("Day of Week")
    axes[1, 1].set_ylabel("Hour")

    # 6. Anomaly flag by zone
    zone_anom = df.groupby("zone")["is_anomaly"].mean().reset_index()
    axes[1, 2].bar(zone_anom["zone"], zone_anom["is_anomaly"] * 100,
                   color="steelblue", edgecolor="black")
    axes[1, 2].set_title("Anomaly Rate by Zone (%)")
    axes[1, 2].set_xlabel("Zone")
    axes[1, 2].set_ylabel("Anomaly %")

    plt.tight_layout()
    plt.savefig("outputs/01_eda.png", dpi=150)
    plt.close()
    print("Saved: outputs/01_eda.png")


def plot_model_results(y_test, y_pred, y_proba, xgb_model, feature_names):
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle("XGBoost Anomaly Detection — Model Performance", fontsize=14, fontweight="bold")

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=axes[0],
                xticklabels=["Normal", "Anomaly"],
                yticklabels=["Normal", "Anomaly"])
    axes[0].set_title("Confusion Matrix")
    axes[0].set_ylabel("Actual")
    axes[0].set_xlabel("Predicted")

    # ROC Curve
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    roc_auc = roc_auc_score(y_test, y_proba)
    axes[1].plot(fpr, tpr, color="darkorange", lw=2, label=f"ROC (AUC={roc_auc:.3f})")
    axes[1].plot([0, 1], [0, 1], "k--", lw=1)
    axes[1].set_title("ROC Curve")
    axes[1].set_xlabel("False Positive Rate")
    axes[1].set_ylabel("True Positive Rate")
    axes[1].legend()

    # Feature Importance
    imp = pd.Series(xgb_model.feature_importances_, index=feature_names).nlargest(12)
    imp.sort_values().plot(kind="barh", ax=axes[2], color="steelblue", edgecolor="black")
    axes[2].set_title("Top 12 Feature Importances")
    axes[2].set_xlabel("Importance Score")

    plt.tight_layout()
    plt.savefig("outputs/02_model_results.png", dpi=150)
    plt.close()
    print("Saved: outputs/02_model_results.png")


def plot_anomaly_timeline(df: pd.DataFrame):
    """Show a 7-day rolling anomaly rate and energy for one consumer."""
    sample = df[df["consumer_id"] == "CONS_0001"].copy().set_index("timestamp")

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
    fig.suptitle("Consumer CONS_0001 — Anomaly Timeline (30-day slice)", fontsize=13)

    slice_df = sample.iloc[:96 * 30]   # 30 days
    ax1.plot(slice_df.index, slice_df["energy_kwh"], lw=0.8, color="royalblue", label="Energy")
    anom = slice_df[slice_df["is_anomaly"] == 1]
    ax1.scatter(anom.index, anom["energy_kwh"], color="red", s=20, zorder=5, label="Anomaly")
    ax1.set_ylabel("Energy (kWh)")
    ax1.legend()

    ax2.plot(slice_df.index, slice_df["iso_anomaly_score"], lw=0.8,
             color="darkorange", label="Isolation Forest Score")
    ax2.axhline(y=slice_df["iso_anomaly_score"].quantile(0.97),
                color="red", linestyle="--", lw=1, label="97th pct threshold")
    ax2.set_ylabel("Anomaly Score")
    ax2.set_xlabel("Timestamp")
    ax2.legend()

    plt.tight_layout()
    plt.savefig("outputs/03_anomaly_timeline.png", dpi=150)
    plt.close()
    print("Saved: outputs/03_anomaly_timeline.png")


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    print("=" * 60)
    print("  Smart Meter Anomaly Detection Pipeline")
    print("=" * 60)

    df = load_data()
    df = feature_engineering(df)
    df = rule_based_detection(df)
    df = isolation_forest_detection(df)

    xgb_model, scaler, X_test, y_test, y_pred, y_proba, X_full = xgboost_detection(df)
    recall_by_type(df, X_test.index, y_pred)

    print("\nGenerating visualisations...")
    plot_eda(df)
    plot_model_results(y_test, y_pred, y_proba, xgb_model, FEATURES)
    plot_anomaly_timeline(df)

    # Save flagged anomalies report
    flagged = df[
        (df["is_anomaly"] == 1) |
        (df["rule_anomaly"] == 1) |
        (df["iso_anomaly"] == 1)
    ][["consumer_id", "timestamp", "energy_kwh", "voltage_v",
       "anomaly_type", "rule_anomaly", "iso_anomaly", "iso_anomaly_score"]].copy()

    flagged.to_csv("outputs/anomaly_report.csv", index=False)
    print(f"\nSaved anomaly report: {len(flagged):,} flagged records → outputs/anomaly_report.csv")
    print("\n✓ Pipeline complete.")


if __name__ == "__main__":
    main()
