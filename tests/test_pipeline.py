"""Tests for the generator and detector. Run from the repo root with:  pytest"""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SRC = Path(__file__).resolve().parents[1] / "src"


def _load(name):
    import sys
    sys.path.insert(0, str(SRC))
    spec = importlib.util.spec_from_file_location(name, SRC / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def workdir(tmp_path_factory):
    return tmp_path_factory.mktemp("fresh_clone")


@pytest.fixture(scope="module")
def small_data(workdir):
    """10 consumers x 14 days, written where the detector expects it."""
    gen = _load("generate_data")
    gen.DAYS = 14
    np.random.seed(0)
    consumers = gen.generate_consumers(10)
    readings = gen.inject_anomalies(gen.generate_readings(consumers))
    (workdir / "data").mkdir(exist_ok=True)
    readings.to_csv(workdir / "data" / "smart_meter_readings.csv", index=False)
    return readings


def test_current_matches_energy_after_injection(small_data):
    ok = small_data["energy_kwh"].notna()
    expected = (small_data.loc[ok, "energy_kwh"] / (230 * 0.25 / 1000)).round(3)
    np.testing.assert_allclose(small_data.loc[ok, "current_a"], expected, atol=1e-3)


def test_only_anomalies_read_zero(small_data):
    normal = small_data[small_data["is_anomaly"] == 0]
    assert (normal["energy_kwh"] > 0).all()


def test_stuck_runs_repeat_one_meters_value(small_data):
    stuck = small_data[small_data["anomaly_type"] == "stuck"]
    assert len(stuck) > 0
    runs = (stuck.index.to_series().diff() != 1).cumsum()
    for _, run in stuck.groupby(runs):
        assert run["consumer_id"].nunique() == 1          # never spans two meters
        assert run["energy_kwh"].nunique() == 1           # one frozen value


def test_anomaly_rate_and_types(small_data):
    import generate_data as gen
    rate = small_data["is_anomaly"].mean()
    assert abs(rate - gen.ANOMALY_RATE) < 0.002
    assert set(small_data["anomaly_type"]) - {"normal"} == set(gen.ANOMALY_TYPES)


def test_every_rule_can_fire(workdir, small_data):
    with pytest.MonkeyPatch.context() as mp:
        mp.chdir(workdir)
        det = _load("anomaly_detector")
        df = det.rule_based_detection(det.feature_engineering(det.load_data()))
    caught = df.groupby("anomaly_type")["rule_anomaly"].mean()
    for atype in ["voltage_sag", "voltage_swell", "low_pf", "negative", "zero_read",
                  "communication_loss"]:
        assert caught[atype] == 1.0, atype
    assert caught["stuck"] > 0.5
    assert df.loc[df["anomaly_type"] == "normal", "rule_anomaly"].mean() < 0.01


def test_detector_flags_missing_and_splits_by_time(workdir, small_data):
    with pytest.MonkeyPatch.context() as mp:
        mp.chdir(workdir)
        det = _load("anomaly_detector")
        df = det.feature_engineering(det.load_data())
        assert df["is_missing"].sum() == small_data["energy_kwh"].isna().sum()

        _, _, X_test, *_ , X_all = det.xgboost_detection(df)
        train_idx = X_all.index.difference(X_test.index)
        assert df.loc[X_test.index, "timestamp"].min() >= df.loc[train_idx, "timestamp"].max()


def test_full_pipeline_runs(workdir, small_data):
    with pytest.MonkeyPatch.context() as mp:
        mp.chdir(workdir)
        _load("anomaly_detector").main()
    metrics = json.loads((workdir / "outputs" / "model_metrics.json").read_text())
    assert 0 <= metrics["roc_auc"] <= 1
    assert (workdir / "outputs" / "anomaly_report.csv").exists()
    recall = pd.read_csv(workdir / "outputs" / "recall_by_type.csv")
    assert {"rules_recall", "isolation_forest_recall", "xgboost_recall"} <= set(recall.columns)
