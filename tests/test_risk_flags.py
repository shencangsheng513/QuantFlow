import json
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.risk_flags import (FLAG_MACD_HIST_DN, FLAG_WVF_ONSET,
                            build_risk_list, build_risk_snapshot,
                            compute_indicator_flags)


def make_frame(dates, closes, lows, code="SH600000"):
    closes = np.asarray(closes, dtype=float)
    return pd.DataFrame({
        "stock_code": code,
        "trade_date": dates,
        "close_price": closes,
        "high_price": closes * 1.005,
        "low_price": np.asarray(lows, dtype=float),
    })


def wvf_spike_frame(code="SH600000"):
    n = 80
    closes = [100.0] * 60
    for _ in range(5):
        closes.append(closes[-1] * 0.97)
    for _ in range(15):
        closes.append(closes[-1] * 1.03)
    closes = np.asarray(closes[:n], dtype=float)
    lows = closes * 0.99
    lows[60:65] = closes[60:65] * 0.95
    lows[-1] = closes[-1] * 0.80
    return make_frame(pd.bdate_range("2024-01-01", periods=n), closes, lows, code)


def macd_turn_frame(code="SZ000001"):
    closes = [100.0 * (1.01 ** i) for i in range(45)]
    closes += [closes[-1] * (0.99 ** i) for i in range(1, 31)]
    closes = np.asarray(closes, dtype=float)
    return make_frame(pd.bdate_range("2024-01-01", periods=len(closes)),
                      closes, closes * 0.99, code)


def macd_flip_last_frame(code="SZ000001"):
    """涨 45 天后只跌 2 天：末日恰好是柱翻绿那一天。"""
    closes = [100.0 * (1.01 ** i) for i in range(45)]
    closes += [closes[-1] * (0.99 ** i) for i in range(1, 3)]
    closes = np.asarray(closes, dtype=float)
    return make_frame(pd.bdate_range("2024-01-01", periods=len(closes)),
                      closes, closes * 0.99, code)


class TestComputeIndicatorFlags(unittest.TestCase):
    def test_wvf_intraday_spike_marks_green_onset(self):
        flags = compute_indicator_flags(wvf_spike_frame())
        last = flags.iloc[-1]
        self.assertTrue(last["wvf_green"])
        self.assertTrue(last["wvf_onset"])
        self.assertFalse(flags.iloc[-2]["wvf_green"])
        self.assertTrue((flags["wvf_onset"] <= flags["wvf_green"]).all())

    def test_macd_hist_turns_negative_exactly_once(self):
        flags = compute_indicator_flags(macd_turn_frame())
        self.assertEqual(int(flags["macd_hist_dn"].sum()), 1)
        self.assertTrue(flags.iloc[-1]["macd_hist"] < 0)

    def test_row_order_is_preserved(self):
        frame = wvf_spike_frame()
        shuffled = frame.sample(frac=1, random_state=7).reset_index(drop=True)
        flags = compute_indicator_flags(shuffled)
        self.assertEqual(list(flags["trade_date"]), list(shuffled["trade_date"]))

    def test_missing_column_raises(self):
        with self.assertRaisesRegex(ValueError, "缺少列.*close_price"):
            compute_indicator_flags(pd.DataFrame({"stock_code": ["X"]}))


class TestBuildRiskSnapshot(unittest.TestCase):
    def setUp(self):
        self.panel = pd.concat([wvf_spike_frame(), macd_turn_frame()], ignore_index=True)
        self.flags = compute_indicator_flags(self.panel)
        self.last = (self.flags.sort_values(["stock_code", "trade_date"])
                     .groupby("stock_code").tail(1))

    def test_counts_match_last_row_flags(self):
        snap = build_risk_snapshot(self.panel)
        self.assertEqual(snap["n_stocks"], 2)
        self.assertEqual(snap["n_wvf_onset"], int(self.last["wvf_onset"].sum()))
        self.assertEqual(snap["n_macd_hist_dn"], int(self.last["macd_hist_dn"].sum()))
        self.assertEqual(snap["n_wvf_green"], int(self.last["wvf_green"].sum()))
        self.assertEqual(snap["n_onset_and_hist_dn"],
                         int((self.last["wvf_onset"] & self.last["macd_hist_dn"]).sum()))

    def test_snapshot_is_json_serializable(self):
        snap = build_risk_snapshot(self.panel)
        json.dumps(snap, ensure_ascii=False)
        wvf_entry = snap["by_code"]["SH600000"]
        self.assertIn(FLAG_WVF_ONSET, wvf_entry["flags"])
        self.assertNotIn(FLAG_MACD_HIST_DN, wvf_entry["flags"])

    def test_empty_input_raises(self):
        empty = wvf_spike_frame().iloc[0:0]
        with self.assertRaisesRegex(ValueError, "输入为空"):
            build_risk_snapshot(empty)


class TestBuildRiskList(unittest.TestCase):
    def setUp(self):
        flat = make_frame(pd.bdate_range("2024-01-01", periods=80),
                          [100.0] * 80, [99.0] * 80, "SH600001")
        self.panel = pd.concat([wvf_spike_frame(), macd_flip_last_frame(), flat],
                               ignore_index=True)
        self.snap = build_risk_snapshot(self.panel)

    def test_only_flagged_rows_sorted_by_code(self):
        rows = build_risk_list(self.snap)
        self.assertEqual(["SH600000", "SZ000001"], [r["stock_code"] for r in rows])
        by_code = {r["stock_code"]: r for r in rows}
        self.assertIn(FLAG_WVF_ONSET, by_code["SH600000"]["flags"])
        self.assertTrue(by_code["SH600000"]["wvf_onset"])
        self.assertIn(FLAG_MACD_HIST_DN, by_code["SZ000001"]["flags"])
        self.assertTrue(by_code["SZ000001"]["macd_hist_dn"])
        self.assertNotIn("SH600001", by_code)

    def test_list_size_matches_summary_counts(self):
        rows = build_risk_list(self.snap)
        expected = (self.snap["n_wvf_onset"] + self.snap["n_macd_hist_dn"]
                    - self.snap["n_onset_and_hist_dn"])
        self.assertEqual(expected, len(rows))

    def test_empty_snapshot_returns_empty_list(self):
        self.assertEqual([], build_risk_list({"by_code": {}}))
        self.assertEqual([], build_risk_list({}))

    def test_json_serializable(self):
        json.dumps(build_risk_list(self.snap), ensure_ascii=False)


if __name__ == "__main__":
    unittest.main()
