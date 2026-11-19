"""REQ-20261102-003 / DEC-20261104-001：/api/predictions 透传风险字段的接口守卫。

risk_summary 三态：有计数（ok）、算失败（error）、旧日志没这个字段（{}）。
risk_list 三态：有名单（list）、空名单（[]，算过但没有）、旧日志没这个字段（None）。
尤其最后两种必须分开，不许把“没这个字段”读成“0 风险”。

跑法：python -m unittest tests.test_risk_api -v
全程不写真库、不写现网日志：LOG_PATH 指向 tempfile。
"""

import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

try:
    import src.web_app as wa
except Exception as e:
    wa = None
    IMPORT_ERROR = e
else:
    IMPORT_ERROR = None

needs_import = unittest.skipIf(wa is None, f"导入失败：{IMPORT_ERROR!r}")

SUMMARY_OK = {
    "status": "ok", "as_of": "2026-10-30", "n_stocks": 112, "n_wvf_green": 35,
    "n_wvf_onset": 4, "n_macd_hist_dn": 4, "n_onset_and_hist_dn": 0,
    "n_no_wvf": 0, "elapsed_ms": 936,
}


RISK_ROWS = [
    {"stock_code": "SH600000", "flags": ["WVF_GREEN_ONSET", "MACD_HIST_DN"],
     "wvf": 8.4, "wvf_onset": True, "macd_hist": -0.02, "macd_hist_dn": True},
    {"stock_code": "SZ300142", "flags": ["MACD_HIST_DN"],
     "wvf": 1.1, "wvf_onset": False, "macd_hist": -0.05, "macd_hist_dn": True},
]


def record(risk_summary="MISSING", risk_list="MISSING"):
    rec = {
        "time": "2026-11-02T08:45:00",
        "version": "v20261102_084500",
        "best_model": "随机森林",
        "best_auc": 0.5074,
        "all_results": {},
        "latest_predictions": [{
            "stock_code": "SH603256", "trade_date": "2026-10-30", "close_price": 76.0,
            "prediction": 1, "probability": 0.7088, "signal": "看涨",
            "risk": {"wvf_onset": False, "macd_hist_dn": False, "flags": []},
        }],
        "backtest": {},
    }
    if risk_summary != "MISSING":
        rec["risk_summary"] = risk_summary
    if risk_list != "MISSING":
        rec["risk_list"] = risk_list
    return rec


@needs_import
class TestRiskSummaryApi(unittest.TestCase):
    def setUp(self):
        self.client = wa.app.test_client()
        self.orig_path = wa.LOG_PATH
        self.dir = tempfile.mkdtemp(prefix="qp_risk_api_")
        self.path = os.path.join(self.dir, "pipeline_log.json")
        wa.LOG_PATH = self.path

    def tearDown(self):
        wa.LOG_PATH = self.orig_path
        shutil.rmtree(self.dir, ignore_errors=True)

    def _write(self, payload):
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False)

    def test_ok_summary_is_passed_through(self):
        self._write([record(SUMMARY_OK)])
        body = self.client.get("/api/predictions").get_json()
        self.assertEqual(SUMMARY_OK, body["risk_summary"])
        self.assertEqual("SH603256", body["predictions"][0]["stock_code"])

    def test_error_summary_is_not_swallowed(self):
        err = {"status": "error", "error": "缺少列: low_price"}
        self._write([record(err)])
        body = self.client.get("/api/predictions").get_json()
        self.assertEqual(err, body["risk_summary"])

    def test_old_log_missing_field_is_empty_dict_not_zero_counts(self):
        self._write([record()])
        body = self.client.get("/api/predictions").get_json()
        self.assertEqual({}, body["risk_summary"])
        self.assertNotIn("n_wvf_onset", body["risk_summary"])

    def test_risk_list_is_passed_through(self):
        self._write([record(SUMMARY_OK, RISK_ROWS)])
        body = self.client.get("/api/predictions").get_json()
        self.assertEqual(RISK_ROWS, body["risk_list"])

    def test_old_log_missing_risk_list_is_null_not_empty(self):
        self._write([record()])
        body = self.client.get("/api/predictions").get_json()
        self.assertIsNone(body["risk_list"])
        self.assertNotIsInstance(body["risk_list"], list)

    def test_empty_risk_list_stays_distinct_from_missing(self):
        self._write([record(SUMMARY_OK, [])])
        body = self.client.get("/api/predictions").get_json()
        self.assertEqual([], body["risk_list"])
        self.assertIsNotNone(body["risk_list"])

    def test_existing_contract_still_present(self):
        self._write([record(SUMMARY_OK)])
        body = self.client.get("/api/predictions").get_json()
        for key in ("time", "best_model", "best_auc", "version", "predictions",
                    "risk_summary", "risk_list", "backtest", "cross_entropy",
                    "signal_dates", "models_in_run"):
            self.assertIn(key, body)


if __name__ == "__main__":
    unittest.main()
