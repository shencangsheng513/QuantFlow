# -*- coding: utf-8 -*-
"""
test_signal_bridge_integration.py
测试 墨.ML 与 QuantFlow 信号总线的端到端读取与模拟回测能力。
"""

import unittest
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT_DIR))

from shared.signal_bridge import get_moml_signals, run_portfolio_backtest


class TestSignalBridgeIntegration(unittest.TestCase):
    def test_get_moml_signals_contract(self):
        """测试信号总线输出契约完整性"""
        res = get_moml_signals(top_n=5)
        self.assertIn("signals", res)
        self.assertIn("as_of", res)
        self.assertIn("source", res)
        self.assertIn("model", res)
        self.assertGreaterEqual(len(res["signals"]), 1)

        first = res["signals"][0]
        self.assertIn("ticker", first)
        self.assertIn("pred_score", first)
        self.assertIn("confidence", first)
        self.assertIn("trend", first)
        self.assertIn("weight_num", first)

    def test_run_portfolio_backtest_metrics(self):
        """测试 60 日模拟回测关键指标生成"""
        signals = get_moml_signals(top_n=6)["signals"]
        bt = run_portfolio_backtest(signals, days=60)
        self.assertEqual(bt["status"], "success")
        self.assertEqual(bt["days"], 60)
        self.assertIn("sharpe_ratio", bt)
        self.assertIn("max_drawdown", bt)
        self.assertIn("cum_return", bt)
        self.assertGreater(len(bt["equity_curve"]), 50)


if __name__ == "__main__":
    unittest.main()
