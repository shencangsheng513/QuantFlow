"""
test_conformal_raven.py
=======================
测试集成到 QuantFlow 中的共形风控 (CQR/ACI)、RAVEN 动态 MoE 与 PIT 因果公式审计
"""

import unittest
import numpy as np
import pandas as pd
import torch
import sys
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from src.conformal_risk import ConformalRiskEngine, AdaptiveOnlineRiskTracker
from src.raven_model import RavenStockModel
from src.causality_guard import CausalityGuard
from src.backtest import BacktestEngine


class TestConformalRiskEngine(unittest.TestCase):
    """测试共形风控引擎"""

    def test_cqr_calibration_and_corridor(self):
        np.random.seed(42)
        n = 200
        y = np.random.standard_t(df=3, size=n)
        q_low = y - 1.5
        q_up = y + 1.5

        engine = ConformalRiskEngine(alpha=0.05)
        q_hat = engine.fit_calibration(y[:100], q_low[:100], q_up[:100])
        self.assertIsInstance(q_hat, float)

        low_pred, up_pred = engine.predict_corridor(q_low[100:], q_up[100:])
        self.assertEqual(len(low_pred), 100)
        self.assertEqual(len(up_pred), 100)

        # 检查覆盖率是否有效
        cov = np.mean((y[100:] >= low_pred) & (y[100:] <= up_pred))
        self.assertGreaterEqual(cov, 0.90)

    def test_pnl_drawdown_corridor(self):
        np.random.seed(101)
        rets = np.random.normal(0.001, 0.015, 100)
        cum_pnl = np.cumprod(1.0 + rets)

        res = ConformalRiskEngine.build_pnl_drawdown_corridor(cum_pnl, alpha=0.05)
        self.assertIn("pnl", res)
        self.assertIn("lower_corridor", res)
        self.assertIn("upper_corridor", res)
        self.assertGreaterEqual(res["coverage"], 0.85)

    def test_adaptive_online_tracker(self):
        tracker = AdaptiveOnlineRiskTracker(target_alpha=0.05, gamma=0.02)
        # 模拟一次穿透
        is_alarm, next_alpha = tracker.step(y_true=10.0, lower=2.0, upper=5.0)
        self.assertTrue(is_alarm)
        self.assertLess(next_alpha, 0.05)  # 穿透后失效率自适应下调 (扩大安全区间)


class TestRavenModel(unittest.TestCase):
    """测试 RAVEN 多尺度动态窗口 MoE 模型"""

    def test_raven_forward_shape(self):
        model = RavenStockModel(input_size=10, embed_dim=32, patch_size=8, num_patches=7)
        x = torch.randn(4, 56, 10)  # Batch=4, Seq=56, Feats=10
        out = model(x)
        self.assertEqual(out.shape, (4, 1))
        # 概率输出应在 [0, 1] 之间
        self.assertTrue(torch.all(out >= 0.0) and torch.all(out <= 1.0))

    def test_raven_gradient_flow(self):
        model = RavenStockModel(input_size=5, embed_dim=16, patch_size=4, num_patches=7)
        x = torch.randn(2, 28, 5)
        target = torch.tensor([[1.0], [0.0]])
        out = model(x)
        loss = torch.nn.functional.binary_cross_entropy(out, target)
        loss.backward()

        # 验证打分网络是否有梯度回传 (可导性断言)
        scoring_grad = model.patch_scoring.net[0].weight.grad
        self.assertIsNotNone(scoring_grad)
        self.assertGreater(torch.norm(scoring_grad).item(), 0.0)


class TestCausalityGuardEnhancements(unittest.TestCase):
    """测试因果守卫增强功能"""

    def test_formula_lookahead_detection(self):
        # 合规表达式
        valid_formula = "-(Close[t] - Close[t-5]) / Volume[t]"
        res_valid = CausalityGuard.audit_factor_expression_lookahead(valid_formula)
        self.assertTrue(res_valid["is_passed"])
        self.assertEqual(res_valid["audit_code"], "PIT_PASS")

        # 前视违规表达式 [t+1]
        leaky_formula_1 = "(Close[t+1] - Close[t]) / Close[t]"
        res_leaky_1 = CausalityGuard.audit_factor_expression_lookahead(leaky_formula_1)
        self.assertFalse(res_leaky_1["is_passed"])
        self.assertEqual(res_leaky_1["audit_code"], "PIT_VIOLATION_BLOCKED")

        # 未对齐负向 shift
        leaky_formula_2 = "df['close'].shift(-2) / df['close']"
        res_leaky_2 = CausalityGuard.audit_factor_expression_lookahead(leaky_formula_2)
        self.assertFalse(res_leaky_2["is_passed"])
        self.assertEqual(res_leaky_2["audit_code"], "PIT_VIOLATION_BLOCKED")

    def test_anderson_darling_normality_audit(self):
        np.random.seed(42)
        # 1. 正态数据
        norm_data = np.random.normal(0, 1, 200)
        res_norm = CausalityGuard.audit_distribution_normality(norm_data)
        self.assertTrue(res_norm["is_normal"])

        # 2. 强厚尾 Student-t 数据
        fat_tail_data = np.random.standard_t(df=2, size=200)
        res_fat = CausalityGuard.audit_distribution_normality(fat_tail_data)
        self.assertFalse(res_fat["is_normal"])
        self.assertIn("非正态厚尾", res_fat["verdict"])


class TestBacktestConformalCorridor(unittest.TestCase):
    """测试回测引擎共形回撤走廊集成"""

    def test_summary_contains_conformal_corridor(self):
        engine = BacktestEngine(initial_capital=100000)
        # 模拟一些交易日净值
        engine.daily_values = [
            {"date": f"2026-01-{i:02d}", "total_value": 100000 * (1 + 0.002 * i)}
            for i in range(1, 25)
        ]
        summary = engine._summary()
        self.assertIn("conformal_risk_corridor", summary)
        self.assertIsNotNone(summary["conformal_risk_corridor"])
        self.assertIn("lower_corridor", summary["conformal_risk_corridor"])
        self.assertIn("upper_corridor", summary["conformal_risk_corridor"])


if __name__ == "__main__":
    unittest.main()
