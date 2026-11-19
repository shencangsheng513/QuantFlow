"""
QuantFlow 新增量化核心特性端到端与单元测试套件
==============================================
覆盖 3 大支柱：
1. SRE 智能熔断状态机与风控闭锁 (Circuit Breaker State Machine)
2. Löwdin 对称正交化与共线性矩阵诊断 (Factor Orthogonalization Matrix)
3. 实时交互式单标的/组合动态策略回测仿真 (Interactive Backtest Simulator)
"""

import sys
import os
import unittest
import numpy as np

# 导入路径
SRC_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from web_app import app
import quant_service


class TestQuantFlowAdvancedFeatures(unittest.TestCase):

    def setUp(self):
        self.client = app.test_client()

    # =====================================================================
    # 1. SRE 智能熔断状态机测试
    # =====================================================================

    def test_01_circuit_breaker_lifecycle(self):
        """测试熔断状态机流转：NORMAL -> WARNING -> HALTED -> MANUAL_RESET"""
        # 先重置为初始状态
        quant_service.cb_service.manual_reset(operator="TestSetup", memo="Init reset")

        # 1. 初始应为 NORMAL
        status = quant_service.cb_service.get_status()
        self.assertEqual(status["current_state"], "NORMAL")
        self.assertEqual(status["position_multiplier"], 1.0)

        # 2. 模拟 2.5% 回撤，触发 WARNING (阈值 2.0%)
        res = quant_service.cb_service.evaluate(drawdown=0.025, drift=0.01)
        self.assertEqual(res["state"], "WARNING")
        self.assertEqual(res["position_multiplier"], 0.7)

        # 3. 模拟 4.5% 回撤，触发 HALTED (阈值 4.0%)
        res2 = quant_service.cb_service.evaluate(drawdown=0.045, drift=0.01)
        self.assertEqual(res2["state"], "HALTED")
        self.assertEqual(res2["position_multiplier"], 0.0)
        self.assertIsNotNone(res2["halt_reason"])

        # 4. 处于 HALTED 时即使后续回撤降为 0%，也不自动恢复（硬闭锁设计）
        res3 = quant_service.cb_service.evaluate(drawdown=0.005, drift=0.00)
        self.assertEqual(res3["state"], "HALTED")
        self.assertEqual(res3["position_multiplier"], 0.0)

        # 5. 人工审核解锁
        reset_res = quant_service.cb_service.manual_reset(operator="RiskChief", memo="复核解除")
        self.assertTrue(reset_res["ok"])
        self.assertEqual(reset_res["state"], "NORMAL")

        # 再次获取状态确认已恢复
        status_after = quant_service.cb_service.get_status()
        self.assertEqual(status_after["current_state"], "NORMAL")
        self.assertEqual(status_after["position_multiplier"], 1.0)

    def test_02_circuit_breaker_api_routes(self):
        """测试 Web 熔断风控 HTTP 接口"""
        # GET 状态
        r = self.client.get("/api/risk/circuit-breaker")
        self.assertEqual(r.status_code, 200)
        data = r.get_json()
        self.assertIn("current_state", data)
        self.assertIn("thresholds", data)

        # POST 压力测试评估
        r_eval = self.client.post("/api/risk/circuit-breaker/evaluate", json={
            "drawdown": 0.022,
            "drift": 0.01
        })
        self.assertEqual(r_eval.status_code, 200)
        self.assertEqual(r_eval.get_json()["state"], "WARNING")

        # POST 人工解锁
        r_rst = self.client.post("/api/risk/circuit-breaker/reset", json={
            "operator": "AuditOfficer",
            "memo": "API test reset"
        })
        self.assertEqual(r_rst.status_code, 200)
        self.assertEqual(r_rst.get_json()["state"], "NORMAL")

        # POST 参数配置更新
        r_cfg = self.client.post("/api/risk/circuit-breaker/config", json={
            "warn_drawdown": 0.025,
            "recovery_patience_periods": 3
        })
        self.assertEqual(r_cfg.status_code, 200)
        th = r_cfg.get_json()["thresholds"]
        self.assertAlmostEqual(th["warn_drawdown"], 0.025)
        self.assertEqual(th["recovery_patience_periods"], 3)

        # 恢复默认阈值
        quant_service.cb_service.update_thresholds(warn_drawdown=0.02, recovery_patience_periods=2)

    # =====================================================================
    # 2. Löwdin 对称正交化与共线性矩阵测试
    # =====================================================================

    def test_03_factor_orthogonal_math_properties(self):
        """测试 Löwdin 对称正交化的数学性质：条件数严格归一化、非对角相关塌缩"""
        res = quant_service.compute_factor_orthogonal_matrix(group="core_momentum")
        self.assertGreaterEqual(res["n_samples"], 1000)
        self.assertEqual(res["n_features"], 8)

        # 原始矩阵条件数应显著大于 1（存在共线性）
        self.assertGreater(res["raw_condition_number"], 30.0)

        # Löwdin 正交化后条件数应精确等于 1.0 (浮点容差 1e-4)
        self.assertAlmostEqual(res["orth_condition_number"], 1.0, places=4)

        # 条件数改善倍数应显著高于 10x
        self.assertGreater(res["condition_improvement_ratio"], 10.0)

        # 非对角相关系数应几乎为 0 (< 1e-10)
        self.assertLess(res["max_orth_correlation"], 1e-10)

        # 几何信息保真度评分应 > 80%
        self.assertGreater(res["information_similarity_score"], 80.0)

    def test_04_factor_orthogonal_api_routes(self):
        """测试 Web 因子正交化热力图 HTTP 接口"""
        r = self.client.get("/api/factors/orthogonal-matrix?group=trend_volatility")
        self.assertEqual(r.status_code, 200)
        data = r.get_json()
        self.assertEqual(data["group"], "trend_volatility")
        self.assertEqual(len(data["raw_matrix"]), len(data["factors"]))
        self.assertEqual(len(data["orth_matrix"]), len(data["factors"]))

    # =====================================================================
    # 3. 实时交互式单标的策略回测测试
    # =====================================================================

    def test_05_interactive_backtest_execution(self):
        """测试单标的交互式策略回测引擎（MA5/MA20 金叉）"""
        res = quant_service.run_interactive_backtest(
            code="600519",
            days=90,
            strategy="ma_cross",
            stop_loss=-0.05,
            take_profit=0.10,
            initial_capital=1000000.0
        )
        self.assertEqual(res["code"], "SH600519")
        self.assertEqual(res["days"], 90)
        self.assertIn("total_return_pct", res)
        self.assertIn("max_drawdown_pct", res)
        self.assertIn("sharpe_ratio", res)
        self.assertIn("trades", res)
        self.assertEqual(len(res["equity_curve"]), 90)
        self.assertGreaterEqual(res["max_drawdown_pct"], 0.0)

    def test_06_interactive_backtest_strategies(self):
        """测试 RSI 与 MACD 策略分支"""
        # RSI 策略
        res_rsi = quant_service.run_interactive_backtest(
            code="000001",
            days=60,
            strategy="rsi"
        )
        self.assertEqual(res_rsi["code"], "SZ000001")
        self.assertEqual(len(res_rsi["equity_curve"]), 60)

        # MACD 策略
        res_macd = quant_service.run_interactive_backtest(
            code="601318",
            days=60,
            strategy="macd"
        )
        self.assertEqual(res_macd["code"], "SH601318")
        self.assertEqual(len(res_macd["equity_curve"]), 60)

    def test_07_interactive_backtest_api_route(self):
        """测试 Web 自定义交互式回测 HTTP 接口"""
        r = self.client.post("/api/backtest/custom", json={
            "code": "600519",
            "days": 60,
            "strategy": "ma_cross",
            "stop_loss": -0.04,
            "take_profit": 0.08,
            "initial_capital": 500000.0
        })
        self.assertEqual(r.status_code, 200)
        data = r.get_json()
        self.assertEqual(data["initial_capital"], 500000.0)
        self.assertIn("final_capital", data)
        self.assertIn("total_return_pct", data)
        self.assertIn("equity_curve", data)


if __name__ == "__main__":
    unittest.main(verbosity=2)
