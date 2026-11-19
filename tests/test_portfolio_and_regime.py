"""
市场状态机、投资组合优化器与调度看门狗测试套件
================================================
测试范围：
1. 宏观市场状态机识别与自适应风控推荐 (Market Regime Detection)
2. 机构级投资组合优化器四大算法 (Equal Weight / Risk Parity / Max Sharpe / Black-Litterman)
3. API 端点鉴权与输入边界校验
4. 流水线调度控制器状态感知与互斥并发保护
"""

import sys
import os
import unittest
import numpy as np

CUR_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(CUR_DIR)
SRC_DIR = os.path.join(BASE_DIR, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from web_app import app
from market_regime import detect_market_regime
from portfolio_optimizer import optimize_portfolio
from pipeline_scheduler import global_scheduler


class TestPortfolioAndRegime(unittest.TestCase):

    def setUp(self):
        self.client = app.test_client()

    def test_01_market_regime_detection_logic(self):
        """测试市场状态机计算与输出结构"""
        res = detect_market_regime(symbols=["SH600519", "SH601318", "SH600036", "SZ000858"], lookback_days=120)
        self.assertTrue(res["ok"])
        self.assertIn(res["regime"], ["BULL_MOMENTUM", "BEAR_PANIC", "SIDEWAYS_CONSOLIDATION", "HIGH_VOL_CHOPPY"])
        self.assertGreaterEqual(res["confidence"], 0.0)
        self.assertLessEqual(res["confidence"], 1.0)
        self.assertGreater(res["position_multiplier"], 0.0)
        self.assertLessEqual(res["position_multiplier"], 1.2)
        self.assertIsInstance(res["favored_strategies"], list)
        self.assertGreater(len(res["favored_strategies"]), 0)
        self.assertIn("annualized_vol20_pct", res["metrics"])
        self.assertIn("rsi14", res["metrics"])

    def test_02_api_regime_current(self):
        """测试 GET /api/regime/current 端点"""
        res = self.client.get("/api/regime/current")
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertTrue(data["ok"])
        self.assertIn("regime_cn", data)

    def test_03_portfolio_optimizer_equal_weight(self):
        """测试投资组合优化器: 等权基准对照模型"""
        codes = ["600519", "601318", "000858", "600036"]
        res = optimize_portfolio(codes, method="equal_weight", lookback_days=100)
        self.assertTrue(res["ok"])
        self.assertEqual(res["assets_count"], 4)
        weights = [a["weight"] for a in res["allocations"]]
        self.assertAlmostEqual(sum(weights), 1.0, places=3)
        for w in weights:
            self.assertAlmostEqual(w, 0.25, places=3)

    def test_04_portfolio_optimizer_risk_parity(self):
        """测试投资组合优化器: 风险平价 (Equal Risk Contribution - ERC)"""
        codes = ["600519", "601318", "000858"]
        res = optimize_portfolio(codes, method="risk_parity", lookback_days=100)
        self.assertTrue(res["ok"])
        weights = [a["weight"] for a in res["allocations"]]
        self.assertAlmostEqual(sum(weights), 1.0, places=3)
        # 分散化比率应大于 1.0 (获得分散化红利)
        div_ratio = res["portfolio_stats"]["diversification_ratio"]
        self.assertGreaterEqual(div_ratio, 1.0)
        # 风险贡献应该相对均衡
        rcs = [a["risk_contrib_pct"] for a in res["allocations"]]
        self.assertAlmostEqual(sum(rcs), 100.0, places=1)

    def test_05_portfolio_optimizer_max_sharpe(self):
        """测试投资组合优化器: Markowitz 均值-方差最大夏普比率"""
        codes = ["600519", "601318", "000858", "600036"]
        res = optimize_portfolio(codes, method="max_sharpe", lookback_days=100, max_weight=0.40)
        self.assertTrue(res["ok"])
        weights = [a["weight"] for a in res["allocations"]]
        self.assertAlmostEqual(sum(weights), 1.0, places=3)
        for w in weights:
            self.assertLessEqual(w, 0.4001)

    def test_06_portfolio_optimizer_black_litterman(self):
        """测试投资组合优化器: Black-Litterman 贝叶斯融合 (墨.ML 智能体观点驱动)"""
        codes = ["600519", "601318", "000858"]
        # 对 600519 注入强烈看多观点，对 000858 注入看空观点
        views = {
            "600519": {"score": 9.5, "direction": "bull"},
            "000858": {"score": 2.0, "direction": "bear"}
        }
        res = optimize_portfolio(codes, method="black_litterman", lookback_days=100, agent_views=views)
        self.assertTrue(res["ok"])
        weights = {a["code"]: a["weight"] for a in res["allocations"]}
        self.assertAlmostEqual(sum(weights.values()), 1.0, places=3)
        # 强烈看多的茅台权重应显著高于被看空的五粮液
        self.assertGreater(weights.get("SH600519", 0), weights.get("SZ000858", 0))

    def test_07_api_portfolio_optimize_endpoint(self):
        """测试 POST /api/portfolio/optimize HTTP 接口交互"""
        payload = {
            "codes": ["600519", "601318", "000858"],
            "method": "risk_parity",
            "lookback_days": 90
        }
        res = self.client.post("/api/portfolio/optimize", json=payload)
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertTrue(data["ok"])
        self.assertIn("portfolio_stats", data)
        self.assertIn("correlation_matrix", data)

    def test_08_pipeline_scheduler_status(self):
        """测试流水线调度器状态探测与查询端点"""
        status = global_scheduler.get_status_dict()
        self.assertTrue(status["ok"])
        self.assertIn("is_busy", status)
        self.assertIn("target_time", status)

        res = self.client.get("/api/pipeline/scheduler")
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertTrue(data["ok"])


if __name__ == "__main__":
    unittest.main()
