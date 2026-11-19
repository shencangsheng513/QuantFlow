"""
量化投研四大升级模块单元测试
============================
测试：
1. PipelineScheduler (并发互斥与执行调度)
2. Löwdin 对称正交化与 WLS 残差剥离
3. CausalityGuard (Point-in-Time 审计、Purged 划分与祖父容忍法则)
4. CircuitBreakerStateMachine (SRE 三级熔断状态机与滞后回滞)
"""

import sys
import os
import unittest
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.pipeline_scheduler import PipelineScheduler
from src.factor_orthogonal import lowdin_orthogonalize, wls_residual_peeling, orthogonalize_feature_group
from src.causality_guard import CausalityGuard
from src.circuit_breaker import CircuitBreakerStateMachine

class TestPipelineScheduler(unittest.TestCase):
    def test_scheduler_init_and_busy_state(self):
        scheduler = PipelineScheduler(target_hour=15, target_minute=30)
        self.assertFalse(scheduler.is_busy())
        self.assertEqual(scheduler.last_status, "IDLE")

class TestFactorOrthogonalization(unittest.TestCase):
    def test_lowdin_orthogonalize_math(self):
        np.random.seed(42)
        # 构造高共线性的两个因子
        x1 = np.random.randn(100)
        x2 = 0.95 * x1 + 0.05 * np.random.randn(100)
        X = np.column_stack([x1, x2])

        Z = lowdin_orthogonalize(X)
        self.assertEqual(Z.shape, (100, 2))

        # 验证正交性: Z^T * Z / n 应该接近单位阵
        cov_z = np.dot(Z.T, Z) / 100
        np.testing.assert_allclose(cov_z, np.eye(2), atol=1e-5)

    def test_lowdin_rank_deficient_robustness(self):
        """测试完全共线/秩亏矩阵在伪逆截断下的数值稳定性"""
        np.random.seed(42)
        x1 = np.random.randn(50)
        # 构造完全重合的列 (秩为 1)
        X_degenerate = np.column_stack([x1, x1])
        Z = lowdin_orthogonalize(X_degenerate)
        # 绝不能出现 NaN 或 Inf
        self.assertFalse(np.isnan(Z).any())
        self.assertFalse(np.isinf(Z).any())
        self.assertEqual(Z.shape, (50, 2))

    def test_wls_residual_peeling(self):
        np.random.seed(42)
        n = 100
        market_caps = np.random.uniform(10, 1000, size=n)
        factor = np.random.randn(n)
        y = 2.0 * factor + np.random.randn(n) * 0.1

        residuals = wls_residual_peeling(y, factor, market_caps)
        self.assertEqual(len(residuals), n)
        # 残差波动应明显小于原 y
        self.assertLess(np.std(residuals), np.std(y))

    def test_orthogonalize_feature_group(self):
        df = pd.DataFrame({
            "f1": [1.0, 2.0, 3.0, 4.0, 5.0],
            "f2": [1.1, 2.2, 3.1, 3.9, 5.2]
        })
        out_df, new_cols = orthogonalize_feature_group(df, ["f1", "f2"], suffix="_orth")
        self.assertIn("f1_orth", out_df.columns)
        self.assertIn("f2_orth", out_df.columns)
        self.assertEqual(len(new_cols), 2)

class TestCausalityGuard(unittest.TestCase):
    def test_audit_point_in_time_records(self):
        valid_records = [
            {
                "period_end_date": "2024-09-30",
                "announcement_date": "2024-10-25 09:00:00",
                "decision_time": "2024-10-25 09:30:00"
            }
        ]
        audit_res = CausalityGuard.audit_point_in_time_records(valid_records)
        self.assertTrue(audit_res["is_causally_valid"])
        self.assertEqual(audit_res["violation_count"], 0)

        # 违背时序因果的样本 (在公告发布前就做出交易决策)
        leaking_records = [
            {
                "period_end_date": "2024-09-30",
                "announcement_date": "2024-10-25 09:00:00",
                "decision_time": "2024-10-01 09:30:00"  # 偷看未来！
            }
        ]
        leaking_res = CausalityGuard.audit_point_in_time_records(leaking_records)
        self.assertFalse(leaking_res["is_causally_valid"])
        self.assertEqual(leaking_res["violation_count"], 1)

    def test_purged_time_split(self):
        dates = pd.date_range("2024-01-01", "2024-01-30")
        df = pd.DataFrame({"trade_date": dates, "val": range(len(dates))})
        train, test = CausalityGuard.purged_time_split(
            df, split_date="2024-01-15", target_horizon_days=5, embargo_days=2
        )
        # 训练集最大日期 <= 2024-01-15 - 5天 = 2024-01-10
        self.assertLessEqual(train["trade_date"].max(), pd.to_datetime("2024-01-10"))
        # 测试集最小日期 >= 2024-01-15 + 2天 = 2024-01-17
        self.assertGreaterEqual(test["trade_date"].min(), pd.to_datetime("2024-01-17"))

    def test_grandfather_rule(self):
        # 模拟某标的在池内短暂波动
        data = []
        for m in range(1, 25):
            # 1-10月在前300名，11-15月在320名(未超350)，16-20月在360名(超350但未满18个月)，21-24月回前300
            if m <= 10:
                rank = 250
            elif m <= 15:
                rank = 320
            elif m <= 20:
                rank = 360
            else:
                rank = 280
            data.append({"stock_code": "000001", "month": m, "market_cap_rank": rank})
        df_rank = pd.DataFrame(data)
        res = CausalityGuard.apply_grandfather_rule(df_rank, in_threshold=300, out_threshold=350, tolerance_periods=18)
        # 由于未连续18个月超过350，该标的全程保留在池内
        self.assertTrue(res["in_universe"].all())

class TestCircuitBreakerStateMachine(unittest.TestCase):
    def test_state_machine_transitions(self):
        cb = CircuitBreakerStateMachine(
            warn_drawdown=0.02,
            halt_drawdown=0.04,
            recovery_drawdown=0.01
        )
        self.assertEqual(cb.current_state, CircuitBreakerStateMachine.STATE_NORMAL)
        self.assertEqual(cb.position_multiplier, 1.0)

        # 触发预警降仓 (回撤 2.5%)
        r1 = cb.evaluate_risk(current_drawdown=0.025, tracking_error_drift=0.01)
        self.assertEqual(cb.current_state, CircuitBreakerStateMachine.STATE_WARNING)
        self.assertEqual(cb.position_multiplier, 0.7)
        self.assertTrue(r1["status_changed"])

        # 触发硬熔断 (回撤 4.2%)
        r2 = cb.evaluate_risk(current_drawdown=0.042, tracking_error_drift=0.01)
        self.assertEqual(cb.current_state, CircuitBreakerStateMachine.STATE_HALTED)
        self.assertEqual(cb.position_multiplier, 0.0)

        # 硬熔断无法自恢复
        r3 = cb.evaluate_risk(current_drawdown=0.005, tracking_error_drift=0.005)
        self.assertEqual(cb.current_state, CircuitBreakerStateMachine.STATE_HALTED)

        # 人工审核后解锁
        cb.manual_reset(operator="Admin", memo="市场流动性冲击消退，人工核准恢复")
        self.assertEqual(cb.current_state, CircuitBreakerStateMachine.STATE_NORMAL)
        self.assertEqual(cb.position_multiplier, 1.0)

    def test_circuit_breaker_persistence_and_patience(self):
        """测试熔断状态机序列化还原与防抖动多期恢复机制"""
        cb = CircuitBreakerStateMachine(
            warn_drawdown=0.02,
            halt_drawdown=0.04,
            recovery_drawdown=0.01,
            recovery_patience_periods=2
        )
        # 触发 WARNING
        cb.evaluate_risk(current_drawdown=0.025, tracking_error_drift=0.01)
        self.assertEqual(cb.current_state, CircuitBreakerStateMachine.STATE_WARNING)

        # 序列化并从字典恢复
        state_dict = cb.to_dict()
        cb_restored = CircuitBreakerStateMachine.from_dict(state_dict)
        self.assertEqual(cb_restored.current_state, CircuitBreakerStateMachine.STATE_WARNING)
        self.assertEqual(cb_restored.position_multiplier, 0.7)

        # 第 1 期降到 0.8% (低于 1%)，但未满足连续 2 期耐心，应维持 WARNING
        r1 = cb_restored.evaluate_risk(current_drawdown=0.008, tracking_error_drift=0.01)
        self.assertEqual(cb_restored.current_state, CircuitBreakerStateMachine.STATE_WARNING)
        self.assertEqual(cb_restored.consecutive_recovery_count, 1)

        # 第 2 期持续保持在 0.7%，满足连续 2 期，正式恢复 NORMAL
        r2 = cb_restored.evaluate_risk(current_drawdown=0.007, tracking_error_drift=0.01)
        self.assertEqual(cb_restored.current_state, CircuitBreakerStateMachine.STATE_NORMAL)
        self.assertEqual(cb_restored.position_multiplier, 1.0)

if __name__ == "__main__":
    unittest.main()
